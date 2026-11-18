// Benchmark: compute dispatches on the WebGL2 context of a page, with whatever
// the browser draws with. On CI's `gpu` job that is a graphics card.
//
//   tools/wasm/run.sh        builds this and runs dispatch_page.html?quick in headless Chrome
//   node tools/gpu/run.js    runs dispatch_page.html on this machine's GPU
//
// By hand: bazel build --config=wasm //bench:dispatch_page_wasm, serve the
// workspace root and open bench/dispatch_page.html. The page shows a table and
// its title starts with PASS or FAIL.
//
// The stories are those of the native program (bench/stories.h, and the
// solves of bench/solvers.h), each over several sizes. Method, after tfjs's benchmarks (e2e/benchmarks): a run is
// timed from its recording until a value it computed has been read back,
// which is the only wait for the GPU a page has, and a first run is not
// counted. One run per frame:
//
//   1. a run of 2 steps (of one solve, for a solve story) that is not timed,
//      for what the driver does on a first draw
//   2. trials, with twice the steps each time, until a run takes the time
//      wanted: a browser's clock is coarse (bench/sampling.h)
//   3. the samples: that run again, each on a GPU timer of its own
//   4. frames that only wait for the timers to report
//
// The columns:
//   ms/run     wall time of a run of `steps` steps: least and mean of the samples
//   us/step    the least, by step: with few elements, what a step costs whatever it computes
//   M items/s  elements through per second in that run, in millions: with many, the throughput
//   gpu ms     the same run by EXT_disjoint_timer_query_webgl2, which only
//              counts the GPU's own time, and how many samples it reported
//   copies/step  how often a step had the device copy a gathered array's buffer
//              into its texture: 1 for the gather story over buffers, else 0
//
// PASS and FAIL are about the computation only: every run checks the element
// it reads back, every case every element of both arrays, the copies the
// device counted (bench::copies) and the GL error flag.
// The blend story's floats are judged in ulps from the CPU's result, before
// the timing (ulp/64: after 64 steps from the start) and after it (ulp/step:
// one more step from where the timed runs ended); bench/story.h has the bounds.
// The solve stories (relax, cg) run their steps in solves of 16 from zero, a
// restart before each, so their steps are a multiple of 16 and a step's time
// has a sixteenth of a restart in it. After the timing x is judged against
// the CPU's solve, Jacobi to the bit and conjugate gradients in ulps of the
// largest element of x (ulp_lg/16; bench/solve.h has the bound), and the
// solves the restarts counted on the device against the steps that were timed.
// No time is ever judged. ?expect_extra_step makes every case expect one step
// more than it ran, ?expect_extra_copy one copy more than its steps call for
// and ?expect_extra_solve a solve story one solve more than it restarted: the
// runs that have to fail (tools/wasm/run.sh).
//
// Under the table the page says how this driver rounds an iteration of
// conjugate gradients, which is what ulp_lg/16 is made of: an iteration taken
// apart, an operation a line (bench::probe), and a solve held against the
// eight ways a CPU might round it (bench::taken), on the grids of the table
// up to 256 a side. That is said, not judged.
#include "bench/sampling.h"
#include "bench/solvers.h"
#include "bench/stories.h"

#include <emscripten/emscripten.h>
#include <emscripten/html5.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

struct Settings {
    std::vector<uint32_t> sizes;
    double wantedMs;     // a run to measure takes at least this, if its steps allow
    uint32_t mostSteps;  // each has a block of its own in the frame's uniform buffer
    uint32_t samples;    // one GPU timer each: at most Device::kTimers
};
// ?quick: enough to see every story compute, on a CPU rasterizer too.
const Settings kFull{{1u << 10, 1u << 16, 1u << 20, 1u << 22}, 100.0, 4096, 5};
const Settings kQuick{{1u << 10, 1u << 16}, 1.0, 8, 2};
constexpr uint32_t kWaitFrames = 30;  // for timers that have not reported: one that met a disjoint never does

struct Case {
    bench::Story story;
    uint32_t n;
    bool solve = false;  // a solve story: `solver` says which, and `story` is not looked at
    bench::Solver solver{};
};

std::string nameOf(const Case& c) { return c.solve ? bench::name(c.solver) : bench::name(c.story); }

struct Row {
    Case c;
    uint32_t steps = 0;
    bench::Summary wall, gpu;
    bench::Drift drift, last;  // the blend story: ulps from the CPU after a run of steps, and in the last step
    bench::Drift solved;       // a solve story: x after the last solve, in ulps of its largest element
    double copies = 0.0;       // of a gathered array into its texture, a step
    std::string error;
};

enum class Phase { Trial, Sample, Wait };

// A case being measured, on a device of its own: its timers start empty.
struct Run {
    explicit Run(Case of) : c(of), cb(dev.caps().uboAlign), steps(of.solve ? bench::kSolveSteps : 2) {}

    Case c;
    glcb::Device dev;
    glcb::CommandBuffer cb;
    bench::Stage stage;
    bench::SolveStage solving;  // the stage of a solve story
    uint32_t steps;      // always even: every run ends in the array it started from; whole solves for a solve story
    uint64_t done = 0;   // steps run so far
    Phase phase = Phase::Trial;
    std::vector<double> wall;
    uint32_t waited = 0;
    bench::Drift drift;
    std::string error;
};

struct App {
    Settings settings;
    uint32_t extraSteps = 0, extraLastSteps = 0, extraCopies = 0, extraSolves = 0;
    std::vector<Case> cases;
    size_t at = 0;
    std::unique_ptr<Run> run;
    std::vector<Row> rows;
};

bool asked(const char* word) {
    return EM_ASM_INT({ return new URLSearchParams(location.search).has(UTF8ToString($0)) ? 1 : 0; }, word) != 0;
}

void say(const std::string& verdict, const std::string& table) {
    EM_ASM({ benchDone(UTF8ToString($0), UTF8ToString($1)); }, verdict.c_str(), table.c_str());
}

// One run: recorded, submitted, and waited for by reading an element back.
double timed(Run& r, int32_t timer) {
    glcb::PassDesc pass;
    pass.raster = false;
    pass.timer = timer;
    const double before = emscripten_get_now();
    r.cb.reset();
    if (r.c.solve) bench::record(r.cb, r.solving, r.done / bench::kSolveSteps, r.steps / bench::kSolveSteps);
    else bench::record(r.cb, r.stage, r.steps, /*oneRepeat=*/true);
    r.dev.submit(pass, r.cb);
    // The read is what waits for the GPU. A counted element is also checked;
    // the blend story's floats are judged before and after the timing
    // instead, and a solve after it.
    uint32_t got = 0, want = 0;
    if (r.c.solve) {
        (void)bench::first<float>(r.dev, r.solving.x[0], r.c.n);
    } else if (r.c.story.floats) {
        (void)bench::first<float>(r.dev, r.stage.a, r.c.n);
    } else {
        got = bench::first<uint32_t>(r.dev, r.stage.a, r.c.n);
        want = bench::countStart(0) + uint32_t(r.done + r.steps);
    }
    const double ms = emscripten_get_now() - before;
    r.dev.invalidate();  // the read bound things of its own
    r.done += r.steps;
    if (got != want && r.error.empty())
        r.error = "after " + std::to_string(r.done) + " steps the first element is " + std::to_string(got) + ", not " +
                  std::to_string(want);
    return ms;
}

// The GPU times that have come in, one per sample at most.
std::vector<double> gpuTimes(const Run& r) {
    std::vector<double> ms;
    for (uint32_t timer = 0; timer < r.wall.size(); ++timer)
        if (r.dev.gpuMs(timer) > 0.0) ms.push_back(r.dev.gpuMs(timer));
    return ms;
}

void finish(App& app) {
    Run& r = *app.run;
    Row row;
    row.c = r.c;
    row.steps = r.steps;
    row.error = r.error;
    row.drift = r.drift;
    if (row.error.empty() && r.c.solve) {
        row.solved = bench::judgeSolve(r.dev, r.solving, app.extraSteps);
        const GLenum error = glGetError();
        row.error = error != GL_NO_ERROR ? "GL error " + std::to_string(error) : row.solved.wrong;
        // The steps the times are divided by, and the solves the device counted.
        if (row.error.empty()) row.error = bench::mistallied(r.dev, r.solving, r.done, app.extraSolves);
        if (row.error.empty()) row.error = bench::miscopied(r.dev, r.solving, r.done, app.extraCopies);
        row.copies = double(r.dev.gatherCopies()) / double(r.done);
    } else if (row.error.empty()) {
        if (r.c.story.floats) row.last = bench::oneMoreStep(r.dev, r.stage, app.extraLastSteps);
        const std::string wrong =
            r.c.story.floats ? row.last.wrong : bench::wrong(r.dev, r.stage, r.done + app.extraSteps);
        const GLenum error = glGetError();
        row.error = error != GL_NO_ERROR ? "GL error " + std::to_string(error) : wrong;
        // The steps of the runs. The blend story ran more, before and after
        // them, but a story that gathers nothing has no copy to count in any.
        if (row.error.empty()) row.error = bench::miscopied(r.dev, r.stage, r.done, app.extraCopies);
        row.copies = double(r.dev.gatherCopies()) / double(r.done);
    }
    row.wall = bench::summarize(r.wall);
    row.gpu = bench::summarize(gpuTimes(r));
    app.rows.push_back(row);
    app.run.reset();
    ++app.at;
}

// How this driver rounds an iteration of conjugate gradients: said, not
// judged. Where it could not be found out, why.
std::string rounding(const std::vector<uint32_t>& sizes) {
    glcb::Device dev;
    const bench::Probe probe = bench::probe(dev, 1u << 16);
    std::string said = "\nan iteration of conjugate gradients over " + std::to_string(probe.n) +
                       ", an operation a line\n" + (probe.ok() ? bench::said(probe) : probe.why) + "\n";
    // The CPU takes eight solves for each, a fifth of a second apiece at 256
    // a side in this page's wasm: a larger grid would take the page past the
    // minute it is given (tools/wasm/page.js).
    for (const uint32_t n : sizes)
        if (n <= 1u << 16) said += bench::said(bench::taken(dev, n)) + "\n";
    const GLenum error = glGetError();
    return error == GL_NO_ERROR ? said : "\nno word on the rounding: GL error " + std::to_string(error) + "\n";
}

void report(const App& app) {
    std::string table = "story             elements  steps    ms/run    (mean)   us/step  M items/s    gpu ms    (mean)  of";
    table += "  ulp/" + std::to_string(bench::kAccuracySteps) + " ulp/step ulp_lg/" + std::to_string(bench::kSolveSteps) +
             " copies/step\n";
    std::string failures;
    for (const Row& row : app.rows) {
        const std::string story = nameOf(row.c);
        char line[200];
        if (!row.error.empty()) {
            failures += " | " + story + " over " + std::to_string(row.c.n) + ": " + row.error;
            std::snprintf(line, sizeof line, "%-16s %9u  %s\n", story.c_str(), unsigned(row.c.n), row.error.c_str());
            table += line;
            continue;
        }
        const double perStep = row.wall.min / row.steps * 1000.0;
        const double rate = row.wall.min > 0.0 ? double(row.c.n) * row.steps / row.wall.min * 1e-3 : 0.0;
        std::snprintf(line, sizeof line, "%-16s %9u %6u %9.2f %9.2f %9.2f %10.1f", story.c_str(), unsigned(row.c.n),
                      unsigned(row.steps), row.wall.min, row.wall.mean, perStep, rate);
        table += line;
        if (row.gpu.count == 0) std::snprintf(line, sizeof line, " %9s %9s %3u", "-", "-", 0u);
        else std::snprintf(line, sizeof line, " %9.2f %9.2f %3u", row.gpu.min, row.gpu.mean, unsigned(row.gpu.count));
        table += line;
        // Counted steps are the same or wrong; only floats have a distance.
        if (row.c.solve) std::snprintf(line, sizeof line, " %7s %8s %9u", "-", "-", unsigned(row.solved.worst));
        else if (!row.c.story.floats) std::snprintf(line, sizeof line, " %7s %8s %9s", "-", "-", "-");
        else std::snprintf(line, sizeof line, " %7u %8u %9s", unsigned(row.drift.worst), unsigned(row.last.worst), "-");
        table += line;
        std::snprintf(line, sizeof line, " %11.2f\n", row.copies);
        table += line;
    }
    table += rounding(app.settings.sizes);
    say(failures.empty() ? "PASS | " + std::to_string(app.rows.size()) + " cases computed what they timed" : "FAIL" + failures,
        table);
    emscripten_cancel_main_loop();
}

void frame(void* arg) {
    App& app = *static_cast<App*>(arg);
    if (!app.run) {
        if (app.at == app.cases.size()) return report(app);
        app.run = std::make_unique<Run>(app.cases[app.at]);
        Run& r = *app.run;
        if (r.c.solve) {
            r.solving = bench::solveStage(r.dev, r.c.solver, r.c.n);
            r.error = r.solving.why;
        } else {
            r.stage = bench::stage(r.dev, r.c.story, r.c.n);
            r.error = r.stage.why;
        }
        if (r.error.empty() && !r.c.solve && r.c.story.floats) {
            r.drift = bench::accuracyRun(r.dev, r.stage, app.extraSteps);
            r.error = r.drift.wrong;
        }
        if (r.error.empty()) timed(r, -1);  // not counted
        if (!r.error.empty()) finish(app);
        return;
    }
    Run& r = *app.run;
    if (r.phase == Phase::Trial) {
        const double ms = timed(r, -1);
        const uint32_t next = bench::nextSteps(r.steps, ms, app.settings.wantedMs, app.settings.mostSteps);
        if (next == r.steps) r.phase = Phase::Sample;
        r.steps = next;
    } else if (r.phase == Phase::Sample) {
        r.wall.push_back(timed(r, int32_t(r.wall.size())));
        if (r.wall.size() == app.settings.samples) r.phase = Phase::Wait;
    } else {
        // A timer reports a frame or more after its pass, and a submit collects what has come.
        if (r.dev.caps().timerQuery && gpuTimes(r).size() < r.wall.size() && r.waited++ < kWaitFrames) {
            glcb::PassDesc pass;
            pass.raster = false;
            r.cb.reset();
            r.dev.submit(pass, r.cb);
            return;
        }
        return finish(app);
    }
    if (!r.error.empty()) finish(app);
}

}  // namespace

int main() {
    EmscriptenWebGLContextAttributes attributes;
    emscripten_webgl_init_context_attributes(&attributes);
    attributes.majorVersion = 2;
    attributes.antialias = false;
    attributes.enableExtensionsByDefault = false;  // as on a plain WebGL page: off until asked for
    attributes.powerPreference = EM_WEBGL_POWER_PREFERENCE_HIGH_PERFORMANCE;  // of two GPUs, the one for this
    const EMSCRIPTEN_WEBGL_CONTEXT_HANDLE context = emscripten_webgl_create_context("#canvas", &attributes);
    if (context <= 0 || emscripten_webgl_make_context_current(context) != EMSCRIPTEN_RESULT_SUCCESS) {
        say("FAIL | no WebGL2 context", "");
        return 1;
    }

    // Never destroyed: the main loop below does not return to this frame.
    App& app = *new App;
    app.settings = asked("quick") ? kQuick : kFull;
    app.extraSteps = asked("expect_extra_step") ? 1 : 0;
    app.extraLastSteps = asked("expect_extra_last_step") ? 1 : 0;
    app.extraCopies = asked("expect_extra_copy") ? 1 : 0;
    app.extraSolves = asked("expect_extra_solve") ? 1 : 0;
    for (const bool grid : {false, true})
        for (const bool gathers : {false, true})
            for (const uint32_t n : app.settings.sizes) app.cases.push_back({{grid, gathers}, n});
    for (const bool grid : {false, true})
        for (const uint32_t n : app.settings.sizes) app.cases.push_back({{grid, /*gathers=*/false, /*floats=*/true}, n});
    // The sizes are squares: grids of 32, 256, 1024 and 2048 a side.
    for (const bench::Solver solver : {bench::Solver::Relax, bench::Solver::Cg})
        for (const uint32_t n : app.settings.sizes) app.cases.push_back({{}, n, /*solve=*/true, solver});
    emscripten_set_main_loop_arg(frame, &app, 0, true);
    return 0;
}
