// Demo: demo/race.h on the WebGL2 context of a page, paced by race_pace.h.
//
//   bazel build --config=wasm //demo:race_wasm
//   python3 -m http.server 8000        # from the workspace root, then open /demo/race.html
//
// ?side=256 sets the grid, from 32 a side up, and ?medium=vacuum takes the
// slab of water away.
// ?report judges the first race once the conjugate gradients with Jacobi's
// preconditioner get no further (race::wrong) and says so to
// tools/wasm/page.js. ?report&expect_jacobi_x_for_cg holds the residual of
// the conjugate gradients without a preconditioner to Jacobi's x,
// ?report&expect_cg_x_for_jacobi Jacobi's to theirs and
// ?report&expect_cg_x_for_pcg the preconditioned's to theirs: judgements
// that have to fail, each on its own residual.
#include "demo/race.h"
#include "demo/race_pace.h"
#include "demo/race_problem.h"

#include <GLES3/gl3.h>
#include <emscripten/emscripten.h>
#include <emscripten/html5.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kSmallestSide = 32;  // of the grids the page races

// The GPU's time for a step of one solver, where the browser has a timer.
// Device::gpuMs is of a frame a few before (its ring holds four queries): it
// is divided by this frame's steps only once they have held for twice that.
struct Timed {
    uint32_t last = 0, same = 0;  // the steps of the last frame that took any, and the frames since they changed
    double ms = 0.0;
    void took(uint32_t steps, double gpuMs) {
        same = steps == last ? same + 1 : 0;
        last = steps;
        if (same >= 8 && gpuMs > 0.0) ms = gpuMs / steps;
    }
};

struct App {
    glcb::Device dev;
    glcb::CommandBuffer cb{dev.caps().uboAlign};
    std::unique_ptr<race::Race> sim;
    race::Pace pace;
    bool report = false, jacobiXForCg = false, cgXForJacobi = false, cgXForPcg = false, reported = false;
    double jacobi = 1.0, cg = 1.0, pcg = 1.0;  // the residuals, of |b|
    double saidAt = 0.0;
    Timed timed[3];  // by race::Lane, each on the timer of that number
};

bool has(const char* word) {
    return EM_ASM_INT({ return new URLSearchParams(location.search).has(UTF8ToString($0)) ? 1 : 0; }, word) != 0;
}

uint32_t asked(const char* name, uint32_t otherwise) {
    return uint32_t(EM_ASM_INT({
        const value = new URLSearchParams(location.search).get(UTF8ToString($0));
        return value === null ? $1 : Math.max(1, parseInt(value) || $1);
    }, name, otherwise));
}

race::Medium medium() {
    const bool vacuum =
        EM_ASM_INT({ return new URLSearchParams(location.search).get(UTF8ToString($0)) === "vacuum" ? 1 : 0; }, "medium") != 0;
    return vacuum ? race::Medium::Vacuum : race::Medium::Slab;
}

void say(const std::string& jacobi, const std::string& cg, const std::string& pcg) {
    EM_ASM({ raceSays(UTF8ToString($0), UTF8ToString($1), UTF8ToString($2)); }, jacobi.c_str(), cg.c_str(), pcg.c_str());
}

// The page's verdict, and what it says under it.
void reports(const std::string& verdict, const std::string& said) {
    EM_ASM({ raceReports(UTF8ToString($0), UTF8ToString($1)); }, verdict.c_str(), said.c_str());
}

// The first race, judged where the preconditioned conjugate gradients got no
// further: the residuals the device summed against the CPU's of the x read back.
void judge(App& app) {
    race::Race& sim = *app.sim;
    const uint32_t side = sim.side(), maxSide = app.dev.caps().textureSize;
    const std::vector<float> b = race::charges(side), jacobiX = sim.x(race::Lane::Jacobi), cgX = sim.x(race::Lane::Cg),
                             pcgX = sim.x(race::Lane::Pcg);
    app.dev.invalidate();
    const race::Stencil a = race::stencil(side, sim.medium());
    race::Finish f;
    f.medium = sim.medium();
    f.iterations = app.pace.doneAt();
    f.jacobi = app.jacobi;
    f.cg = app.cg;
    f.pcg = app.pcg;
    f.jacobiOnCpu = race::residualOf(b, app.cgXForJacobi ? cgX : jacobiX, a, maxSide);
    f.cgOnCpu = race::residualOf(b, app.jacobiXForCg ? jacobiX : cgX, a, maxSide);
    f.pcgOnCpu = race::residualOf(b, app.cgXForPcg ? cgX : pcgX, a, maxSide);
    while (glGetError() != GL_NO_ERROR) ++f.glErrors;
    const std::string why = race::wrong(f);
    char said[400];
    std::snprintf(said, sizeof said,
                  "a grid of %u by %u %s: after %llu iterations conjugate gradients left %.3e of b with Jacobi's "
                  "preconditioner and %.3e without, Jacobi %.3e after as many steps; the CPU's of their x: %.3e, %.3e "
                  "and %.3e",
                  unsigned(side), unsigned(side), sim.medium() == race::Medium::Slab ? "across a slab of water" : "in vacuum",
                  static_cast<unsigned long long>(f.iterations), f.pcg, f.cg, f.jacobi, f.pcgOnCpu, f.cgOnCpu,
                  f.jacobiOnCpu);
    reports(why.empty() ? "PASS" : "FAIL | " + why, said);
}

// What a lane is doing this frame: its steps a frame, or why it takes none.
std::string doing(const race::Pace& pace, uint32_t steps, const char* idle) {
    char text[60];
    if (pace.phase() == race::Phase::Rest) return "resting";
    if (steps == 0) return idle;
    std::snprintf(text, sizeof text, "%u a frame", unsigned(steps));
    return text;
}

std::string timedAs(const Timed& t, const char* step) {
    char text[80] = "";
    if (t.ms > 0.0) std::snprintf(text, sizeof text, "\n%.3f ms of GPU %s", t.ms, step);
    return text;
}

void frame(void* arg) {
    App& app = *static_cast<App*>(arg);
    race::Race& sim = *app.sim;
    race::Pace& pace = app.pace;
    int width = 0, height = 0;
    emscripten_get_canvas_element_size("#canvas", &width, &height);
    const double now = emscripten_get_now();

    glcb::PassDesc compute;
    compute.raster = false;
    if (pace.startsAgain(now)) {
        app.cb.reset();
        sim.recordRestart(app.cb);
        app.dev.submit(compute, app.cb);
        emscripten_run_script("raceRestarts()");
    }
    if (pace.phase() != race::Phase::Rest) {
        const uint32_t steps[3] = {pace.jacobiSteps(), pace.cgIterations(), pace.pcgIterations()};
        for (int lane = 0; lane < 3; ++lane) {
            if (steps[lane] == 0) continue;
            compute.timer = lane;
            app.cb.reset();
            if (lane == 0) sim.recordJacobi(app.cb, steps[0]);
            else sim.recordCg(app.cb, steps[lane], lane == 1 ? race::Preconditioner::None : race::Preconditioner::Jacobi);
            app.dev.submit(compute, app.cb);
            app.timed[lane].took(steps[lane], app.dev.gpuMs(uint32_t(lane)));
        }
        compute.timer = -1;
        app.cb.reset();
        sim.recordResiduals(app.cb);
        app.dev.submit(compute, app.cb);
        app.jacobi = sim.residual(race::Lane::Jacobi);
        app.cg = sim.residual(race::Lane::Cg);
        app.pcg = sim.residual(race::Lane::Pcg);
        app.dev.invalidate();  // the reads bound things of their own
        pace.stepsTook(emscripten_get_now() - now);  // the reads waited for the steps
        const uint64_t jacobiSteps = sim.jacobiSteps(), cgIterations = sim.cgIterations(),
                       pcgIterations = sim.cgIterations(race::Preconditioner::Jacobi);
        EM_ASM({ racePoint($0, $1, $2, $3, $4, $5); }, double(jacobiSteps), app.jacobi, double(cgIterations), app.cg,
               double(pcgIterations), app.pcg);
        pace.after(now, {jacobiSteps, app.jacobi}, {cgIterations, app.cg}, {pcgIterations, app.pcg});
        if (app.report && !app.reported && pace.doneAt() != 0) {
            app.reported = true;
            judge(app);
        }
    }

    glcb::PassDesc picture;
    picture.width = width;
    picture.height = height;
    app.cb.reset();
    // The potential of a disc of charge grows with its area: brightest where the largest disc is.
    sim.recordDraw(app.cb, width, height, 0.004f * float(sim.side()) * float(sim.side()));
    app.dev.submit(picture, app.cb);

    if (now - app.saidAt < 250.0) return;
    app.saidAt = now;
    char jacobi[300], cg[300], pcg[300];
    std::snprintf(jacobi, sizeof jacobi, "Jacobi\n%llu steps, %s\nresidual %.2e of |b|%s",
                  static_cast<unsigned long long>(sim.jacobiSteps()),
                  doing(pace, pace.jacobiSteps(), "waiting").c_str(), app.jacobi,
                  timedAs(app.timed[0], "a step").c_str());
    std::snprintf(cg, sizeof cg, "conjugate gradients\n%llu iterations, %s\nresidual %.2e of |b|%s",
                  static_cast<unsigned long long>(sim.cgIterations()),
                  doing(pace, pace.cgIterations(), "stopped").c_str(), app.cg,
                  timedAs(app.timed[1], "an iteration").c_str());
    std::snprintf(pcg, sizeof pcg, "with Jacobi's preconditioner\n%llu iterations, %s\nresidual %.2e of |b|%s",
                  static_cast<unsigned long long>(sim.cgIterations(race::Preconditioner::Jacobi)),
                  doing(pace, pace.pcgIterations(), "no further").c_str(), app.pcg,
                  timedAs(app.timed[2], "an iteration").c_str());
    say(jacobi, cg, pcg);
}

}  // namespace

int main() {
    EmscriptenWebGLContextAttributes attributes;
    emscripten_webgl_init_context_attributes(&attributes);
    attributes.majorVersion = 2;
    attributes.antialias = false;
    attributes.alpha = false;
    attributes.depth = false;
    attributes.enableExtensionsByDefault = false;  // as on a plain WebGL page: off until asked for
    attributes.powerPreference = EM_WEBGL_POWER_PREFERENCE_HIGH_PERFORMANCE;
    const EMSCRIPTEN_WEBGL_CONTEXT_HANDLE context = emscripten_webgl_create_context("#canvas", &attributes);
    if (context <= 0 || emscripten_webgl_make_context_current(context) != EMSCRIPTEN_RESULT_SUCCESS) {
        reports("FAIL | no WebGL2 context", "");
        return 1;
    }

    // Never destroyed: the main loop below does not return to this frame.
    App& app = *new App;
    if (!app.dev.profile().floatTargets) {
        reports("FAIL | this browser cannot draw into float textures (EXT_color_buffer_float)", "");
        return 1;
    }
    // Below 32 a side conjugate gradients take r.z to zero, and the next alpha
    // to 0 / 0, within the iterations that judge whether they get any further:
    // on 8 a side with Jacobi's preconditioner, from iteration 60 of 84.
    app.sim = std::make_unique<race::Race>(app.dev, std::max(asked("side", 256), kSmallestSide), medium());
    if (!app.sim->ok()) {
        reports("FAIL | the race could not be made: " + app.sim->why(), "");
        return 1;
    }
    app.report = has("report");
    app.jacobiXForCg = has("expect_jacobi_x_for_cg");
    app.cgXForJacobi = has("expect_cg_x_for_jacobi");
    app.cgXForPcg = has("expect_cg_x_for_pcg");
    emscripten_set_main_loop_arg(frame, &app, 0, true);
    return 0;
}
