// Demo: demo/race.h on the WebGL2 context of a page, paced by race_pace.h.
//
//   bazel build --config=wasm //demo:race_wasm
//   python3 -m http.server 8000        # from the workspace root, then open /demo/race.html
//
// ?side=256 sets the grid. ?report judges the first race once conjugate
// gradients get no further (race::wrong) and says so to tools/wasm/page.js;
// ?report&expect_jacobi_x_for_cg holds the conjugate gradients' residual to
// Jacobi's x, and ?report&expect_cg_x_for_jacobi Jacobi's to theirs:
// judgements that have to fail, each on its own residual.
#include "demo/race.h"
#include "demo/race_pace.h"
#include "demo/race_problem.h"

#include <GLES3/gl3.h>
#include <emscripten/emscripten.h>
#include <emscripten/html5.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

struct App {
    glcb::Device dev;
    glcb::CommandBuffer cb{dev.caps().uboAlign};
    std::unique_ptr<race::Race> sim;
    race::Pace pace;
    bool report = false, jacobiXForCg = false, cgXForJacobi = false, reported = false;
    double jacobi = 1.0, cg = 1.0;      // the residuals, of |b|
    double saidAt = 0.0;
    double jacobiMs = 0.0, cgMs = 0.0;  // the GPU's time for a step of each, where the browser has a timer
    uint32_t lastSteps = 0, sameSteps = 0;  // Jacobi's steps a frame, and the frames since they last changed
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

void say(const std::string& jacobi, const std::string& cg) {
    EM_ASM({ raceSays(UTF8ToString($0), UTF8ToString($1)); }, jacobi.c_str(), cg.c_str());
}

// The page's verdict, and what it says under it.
void reports(const std::string& verdict, const std::string& said) {
    EM_ASM({ raceReports(UTF8ToString($0), UTF8ToString($1)); }, verdict.c_str(), said.c_str());
}

// The first race, judged where conjugate gradients got no further: the
// residuals the device summed against the CPU's of the x read back.
void judge(App& app) {
    race::Race& sim = *app.sim;
    const uint32_t side = sim.side(), maxSide = app.dev.caps().textureSize;
    const std::vector<float> b = race::charges(side), jacobiX = sim.x(race::Lane::Jacobi), cgX = sim.x(race::Lane::Cg);
    app.dev.invalidate();
    race::Finish f;
    f.iterations = app.pace.cgDoneAt();
    f.jacobi = app.jacobi;
    f.cg = app.cg;
    f.jacobiOnCpu = race::residualOf(b, app.cgXForJacobi ? cgX : jacobiX, side, maxSide);
    f.cgOnCpu = race::residualOf(b, app.jacobiXForCg ? jacobiX : cgX, side, maxSide);
    while (glGetError() != GL_NO_ERROR) ++f.glErrors;
    const std::string why = race::wrong(f);
    char said[300];
    std::snprintf(said, sizeof said,
                  "a grid of %u by %u: conjugate gradients left %.3e of b after %llu iterations, Jacobi %.3e after as "
                  "many steps; the CPU's of their x: %.3e and %.3e",
                  unsigned(side), unsigned(side), f.cg, static_cast<unsigned long long>(f.iterations), f.jacobi,
                  f.cgOnCpu, f.jacobiOnCpu);
    reports(why.empty() ? "PASS" : "FAIL | " + why, said);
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
        const uint32_t steps = pace.jacobiSteps(), iterations = pace.cgIterations();
        compute.timer = 0;
        app.cb.reset();
        sim.recordJacobi(app.cb, steps);
        app.dev.submit(compute, app.cb);
        // Device::gpuMs is of a frame a few before (its ring holds four
        // queries): it is divided by this frame's steps only once they have
        // held for twice that.
        app.sameSteps = steps == app.lastSteps ? app.sameSteps + 1 : 0;
        app.lastSteps = steps;
        if (app.sameSteps >= 8 && app.dev.gpuMs(0) > 0.0) app.jacobiMs = app.dev.gpuMs(0) / steps;
        if (iterations) {
            compute.timer = 1;
            app.cb.reset();
            sim.recordCg(app.cb, iterations);
            app.dev.submit(compute, app.cb);
            if (app.dev.gpuMs(1) > 0.0) app.cgMs = app.dev.gpuMs(1) / iterations;
        }
        compute.timer = -1;
        app.cb.reset();
        sim.recordResiduals(app.cb);
        app.dev.submit(compute, app.cb);
        app.jacobi = sim.residual(race::Lane::Jacobi);
        app.cg = sim.residual(race::Lane::Cg);
        app.dev.invalidate();  // the reads bound things of their own
        pace.stepsTook(emscripten_get_now() - now);  // the reads waited for the steps
        EM_ASM({ racePoint($0, $1, $2, $3); }, double(sim.jacobiSteps()), app.jacobi, double(sim.cgIterations()), app.cg);
        pace.after(now, sim.jacobiSteps(), app.jacobi, sim.cgIterations(), app.cg);
        if (app.report && !app.reported && pace.cgDoneAt() != 0) {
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
    char jacobi[300], cg[300], timed[80] = "", rate[40] = "resting";
    if (app.jacobiMs > 0.0) std::snprintf(timed, sizeof timed, "\n%.3f ms of GPU a step", app.jacobiMs);
    if (pace.phase() != race::Phase::Rest) std::snprintf(rate, sizeof rate, "%u a frame", unsigned(pace.jacobiSteps()));
    std::snprintf(jacobi, sizeof jacobi, "Jacobi\n%llu steps, %s\nresidual %.2e of |b|%s",
                  static_cast<unsigned long long>(sim.jacobiSteps()), rate, app.jacobi, timed);
    timed[0] = 0;
    if (app.cgMs > 0.0) std::snprintf(timed, sizeof timed, "\n%.3f ms of GPU an iteration", app.cgMs);
    std::snprintf(cg, sizeof cg, "conjugate gradients\n%llu iterations%s\nresidual %.2e of |b|%s",
                  static_cast<unsigned long long>(sim.cgIterations()),
                  pace.cgDoneAt() != 0 ? ": no further in 32-bit floats" : "", app.cg, timed);
    say(jacobi, cg);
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
    app.sim = std::make_unique<race::Race>(app.dev, asked("side", 256));
    if (!app.sim->ok()) {
        reports("FAIL | the race could not be made: " + app.sim->why(), "");
        return 1;
    }
    app.report = has("report");
    app.jacobiXForCg = has("expect_jacobi_x_for_cg");
    app.cgXForJacobi = has("expect_cg_x_for_jacobi");
    emscripten_set_main_loop_arg(frame, &app, 0, true);
    return 0;
}
