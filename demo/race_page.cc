// Demo: demo/race.h on the WebGL2 context of a page.
//
//   bazel build --config=wasm //demo:race_wasm
//   python3 -m http.server 8000        # from the workspace root, then open /demo/race.html
//
// ?side=256 sets the grid. Both solvers start from zero and take two steps a
// frame until conjugate gradients get no further (in 32-bit floats the
// residual stops falling); then Jacobi goes on alone, as many steps a frame
// as a frame has time for, until its residual is within twice that or it has
// taken 400 times the steps. Then both start again.
#include "demo/race.h"

#include <emscripten/emscripten.h>
#include <emscripten/html5.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

namespace {

constexpr uint32_t kPace = 2;          // steps of each a frame, while both run
constexpr uint32_t kPatience = 64;     // iterations without a twentieth less residual: no further
constexpr uint32_t kMostSteps = 1024;  // Jacobi steps in one frame: each has a block in the frame's uniform buffer
constexpr double kRestMs = 4000.0;     // the end of a race stays on the page this long

enum class Phase { Both, JacobiAlone, Rest };

struct App {
    glcb::Device dev;
    glcb::CommandBuffer cb{dev.caps().uboAlign};
    std::unique_ptr<race::Race> sim;
    Phase phase = Phase::Both;
    bool restart = true;
    uint32_t jacobiAFrame = kPace;
    double jacobi = 1.0, cg = 1.0;      // the residuals, of |b|
    double best = 1.0;                  // the least the conjugate gradients' has been
    uint64_t bestAt = 0, cgDoneAt = 0;  // in iterations
    double last = 0.0, restSince = 0.0, saidAt = 0.0;
    double jacobiMs = 0.0, cgMs = 0.0;  // the GPU's time for a step of each, where the browser has a timer
};

uint32_t asked(const char* name, uint32_t otherwise) {
    return uint32_t(EM_ASM_INT({
        const value = new URLSearchParams(location.search).get(UTF8ToString($0));
        return value === null ? $1 : Math.max(1, parseInt(value) || $1);
    }, name, otherwise));
}

void say(const std::string& jacobi, const std::string& cg) {
    EM_ASM({ raceSays(UTF8ToString($0), UTF8ToString($1)); }, jacobi.c_str(), cg.c_str());
}

void frame(void* arg) {
    App& app = *static_cast<App*>(arg);
    race::Race& sim = *app.sim;
    int width = 0, height = 0;
    emscripten_get_canvas_element_size("#canvas", &width, &height);
    const double now = emscripten_get_now();
    const double frameMs = now - app.last;
    app.last = now;

    glcb::PassDesc compute;
    compute.raster = false;
    if (app.phase == Phase::Rest && now - app.restSince > kRestMs) {
        app.phase = Phase::Both;
        app.restart = true;
    }
    if (app.restart) {
        app.cb.reset();
        sim.recordRestart(app.cb);
        app.dev.submit(compute, app.cb);
        app.restart = false;
        app.jacobiAFrame = kPace;
        app.best = 1.0;
        app.bestAt = app.cgDoneAt = 0;
        emscripten_run_script("raceRestarts()");
    }
    if (app.phase != Phase::Rest) {
        // Jacobi alone takes what a frame has time for.
        if (app.phase == Phase::JacobiAlone) {
            if (frameMs < 14.0 && app.jacobiAFrame < kMostSteps) app.jacobiAFrame *= 2;
            else if (frameMs > 30.0 && app.jacobiAFrame > kPace) app.jacobiAFrame /= 2;
        }
        compute.timer = 0;
        app.cb.reset();
        sim.recordJacobi(app.cb, app.jacobiAFrame);
        app.dev.submit(compute, app.cb);
        if (app.dev.gpuMs(0) > 0.0) app.jacobiMs = app.dev.gpuMs(0) / app.jacobiAFrame;
        if (app.phase == Phase::Both) {
            compute.timer = 1;
            app.cb.reset();
            sim.recordCg(app.cb, kPace);
            app.dev.submit(compute, app.cb);
            if (app.dev.gpuMs(1) > 0.0) app.cgMs = app.dev.gpuMs(1) / kPace;
        }
        compute.timer = -1;
        app.cb.reset();
        sim.recordResiduals(app.cb);
        app.dev.submit(compute, app.cb);
        app.jacobi = sim.residual(0);
        app.cg = sim.residual(1);
        app.dev.invalidate();  // the reads bound things of their own
        EM_ASM({ racePoint($0, $1, $2, $3); }, double(sim.jacobiSteps()), app.jacobi, double(sim.cgIterations()), app.cg);

        if (app.phase == Phase::Both) {
            if (app.cg < app.best * 0.95) {
                app.best = app.cg;
                app.bestAt = sim.cgIterations();
            } else if (sim.cgIterations() - app.bestAt >= kPatience) {
                app.cgDoneAt = sim.cgIterations();
                app.phase = Phase::JacobiAlone;
            }
        } else if (app.jacobi <= 2.0 * app.cg || sim.jacobiSteps() >= 400 * app.cgDoneAt) {
            app.phase = Phase::Rest;
            app.restSince = now;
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
    char jacobi[300], cg[300], timed[80] = "";
    if (app.jacobiMs > 0.0) std::snprintf(timed, sizeof timed, "\n%.3f ms of GPU a step", app.jacobiMs);
    std::snprintf(jacobi, sizeof jacobi, "Jacobi\n%llu steps, %u a frame\nresidual %.2e of |b|%s",
                  static_cast<unsigned long long>(sim.jacobiSteps()), app.phase == Phase::Rest ? 0u : unsigned(app.jacobiAFrame),
                  app.jacobi, timed);
    timed[0] = 0;
    if (app.cgMs > 0.0) std::snprintf(timed, sizeof timed, "\n%.3f ms of GPU an iteration", app.cgMs);
    std::snprintf(cg, sizeof cg, "conjugate gradients\n%llu iterations%s\nresidual %.2e of |b|%s",
                  static_cast<unsigned long long>(sim.cgIterations()),
                  app.phase == Phase::Both ? "" : ": no further in 32-bit floats", app.cg, timed);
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
        say("no WebGL2 context", "");
        return 1;
    }

    // Never destroyed: the main loop below does not return to this frame.
    App& app = *new App;
    if (!app.dev.profile().floatTargets) {
        say("this browser cannot draw into float textures (EXT_color_buffer_float)", "");
        return 1;
    }
    app.sim = std::make_unique<race::Race>(app.dev, asked("side", 256));
    if (!app.sim->ok()) {
        say("the race could not be made: " + app.sim->why(), "");
        return 1;
    }
    app.last = emscripten_get_now();
    emscripten_set_main_loop_arg(frame, &app, 0, true);
    return 0;
}
