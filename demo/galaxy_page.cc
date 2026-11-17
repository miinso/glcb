// Demo: demo/galaxy.h on the WebGL2 context of a page.
//
//   bazel build --config=wasm //demo:galaxy_wasm
//   python3 -m http.server 8000        # from the workspace root, then open /demo/galaxy.html
//
// ?n=1048576 sets the particles, ?bodies=24 the massive bodies and ?steps=2
// the steps per frame. The page's corner says what a frame cost.
#include "demo/galaxy.h"

#include <emscripten/emscripten.h>
#include <emscripten/html5.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

namespace {

struct App {
    glcb::Device dev;
    glcb::CommandBuffer compute{dev.caps().uboAlign}, draw{dev.caps().uboAlign};
    galaxy::Settings settings;
    std::unique_ptr<galaxy::Galaxy> sim;
    uint32_t frame = 0;
    double since = 0.0;       // when the frames now being counted started
    uint32_t counted = 0;
    uint64_t copiesAtStart = 0;
};

uint32_t asked(const char* name, uint32_t otherwise) {
    return uint32_t(EM_ASM_INT({
        const value = new URLSearchParams(location.search).get(UTF8ToString($0));
        return value === null ? $1 : Math.max(1, parseInt(value) || $1);
    }, name, otherwise));
}

void say(const std::string& text) {
    EM_ASM({ galaxySays(UTF8ToString($0)); }, text.c_str());
}

void frame(void* arg) {
    App& app = *static_cast<App*>(arg);
    int width = 0, height = 0;
    emscripten_get_canvas_element_size("#canvas", &width, &height);

    glcb::PassDesc step;
    step.raster = false;
    step.timer = 0;
    app.compute.reset();
    app.sim->recordSteps(app.compute);
    app.dev.submit(step, app.compute);

    glcb::PassDesc picture;
    picture.width = width;
    picture.height = height;
    picture.color[0] = 0.005f, picture.color[1] = 0.005f, picture.color[2] = 0.015f;
    picture.timer = 1;
    const float angle = float(app.frame) * 0.0015f;
    const galaxy::Mat4 viewProj = galaxy::multiply(galaxy::perspective(0.9f, float(width) / float(height), 0.1f, 100.0f),
                                                   galaxy::orbitCamera(angle, 13.0f, 6.0f));
    // Fewer particles are drawn larger and brighter, so the picture keeps its weight.
    const float many = float(app.settings.particles) / 262144.0f;
    app.draw.reset();
    app.sim->recordDraw(app.draw, viewProj, many > 2.0f ? 1.0f : 2.0f, 0.22f / (many > 1.0f ? many : 1.0f) + 0.03f);
    app.dev.submit(picture, app.draw);
    ++app.frame;

    // Twice a second: what the frames since the last report cost.
    const double now = emscripten_get_now();
    if (++app.counted < 4 || now - app.since < 500.0) return;
    const double frameMs = (now - app.since) / app.counted;
    const double perStep = double(app.settings.particles + app.settings.bodies);
    const double interactions = perStep * app.settings.bodies * app.settings.substeps * 1000.0 / frameMs;
    char text[600];
    char gpu[120] = "GPU timer: not in this browser";
    if (app.dev.caps().timerQuery)
        std::snprintf(gpu, sizeof gpu, "GPU time: %.2f ms to step, %.2f ms to draw", app.dev.gpuMs(0), app.dev.gpuMs(1));
    std::snprintf(text, sizeof text,
                  "%u particles round %u bodies, %u steps a frame\n"
                  "%.1f frames a second (%.2f ms a frame)\n"
                  "%s\n"
                  "%.0f million pulls a second, in a kernel of 9 lines\n"
                  "copies of a gathered array: %llu in %llu steps",
                  unsigned(app.settings.particles), unsigned(app.settings.bodies), unsigned(app.settings.substeps),
                  1000.0 / frameMs, frameMs, gpu, interactions * 1e-6,
                  static_cast<unsigned long long>(app.dev.gatherCopies() - app.copiesAtStart),
                  static_cast<unsigned long long>(app.sim->steps()));
    say(text);
    app.since = now;
    app.counted = 0;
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
        say("no WebGL2 context");
        return 1;
    }

    // Never destroyed: the main loop below does not return to this frame.
    App& app = *new App;
    app.settings.particles = asked("n", app.settings.particles);
    app.settings.bodies = asked("bodies", app.settings.bodies);
    app.settings.substeps = asked("steps", app.settings.substeps);
    if (!app.dev.profile().floatTargets) {
        say("this browser cannot draw into float textures (EXT_color_buffer_float)");
        return 1;
    }
    app.sim = std::make_unique<galaxy::Galaxy>(app.dev, app.settings);
    if (!app.sim->ok()) {
        say("the galaxy could not be made: " + app.sim->why());
        return 1;
    }
    app.copiesAtStart = app.dev.gatherCopies();
    app.since = emscripten_get_now();
    emscripten_set_main_loop_arg(frame, &app, 0, true);
    return 0;
}
