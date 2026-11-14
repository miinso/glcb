// Feature: the library built by emcc, running on the WebGL2 context of a page
//
//   tools/wasm/run.sh        builds this and runs smoke.html in headless Chrome
//
// By hand: bazel build --config=wasm //test/wasm:smoke_wasm, then open
// smoke.html. The page title starts with PASS or FAIL.
#include "glcb/glcb_flecs.h"

#include <emscripten/emscripten.h>
#include <emscripten/html5.h>

#include <cstdlib>
#include <string>

namespace {

constexpr int kCanvas = 16;       // smoke.html's canvas is 16 x 16
constexpr int kMaxFrames = 120;   // a readback takes one to three submits
constexpr uint8_t kExpected[4] = {255, 51, 153, 255};

struct Frame {
    float color[4];
};

struct App {
    glcb::Device dev;
    flecs::world world;
    int frames = 0;
};

std::string list(const uint8_t* bytes, uint32_t n) {
    std::string out;
    for (uint32_t i = 0; i < n; ++i) out += (i ? "," : "") + std::to_string(bytes[i]);
    return out;
}

void finish(const std::string& title) {
    emscripten_set_window_title(title.c_str());
    emscripten_cancel_main_loop();
}

// Scenario: a triangle drawn through the Flecs module is read back
//   Given a device on the WebGL2 context of the page's canvas
//   And a system that draws a triangle over the whole canvas in one colour
//     and asks for the centre pixel
//   When the world progresses until the readback is delivered
//   Then the pixel has that colour and the context reports no GL error
void frame(void* arg) {
    App& app = *static_cast<App*>(arg);

    // When
    app.world.progress();
    ++app.frames;
    const glcb::Readback r = app.dev.readback(0);
    if (r.sequence == 0) {
        if (app.frames == kMaxFrames) finish("FAIL | no readback after " + std::to_string(kMaxFrames) + " frames");
        return;
    }

    // Then
    const std::string pixel = list(r.data, r.size);
    bool same = r.size == sizeof kExpected;
    for (uint32_t i = 0; same && i < r.size; ++i) same = std::abs(int(r.data[i]) - int(kExpected[i])) <= 1;
    const GLenum error = glGetError();
    if (!same) return finish("FAIL | centre pixel is " + pixel + ", expected " + list(kExpected, sizeof kExpected));
    if (error != GL_NO_ERROR) return finish("FAIL | GL error " + std::to_string(error));
    finish("PASS | frame " + std::to_string(app.frames) + ": centre pixel " + pixel + ", 0 GL errors");
}

}  // namespace

int main() {
    // Given
    EmscriptenWebGLContextAttributes attributes;
    emscripten_webgl_init_context_attributes(&attributes);
    attributes.majorVersion = 2;
    attributes.antialias = false;
    const EMSCRIPTEN_WEBGL_CONTEXT_HANDLE context = emscripten_webgl_create_context("#canvas", &attributes);
    if (context <= 0 || emscripten_webgl_make_context_current(context) != EMSCRIPTEN_RESULT_SUCCESS) {
        emscripten_set_window_title("FAIL | no WebGL2 context");
        return 1;
    }

    const float triangle[] = {-1, -1, 3, -1, -1, 3};  // covers the canvas
    GLuint vbo = 0, vao = 0;
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof triangle, triangle, GL_STATIC_DRAW);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    glBindVertexArray(0);

    // Never destroyed: the main loop below does not return to this frame.
    App& app = *new App;

    glcb::ProgramDesc desc;
    desc.vertex =
        "#version 300 es\n"
        "layout(location = 0) in vec2 a_pos;\n"
        "void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }\n";
    desc.fragment =
        "#version 300 es\n"
        "precision highp float;\n"
        "uniform Frame { vec4 color; };\n"
        "out vec4 o;\n"
        "void main() { o = color; }\n";
    desc.blocks = {{"Frame", 0}};
    std::string error;
    glcb::Pipeline fill;
    fill.program = app.dev.program(desc, &error);
    if (!fill.program) {
        emscripten_set_window_title(("FAIL | program: " + error).c_str());
        return 1;
    }
    const glcb::PipelineId pipeline = app.dev.createPipeline(fill);

    app.world.import <glcb::Module>();
    app.world.set<glcb::Gfx>({&app.dev});
    glcb::Pass main;
    main.desc.width = main.desc.height = kCanvas;
    const flecs::entity mainPass = app.world.entity("MainPass").set<glcb::Pass>(main);

    app.world.system("Draw").kind(flecs::OnStore).run([=](flecs::iter& it) {
        glcb::CommandBuffer& cb = glcb::stream(it, mainPass);
        cb.setPipeline(pipeline);
        cb.setUniforms(0, Frame{{1.0f, 0.2f, 0.6f, 1.0f}});
        cb.setVertexArray(vao);
        cb.draw(3);
        cb.readPixels(0, kCanvas / 2, kCanvas / 2, 1, 1);
    });

    emscripten_set_main_loop_arg(frame, &app, 0, true);
}
