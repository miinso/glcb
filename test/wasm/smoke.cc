// Feature: the library built by emcc, running on the WebGL2 context of a page
//
//   tools/wasm/run.sh        builds this and runs smoke.html in headless Chrome
//
// By hand: bazel build --config=wasm //test/wasm:smoke_wasm, then open
// smoke.html. The page title starts with PASS or FAIL, followed by one part
// per scenario.
#include "glcb/glcb_flecs.h"

#include <emscripten/emscripten.h>
#include <emscripten/html5.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

constexpr int kCanvas = 16;      // smoke.html's canvas is 16 x 16
constexpr int kMaxFrames = 120;  // a readback takes one to three submits
constexpr uint32_t kPixelSlot = 0, kFeedbackSlot = 1, kRowSlot = 2, kColumnSlot = 3;

constexpr uint8_t kColour[4] = {255, 51, 153, 255};
constexpr uint8_t kOverlay[4] = {51, 153, 255, 255};
constexpr uint8_t kStripes[4] = {153, 255, 51, 255};
constexpr int kLeft = 2, kRight = 14;  // the pixels of the middle row the two wedges below cover

// Two wedges, one from each side edge of the canvas, neither reaching the
// centre. The index buffer lists the left one first.
const float kWedges[12] = {-1, -3, -1, 3, -0.5f, 0, 1, -3, 1, 3, 0.5f, 0};
const uint16_t kWedgeIndices[6] = {0, 1, 2, 3, 4, 5};

// A wedge from the top edge, a triangle over the centre and a wedge from the
// bottom edge, in that order in the index buffer. The wedges stop short of
// the centre; rows kLow and kHigh of the middle column are inside them.
const float kStack[18] = {-3, 1, 3, 1, 0, 0.5f, -0.3f, -0.3f, 0.3f, -0.3f, 0, 0.4f, -3, -1, 3, -1, 0, -0.5f};
const uint16_t kStackIndices[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
constexpr int kLow = 2, kHigh = 14;
const float kQuad[12] = {-1, -1.25f, 0, 1, -1.25f, 0, 1, 0.75f, 0, -1, 0.75f, 0};
const float kQuadMovedUp[12] = {-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0};  // + 2 x (0, 0.125, 0)

struct Frame {
    float color[4];
};
struct Sim {
    float delta[4];
};

// What a scenario found, once its readback has been delivered.
struct Verdict {
    explicit Verdict(const char* name) : what(name) {}
    const char* what;
    bool known = false, pass = false;
    std::string text;
};

struct App {
    glcb::Device dev;
    flecs::world world;
    int frames = 0;
    Verdict capabilities{"capabilities"}, pixel{"centre pixel"}, indexed{"indexed draw"}, multi{"multi-draw"},
        feedback{"feedback buffer"};
    std::array<Verdict*, 5> verdicts() { return {{&capabilities, &pixel, &indexed, &multi, &feedback}}; }
};

template <class T>
std::string list(const T* values, size_t n) {
    std::string out;
    for (size_t i = 0; i < n; ++i) {
        std::string v = std::to_string(values[i]);
        if (v.find('.') != std::string::npos) {  // 1.250000 -> 1.25, 1.000000 -> 1.0
            v.erase(v.find_last_not_of('0') + 1);
            if (v.back() == '.') v += '0';
        }
        out += (i ? "," : "") + v;
    }
    return out;
}

// Two RGBA8 pixels, equal to within one step per channel.
bool near(const uint8_t* got, const uint8_t* want) {
    for (int i = 0; i < 4; ++i)
        if (std::abs(int(got[i]) - int(want[i])) > 1) return false;
    return true;
}

// Scenario: the device turns on the extensions the browser has
//   Given a WebGL2 context on which nothing has enabled an extension
//   And the extensions that context lists as supported
//   When a device is created
//   Then each optional capability is on exactly when its extension is listed
//   And at least one of the nine is listed, so something was compared
void checkCapabilities(App& app) {
    struct Row {
        const char* name;
        bool glcb::Caps::*capability;
    };
    const Row rows[] = {
        {"WEBGL_multi_draw", &glcb::Caps::multiDraw},
        {"EXT_clip_control", &glcb::Caps::clipControl},
        {"EXT_polygon_offset_clamp", &glcb::Caps::polygonOffsetClamp},
        {"WEBGL_polygon_mode", &glcb::Caps::polygonMode},
        {"EXT_depth_clamp", &glcb::Caps::depthClamp},
        {"EXT_disjoint_timer_query_webgl2", &glcb::Caps::timerQuery},
        {"EXT_color_buffer_float", &glcb::Caps::colorBufferFloat},
        {"EXT_float_blend", &glcb::Caps::floatBlend},
        {"OES_texture_float_linear", &glcb::Caps::textureFloatLinear},
    };

    // Given: the browser's own list, names separated by spaces
    char* list = emscripten_webgl_get_supported_extensions();
    const std::string supported = std::string(" ") + (list ? list : "") + " ";
    std::free(list);

    // Then
    int listed = 0;
    std::string wrong;
    for (const Row& row : rows) {
        const bool has = supported.find(std::string(" ") + row.name + " ") != std::string::npos;
        listed += has;
        if (app.dev.caps().*row.capability == has) continue;
        wrong += std::string(wrong.empty() ? "" : ", ") + row.name +
                 (has ? " is listed but its capability is off" : " is not listed but its capability is on");
    }
    app.capabilities.known = true;
    app.capabilities.pass = wrong.empty() && listed > 0;
    if (!wrong.empty()) app.capabilities.text = wrong;
    else if (listed == 0) app.capabilities.text = "the browser lists none of the 9 optional extensions, nothing compared";
    else app.capabilities.text = std::to_string(listed) + " of 9 optional extensions listed, each capability agrees";
}

// Scenario: a triangle drawn through the Flecs module is read back
//   Given a device on the WebGL2 context of the page's canvas
//   And a system that draws a triangle over the whole canvas in one colour
//     and asks for the centre pixel
//   When the world progresses until the readback is delivered
//   Then the pixel has that colour
void checkPixel(App& app) {
    const glcb::Readback r = app.dev.readback(kPixelSlot);
    if (r.sequence == 0) return;

    // Then
    const bool same = r.size == sizeof kColour && near(r.data, kColour);
    app.pixel.known = true;
    app.pixel.pass = same;
    app.pixel.text = "frame " + std::to_string(app.frames) + ": centre pixel " + list(r.data, r.size) +
                     (same ? "" : ", expected " + list(kColour, sizeof kColour));
}

// Scenario: an indexed draw starts at the index it was given
//   Given a device on the WebGL2 context of the page's canvas
//   And 16-bit indices for two wedges, the left one first
//   And a system that, over the first scenario's fill, draws three indices
//     from index 3 in a second colour and asks for the middle row
//   When the world progresses until the readback is delivered
//   Then the right wedge has the second colour
//   And the left wedge was not drawn: the fill shows there
void checkIndexed(App& app) {
    const glcb::Readback r = app.dev.readback(kRowSlot);
    if (r.sequence == 0) return;

    // Then
    const bool whole = r.size == uint32_t(kCanvas) * 4;
    const bool same = whole && near(r.data + kRight * 4, kOverlay) && near(r.data + kLeft * 4, kColour);
    app.indexed.known = true;
    app.indexed.pass = same;
    app.indexed.text = "frame " + std::to_string(app.frames) + ": indexed draw from index 3 ";
    if (same) app.indexed.text += "coloured the right wedge only";
    else if (!whole) app.indexed.text += "read " + std::to_string(r.size) + " bytes back, expected 64";
    else
        app.indexed.text += "left " + list(r.data + kLeft * 4, 4) + " and right " + list(r.data + kRight * 4, 4) +
                            ", expected left " + list(kColour, 4) + " and right " + list(kOverlay, 4);
}

// Scenario: one multi-draw draws the ranges it was given and nothing between them
//   Given a device on the WebGL2 context of the page's canvas
//   And 16-bit indices for three triangles: a wedge from the top edge, one
//     over the centre, a wedge from the bottom edge
//   And a system that, over the fill, draws the first and the third in a third
//     colour with one multiDrawIndexed and asks for the middle column
//   When the world progresses until the readback is delivered
//   Then the column has the third colour inside both wedges
//   And the centre still shows the fill: the triangle between them was skipped
void checkMulti(App& app) {
    const glcb::Readback r = app.dev.readback(kColumnSlot);
    if (r.sequence == 0) return;

    // Then
    const bool whole = r.size == uint32_t(kCanvas) * 4;
    const uint8_t* low = r.data + kLow * 4;
    const uint8_t* centre = r.data + (kCanvas / 2) * 4;
    const uint8_t* high = r.data + kHigh * 4;
    const bool same = whole && near(low, kStripes) && near(high, kStripes) && near(centre, kColour);
    app.multi.known = true;
    app.multi.pass = same;
    app.multi.text = "frame " + std::to_string(app.frames) + ": multi-draw of ranges 0 and 6 " +
                     (app.dev.caps().multiDraw ? "(WEBGL_multi_draw) " : "(no WEBGL_multi_draw: one draw each) ");
    if (same) app.multi.text += "coloured both wedges and left the centre";
    else if (!whole) app.multi.text += "read " + std::to_string(r.size) + " bytes back, expected 64";
    else
        app.multi.text += "bottom " + list(low, 4) + ", centre " + list(centre, 4) + ", top " + list(high, 4) +
                          ", expected " + list(kStripes, 4) + " at both ends and " + list(kColour, 4) + " between";
}

// Scenario: what a chain captured is read back from the GPU
//   Given a device on the WebGL2 context of the page's canvas
//   And a system that uploads a quad into buffer A, runs a two-stage chain
//     from A into buffer B by transform feedback and asks for B's bytes
//   When the world progresses until the readback is delivered
//   Then B holds the quad moved by twice the chain's delta
void checkFeedback(App& app) {
    const glcb::Readback r = app.dev.readback(kFeedbackSlot);
    if (r.sequence == 0) return;

    // Then
    float got[12] = {};
    bool same = r.size == sizeof got;
    if (same) std::memcpy(got, r.data, sizeof got);
    for (size_t i = 0; same && i < 12; ++i) same = std::fabs(got[i] - kQuadMovedUp[i]) <= 1e-6f;
    app.feedback.known = true;
    app.feedback.pass = same;
    app.feedback.text = "frame " + std::to_string(app.frames) + ": feedback buffer ";
    if (same) app.feedback.text += "holds the quad moved up by 0.25";
    else if (r.size != sizeof got) app.feedback.text += "came back as " + std::to_string(r.size) + " bytes, expected 48";
    else app.feedback.text += "is " + list(got, 12) + ", expected " + list(kQuadMovedUp, 12);
}

void frame(void* arg) {
    App& app = *static_cast<App*>(arg);

    // When
    app.world.progress();
    ++app.frames;
    if (!app.pixel.known) checkPixel(app);
    if (!app.indexed.known) checkIndexed(app);
    if (!app.multi.known) checkMulti(app);
    if (!app.feedback.known) checkFeedback(app);
    bool allKnown = true;
    for (const Verdict* v : app.verdicts()) allKnown = allKnown && v->known;
    if (!allKnown && app.frames < kMaxFrames) return;

    // Then: every scenario passed, and none of it raised a GL error
    const GLenum error = glGetError();
    bool pass = error == GL_NO_ERROR;
    std::string parts;
    for (Verdict* v : app.verdicts()) {
        if (!v->known) v->text = std::string(v->what) + ": no readback after " + std::to_string(kMaxFrames) + " frames";
        pass = pass && v->pass;
        parts += v->text + " | ";
    }
    const std::string title = std::string(pass ? "PASS" : "FAIL") + " | " + parts +
                              (error == GL_NO_ERROR ? "0 GL errors" : "GL error " + std::to_string(error));
    emscripten_set_window_title(title.c_str());
    emscripten_cancel_main_loop();
}

GLuint makeBuffer(const void* data, GLsizeiptr bytes, GLenum usage) {
    GLuint b = 0;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, bytes, data, usage);
    glBindBuffer(GL_ARRAY_BUFFER, 0);  // WebGL: a feedback target may not stay bound anywhere else
    return b;
}

// A vertex array whose attribute 0 reads `components` floats per vertex from `buffer`.
GLuint makeVertexArray(GLuint buffer, GLint components) {
    GLuint vao = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, buffer);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, components, GL_FLOAT, GL_FALSE, 0, nullptr);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);
    return vao;
}

// A vertex array of 2D positions drawn through 16-bit indices. The index
// buffer is one from its first bind on: WebGL does not let a buffer change sides.
GLuint makeIndexedVertexArray(const float* positions, GLsizeiptr positionBytes, const uint16_t* indices,
                              GLsizeiptr indexBytes) {
    const GLuint vao = makeVertexArray(makeBuffer(positions, positionBytes, GL_STATIC_DRAW), 2);
    GLuint ibo = 0;
    glGenBuffers(1, &ibo);
    glBindVertexArray(vao);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indexBytes, indices, GL_STATIC_DRAW);
    glBindVertexArray(0);
    return vao;
}

// The compute program: one snippet run twice, fused into one vertex shader.
glcb::ProgramDesc moveTwice() {
    static const glcb::shader::Snippet move{"move", "s.pos += sim.delta.xyz;"};
    glcb::shader::Chain chain;
    chain.state = {{"vec3", "pos"}};
    chain.stages = {&move, &move};
    chain.uniforms = "uniform Sim { vec4 delta; } sim;";
    glcb::ProgramDesc desc = glcb::feedbackProgram(chain);
    desc.blocks = {{"Sim", 1}};
    return desc;
}

glcb::ProgramDesc flatColour() {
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
    return desc;
}

}  // namespace

int main() {
    // Given: the context
    EmscriptenWebGLContextAttributes attributes;
    emscripten_webgl_init_context_attributes(&attributes);
    attributes.majorVersion = 2;
    attributes.antialias = false;
    attributes.enableExtensionsByDefault = false;  // as on a plain WebGL page: off until asked for
    const EMSCRIPTEN_WEBGL_CONTEXT_HANDLE context = emscripten_webgl_create_context("#canvas", &attributes);
    if (context <= 0 || emscripten_webgl_make_context_current(context) != EMSCRIPTEN_RESULT_SUCCESS) {
        emscripten_set_window_title("FAIL | no WebGL2 context");
        return 1;
    }

    const float triangle[] = {-1, -1, 3, -1, -1, 3};  // covers the canvas
    const GLuint coversCanvas = makeVertexArray(makeBuffer(triangle, sizeof triangle, GL_STATIC_DRAW), 2);
    const GLuint wedges = makeIndexedVertexArray(kWedges, sizeof kWedges, kWedgeIndices, sizeof kWedgeIndices);
    const GLuint stack = makeIndexedVertexArray(kStack, sizeof kStack, kStackIndices, sizeof kStackIndices);
    const GLuint a = makeBuffer(nullptr, sizeof kQuad, GL_DYNAMIC_DRAW);
    const GLuint b = makeBuffer(nullptr, sizeof kQuad, GL_DYNAMIC_COPY);
    const GLuint readsA = makeVertexArray(a, 3);

    // Given: the device and its pipelines. Never destroyed: the main loop
    // below does not return to this frame.
    App& app = *new App;
    std::string error;
    glcb::Pipeline fill;
    fill.program = app.dev.program(flatColour(), &error);
    glcb::Pipeline integrate;
    integrate.program = app.dev.program(moveTwice(), &error);
    integrate.topology = GL_POINTS;
    integrate.depthTest = false;
    if (!fill.program || !integrate.program) {
        emscripten_set_window_title(("FAIL | program: " + error).c_str());
        return 1;
    }
    const glcb::PipelineId pFill = app.dev.createPipeline(fill);
    glcb::Pipeline overlay = fill;
    overlay.depthTest = false;  // drawn over the fill, at the same depth
    const glcb::PipelineId pOverlay = app.dev.createPipeline(overlay);
    const glcb::PipelineId pIntegrate = app.dev.createPipeline(integrate);
    checkCapabilities(app);

    app.world.import <glcb::Module>();
    app.world.set<glcb::Gfx>({&app.dev});
    glcb::Pass sim;
    sim.desc.raster = false;
    sim.order = 0;
    glcb::Pass main;
    main.desc.width = main.desc.height = kCanvas;
    main.order = 1;
    const flecs::entity simPass = app.world.entity("SimPass").set<glcb::Pass>(sim);
    const flecs::entity mainPass = app.world.entity("MainPass").set<glcb::Pass>(main);

    // Given: the system of the pixel scenario
    app.world.system("Draw").kind(flecs::OnStore).run([=](flecs::iter& it) {
        glcb::CommandBuffer& cb = glcb::stream(it, mainPass);
        cb.setPipeline(pFill);
        cb.setUniforms(0, Frame{{1.0f, 0.2f, 0.6f, 1.0f}});
        cb.setVertexArray(coversCanvas);
        cb.draw(3);
        cb.readPixels(kPixelSlot, kCanvas / 2, kCanvas / 2, 1, 1);
    });

    // Given: the system of the indexed scenario, after the fill in the same pass
    app.world.system("DrawIndexed").kind(flecs::OnStore).run([=](flecs::iter& it) {
        glcb::CommandBuffer& cb = glcb::stream(it, mainPass);
        cb.setPipeline(pOverlay);
        cb.setUniforms(0, Frame{{0.2f, 0.6f, 1.0f, 1.0f}});
        cb.setVertexArray(wedges, GL_UNSIGNED_SHORT);
        cb.drawIndexed(3, 3);
        cb.readPixels(kRowSlot, 0, kCanvas / 2, kCanvas, 1);
    });

    // Given: the system of the multi-draw scenario, after the other two draws
    app.world.system("DrawRanges").kind(flecs::OnStore).run([=](flecs::iter& it) {
        glcb::CommandBuffer& cb = glcb::stream(it, mainPass);
        const int32_t counts[] = {3, 3};
        const uint32_t firsts[] = {0, 6};
        cb.setPipeline(pOverlay);
        cb.setUniforms(0, Frame{{0.6f, 1.0f, 0.2f, 1.0f}});
        cb.setVertexArray(stack, GL_UNSIGNED_SHORT);
        cb.multiDrawIndexed(counts, firsts, 2);
        cb.readPixels(kColumnSlot, kCanvas / 2, 0, 1, kCanvas);
    });

    // Given: the system of the feedback scenario
    app.world.system("Integrate").kind(flecs::OnStore).run([=](flecs::iter& it) {
        glcb::CommandBuffer& cb = glcb::stream(it, simPass);
        cb.updateBuffer(a, 0, kQuad, sizeof kQuad);
        const glcb::TfTarget out[] = {{b, 0, 0}};
        cb.beginTransformFeedback(pIntegrate, out, 1);
        cb.setUniforms(1, Sim{{0, 0.125f, 0, 0}});
        cb.setVertexArray(readsA);
        cb.draw(4);
        cb.endTransformFeedback();
        cb.readBuffer(kFeedbackSlot, b, 0, sizeof kQuad);
    });

    emscripten_set_main_loop_arg(frame, &app, 0, true);
}
