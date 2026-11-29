// Feature: optional extensions on a real driver. In a WebGL-compatible ANGLE
// context an extension is off until it is requested, as in a browser; the
// device requests what it can use through an injected entry-point table.
#include "test/real_gl/headless.h"

#include "glcb/angle.h"
#include "glcb/glcb.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

namespace {

using ::testing::ElementsAreArray;

struct Frame {
    float place[4];  // offset x, offset y, scale, clip-space z
    float color[4];
};

glcb::ProgramDesc flatColour() {
    glcb::ProgramDesc desc;
    desc.vertex =
        "#version 300 es\n"
        "layout(location = 0) in vec3 a_pos;\n"
        "uniform Frame { vec4 os; vec4 color; };\n"
        "void main() { gl_Position = vec4(a_pos.xy * os.z + os.xy, os.w, 1.0); }\n";
    desc.fragment =
        "#version 300 es\n"
        "precision highp float;\n"
        "uniform Frame { vec4 os; vec4 color; };\n"
        "out vec4 o;\n"
        "void main() { o = color; }\n";
    desc.blocks = {{"Frame", 0}};
    return desc;
}

std::vector<int> pixel(int x, int y) {
    unsigned char rgba[4] = {0, 0, 0, 0};
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    return {rgba[0], rgba[1], rgba[2], rgba[3]};
}

// A fresh context per test: once requested, an extension stays on.
class AngleExtensionsTest : public ::testing::Test {
protected:
    void SetUp() override {
        context = std::make_unique<realgl::Headless>(/*webglCompatible=*/true, 64, 64);
        ASSERT_TRUE(context->ok()) << context->error();
    }
    void TearDown() override {
        if (context->ok()) {
            EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR)) << "a GL error was left behind";
        }
    }

    // A full-screen quad: vertex array with positions and two triangles of indices.
    GLuint quad() {
        const float positions[12] = {-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0};
        const uint32_t indices[6] = {0, 1, 2, 0, 2, 3};
        GLuint vao = 0, vbo = 0, ibo = 0;
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glGenBuffers(1, &vbo);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof positions, positions, GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
        glGenBuffers(1, &ibo);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof indices, indices, GL_STATIC_DRAW);
        glBindVertexArray(0);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        return vao;
    }
    glcb::PassDesc bluePass() {
        glcb::PassDesc d;
        d.width = d.height = 64;
        d.color[2] = 1;
        return d;
    }

    std::unique_ptr<realgl::Headless> context;
};

// Scenario: extensions start off and the device turns on what it can use
//   Given a fresh WebGL-compatible context, where multi-draw is not enabled
//   When a device is created with ANGLE's entry points
//   Then multi-draw is enabled in the context and reported in the caps
TEST_F(AngleExtensionsTest, DeviceRequestsMultiDraw) {
    // Given
    ASSERT_FALSE(glcb::angle::has("GL_ANGLE_multi_draw"));

    // When
    glcb::Device dev(glcb::angle::api(eglGetProcAddress));

    // Then
    EXPECT_TRUE(glcb::angle::has("GL_ANGLE_multi_draw"));
    EXPECT_TRUE(dev.caps().multiDraw);
}

// Scenario: each capability is on exactly when the driver offers its extension
//   Given a fresh WebGL-compatible context, and which of the nine optional
//       extensions it has on or offers on request
//   When a device is created with ANGLE's entry points
//   Then each capability is on if its extension was offered and off if not
//   And at least one was offered, so something was compared
TEST_F(AngleExtensionsTest, CapabilitiesMatchWhatTheDriverOffers) {
    struct Row {
        const char* nativeName;
        bool glcb::Caps::*capability;
        bool offered;
    };
    Row rows[] = {
        {"GL_ANGLE_multi_draw", &glcb::Caps::multiDraw, false},
        {"GL_EXT_clip_control", &glcb::Caps::clipControl, false},
        {"GL_EXT_polygon_offset_clamp", &glcb::Caps::polygonOffsetClamp, false},
        {"GL_ANGLE_polygon_mode", &glcb::Caps::polygonMode, false},
        {"GL_EXT_depth_clamp", &glcb::Caps::depthClamp, false},
        {"GL_EXT_disjoint_timer_query", &glcb::Caps::timerQuery, false},
        {"GL_EXT_color_buffer_float", &glcb::Caps::colorBufferFloat, false},
        {"GL_EXT_float_blend", &glcb::Caps::floatBlend, false},
        {"GL_OES_texture_float_linear", &glcb::Caps::textureFloatLinear, false},
    };

    // Given
    std::string offered;
    for (Row& row : rows) {
        row.offered = glcb::angle::offers(row.nativeName);
        if (row.offered) offered += std::string(" ") + row.nativeName;
    }

    // When
    const glcb::Device dev(glcb::angle::api(eglGetProcAddress));

    // Then
    for (const Row& row : rows) EXPECT_EQ(dev.caps().*row.capability, row.offered) << row.nativeName;
    EXPECT_FALSE(offered.empty()) << "the driver offers none of them: nothing was compared";
    GTEST_LOG_(INFO) << "offered:" << offered;
}

// Scenario: the limits the device reports are the driver's
//   Given a device on ANGLE
//   When each limit it reports is compared with what the driver answers
//   Then they are the same numbers, and none is below the minimum of GLES 3.0
//   And its profile carries them, with captures and draw buffers held to what a bind group writes
//     and texture units to those the device tracks
TEST_F(AngleExtensionsTest, LimitsAreTheDrivers) {
    // Given
    const glcb::Device dev;
    GLint tfSeparate = 0, vertexAttribs = 0, uniformBlockSize = 0, vertexUnits = 0;

    // When
    glGetIntegerv(GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS, &tfSeparate);
    glGetIntegerv(GL_MAX_VERTEX_ATTRIBS, &vertexAttribs);
    glGetIntegerv(GL_MAX_UNIFORM_BLOCK_SIZE, &uniformBlockSize);
    glGetIntegerv(GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS, &vertexUnits);

    // Then
    EXPECT_EQ(dev.caps().tfSeparate, uint32_t(tfSeparate));
    EXPECT_EQ(dev.caps().vertexAttribs, uint32_t(vertexAttribs));
    EXPECT_EQ(dev.caps().uniformBlockSize, uint32_t(uniformBlockSize));
    EXPECT_GE(tfSeparate, 4);
    EXPECT_GE(vertexAttribs, 16);
    EXPECT_GE(uniformBlockSize, 16384);
    EXPECT_EQ(dev.caps().vertexTextureUnits, uint32_t(vertexUnits));
    EXPECT_GE(vertexUnits, 16);
    EXPECT_EQ(dev.profile().vertexUnits, 16u);
    EXPECT_EQ(dev.profile().captures, 4u);
    EXPECT_EQ(dev.profile().attributes, uint32_t(vertexAttribs));
    EXPECT_EQ(dev.profile().blockBytes, uint32_t(uniformBlockSize));
    GLint drawBuffers = 0, attachments = 0, textureUnits = 0;
    glGetIntegerv(GL_MAX_DRAW_BUFFERS, &drawBuffers);
    glGetIntegerv(GL_MAX_COLOR_ATTACHMENTS, &attachments);
    glGetIntegerv(GL_MAX_TEXTURE_IMAGE_UNITS, &textureUnits);
    EXPECT_EQ(dev.caps().drawBuffers, uint32_t(std::min(drawBuffers, attachments)));
    EXPECT_EQ(dev.caps().textureUnits, uint32_t(textureUnits));
    EXPECT_GE(std::min(drawBuffers, attachments), 4);
    EXPECT_GE(textureUnits, 16);
    EXPECT_EQ(dev.profile().drawBuffers, 4u);
    EXPECT_EQ(dev.profile().fragmentUnits, 16u);
    EXPECT_EQ(dev.profile().floatTargets, dev.caps().colorBufferFloat);
    GTEST_LOG_(INFO) << "captures " << tfSeparate << ", attributes " << vertexAttribs << ", block bytes " << uniformBlockSize;
}

// Scenario: without the entry points nothing is requested
//   Given a fresh WebGL-compatible context
//   When a device is created the default way
//   Then the context still has multi-draw off and the caps say so
TEST_F(AngleExtensionsTest, DefaultDeviceLeavesExtensionsOff) {
    // Given / When
    glcb::Device dev;

    // Then
    EXPECT_FALSE(glcb::angle::has("GL_ANGLE_multi_draw"));
    EXPECT_FALSE(dev.caps().multiDraw);
}

// Scenario: one multi-draw call draws every range
//   Given a device with multi-draw and a quad of two triangles
//   When both triangles are drawn as two ranges of one multiDrawIndexed in red
//   Then a pixel in each triangle is red
TEST_F(AngleExtensionsTest, MultiDrawDrawsEveryRange) {
    // Given
    glcb::Device dev(glcb::angle::api(eglGetProcAddress));
    ASSERT_TRUE(dev.caps().multiDraw);
    const GLuint vao = quad();
    glcb::Pipeline fill;
    fill.program = dev.program(flatColour());
    ASSERT_NE(fill.program, 0u);

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const int32_t counts[] = {3, 3};
    const uint32_t firsts[] = {0, 3};
    cb.setPipeline(dev.createPipeline(fill));
    cb.setUniforms(0, Frame{{0, 0, 1, 0}, {1, 0, 0, 1}});
    cb.setVertexArray(vao);
    cb.multiDrawIndexed(counts, firsts, 2);
    dev.submit(bluePass(), cb);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    EXPECT_THAT(pixel(48, 16), ElementsAreArray({255, 0, 0, 255}));  // lower-right triangle (0,1,2)
    EXPECT_THAT(pixel(16, 48), ElementsAreArray({255, 0, 0, 255}));  // upper-left triangle (0,2,3)
}

// Scenario: a wireframe pipeline only draws edges
//   Given a device whose backend offers polygon mode
//   When the quad is drawn with a wireframe pipeline in white
//   Then a pixel inside a triangle keeps the clear colour
TEST_F(AngleExtensionsTest, WireframeLeavesInteriorsEmpty) {
    // Given
    glcb::Device dev(glcb::angle::api(eglGetProcAddress));
    if (!dev.caps().polygonMode) {
        GTEST_SKIP() << "this backend does not offer polygon mode";
    }
    const GLuint vao = quad();
    glcb::Pipeline wire;
    wire.program = dev.program(flatColour());
    wire.wireframe = true;

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(dev.createPipeline(wire));
    cb.setUniforms(0, Frame{{0, 0, 0.9f, 0}, {1, 1, 1, 1}});
    cb.setVertexArray(vao);
    cb.drawIndexed(6);
    dev.submit(bluePass(), cb);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    EXPECT_THAT(pixel(48, 20), ElementsAreArray({0, 0, 255, 255}));
}

// Scenario: zero-to-one depth moves the near plane to z = 0
//   Given a device whose backend offers clip control
//   When a quad at z = -0.5 is drawn in red with the default depth
//   And again in a new frame after zero-to-one depth is switched on
//   Then the first frame shows the quad
//   And the second shows the clear colour: the quad lies in front of the near plane
TEST_F(AngleExtensionsTest, ZeroToOneDepthClipsWhatLiesBelowZero) {
    // Given
    glcb::Device dev(glcb::angle::api(eglGetProcAddress));
    if (!dev.caps().clipControl) {
        GTEST_SKIP() << "this backend does not offer clip control";
    }
    const GLuint vao = quad();
    glcb::Pipeline fill;
    fill.program = dev.program(flatColour());
    const glcb::PipelineId pipeline = dev.createPipeline(fill);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(pipeline);
    cb.setUniforms(0, Frame{{0, 0, 1, -0.5f}, {1, 0, 0, 1}});
    cb.setVertexArray(vao);
    cb.drawIndexed(6);

    // When
    dev.submit(bluePass(), cb);
    const std::vector<int> minusOneToOne = pixel(32, 32);
    EXPECT_TRUE(dev.setDepthZeroToOne(true));
    dev.submit(bluePass(), cb);
    const std::vector<int> zeroToOne = pixel(32, 32);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    EXPECT_THAT(minusOneToOne, ElementsAreArray({255, 0, 0, 255}));
    EXPECT_THAT(zeroToOne, ElementsAreArray({0, 0, 255, 255}));
}

// Scenario: depth clamp draws what lies beyond the far plane
//   Given a device whose backend offers depth clamp
//   When a quad at z = 2 is drawn on the left half without depth clamp
//   And on the right half with it
//   Then the left half shows the clear colour and the right half the quad
TEST_F(AngleExtensionsTest, DepthClampDrawsWhatLiesBeyondTheFarPlane) {
    // Given
    glcb::Device dev(glcb::angle::api(eglGetProcAddress));
    if (!dev.caps().depthClamp) {
        GTEST_SKIP() << "this backend does not offer depth clamp";
    }
    const GLuint vao = quad();
    glcb::Pipeline clipped;
    clipped.program = dev.program(flatColour());
    clipped.depthTest = false;  // a clamped fragment sits on the far plane, where the clear value is
    glcb::Pipeline clamped = clipped;
    clamped.depthClamp = true;

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setVertexArray(vao);
    cb.setPipeline(dev.createPipeline(clipped));
    cb.setUniforms(0, Frame{{-0.5f, 0, 0.5f, 2}, {1, 0, 0, 1}});
    cb.drawIndexed(6);
    cb.setPipeline(dev.createPipeline(clamped));
    cb.setUniforms(0, Frame{{0.5f, 0, 0.5f, 2}, {0, 1, 0, 1}});
    cb.drawIndexed(6);
    dev.submit(bluePass(), cb);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    EXPECT_THAT(pixel(16, 32), ElementsAreArray({0, 0, 255, 255}));
    EXPECT_THAT(pixel(48, 32), ElementsAreArray({0, 255, 0, 255}));
}

// Scenario: a depth bias stops at its clamp
//   Given a device whose backend offers the clamped depth bias
//   And a red quad at z = 0.5 in the depth buffer, across the whole target
//   When a green quad at z = 0.3 that passes only where it is farther is drawn
//       on the left half with a huge bias away from the viewer clamped to 0.05
//   And on the right half with the same bias and no clamp
//   Then the left half stays red: the clamped bias does not carry it past the red quad
//   And the right half is green
TEST_F(AngleExtensionsTest, DepthBiasStopsAtItsClamp) {
    // Given
    glcb::Device dev(glcb::angle::api(eglGetProcAddress));
    if (!dev.caps().polygonOffsetClamp) {
        GTEST_SKIP() << "this backend does not offer the clamped depth bias";
    }
    const GLuint vao = quad();
    glcb::Pipeline behind;
    behind.program = dev.program(flatColour());
    behind.depthFunc = GL_ALWAYS;
    glcb::Pipeline pushed = behind;
    pushed.depthFunc = GL_GREATER;
    pushed.depthBias = {{0.0f, 1e8f, 0.05f}};
    glcb::Pipeline pushedFreely = pushed;
    pushedFreely.depthBias[2] = 0.0f;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setVertexArray(vao);
    cb.setPipeline(dev.createPipeline(behind));
    cb.setUniforms(0, Frame{{0, 0, 1, 0.5f}, {1, 0, 0, 1}});
    cb.drawIndexed(6);

    // When
    cb.setPipeline(dev.createPipeline(pushed));
    cb.setUniforms(0, Frame{{-0.5f, 0, 0.5f, 0.3f}, {0, 1, 0, 1}});
    cb.drawIndexed(6);
    cb.setPipeline(dev.createPipeline(pushedFreely));
    cb.setUniforms(0, Frame{{0.5f, 0, 0.5f, 0.3f}, {0, 1, 0, 1}});
    cb.drawIndexed(6);
    dev.submit(bluePass(), cb);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    EXPECT_THAT(pixel(16, 32), ElementsAreArray({255, 0, 0, 255}));
    EXPECT_THAT(pixel(48, 32), ElementsAreArray({0, 255, 0, 255}));
}

// Scenario: a timed pass reports how long the GPU took
//   Given a device whose backend offers timer queries
//   And a pass on timer slot 0 that draws a quad over the target 2000 times
//   And a pass on timer slot 1 that draws nothing
//   When both are submitted, frame after frame, until the first has a result
//       and for four frames more
//   Then the pass that draws took at least ten times as long as the quickest empty pass
//   And no more than has passed on the clock since the first frame
//   And a slot no pass used still reports zero
TEST_F(AngleExtensionsTest, TimedPassReportsItsGpuTime) {
    // Given
    glcb::Device dev(glcb::angle::api(eglGetProcAddress));
    if (!dev.caps().timerQuery) {
        GTEST_SKIP() << "this backend does not offer timer queries";
    }
    const GLuint vao = quad();
    glcb::Pipeline fill;
    fill.program = dev.program(flatColour());
    fill.depthTest = false;
    glcb::CommandBuffer heavy(dev.caps().uboAlign);
    heavy.setPipeline(dev.createPipeline(fill));
    heavy.setUniforms(0, Frame{{0, 0, 1, 0}, {1, 0, 0, 1}});
    heavy.setVertexArray(vao);
    heavy.drawIndexed(6, 0, 2000);
    const glcb::CommandBuffer nothing(dev.caps().uboAlign);
    glcb::PassDesc drawing = bluePass();
    drawing.timer = 0;
    glcb::PassDesc empty = bluePass();
    empty.timer = 1;

    // When
    const auto start = std::chrono::steady_clock::now();
    int frames = 0;
    double quickestEmptyMs = 0.0;  // one slow sample of an empty pass says little
    const auto frame = [&] {
        dev.submit(drawing, heavy);
        dev.submit(empty, nothing);
        const double ms = dev.gpuMs(1);
        if (ms > 0.0 && (quickestEmptyMs == 0.0 || ms < quickestEmptyMs)) quickestEmptyMs = ms;
        glFinish();  // the queries of this frame have their results when the next one asks
        ++frames;
    };
    while (dev.gpuMs(0) == 0.0 && frames < 500) frame();
    for (int i = 0; i < 4; ++i) frame();  // the empty pass's results from those frames arrive too
    const double passedMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    EXPECT_GT(dev.gpuMs(0), 0.0) << "no result after " << frames << " frames";
    EXPECT_GT(dev.gpuMs(0), 10 * quickestEmptyMs);
    EXPECT_LE(dev.gpuMs(0), passedMs);
    EXPECT_EQ(dev.gpuMs(2), 0.0);
    GTEST_LOG_(INFO) << "after " << frames << " frames: drawing " << dev.gpuMs(0) << " ms, empty " << quickestEmptyMs
                     << " ms";
}

}  // namespace
