// Feature: optional extensions on a real driver. In a WebGL-compatible ANGLE
// context an extension is off until it is requested, as in a browser; the
// device requests what it can use through an injected entry-point table.
#include "test/real_gl/angle_ext.h"
#include "test/real_gl/headless.h"

#include "glcb/glcb.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

namespace {

using ::testing::ElementsAreArray;

struct Frame {
    float offsetScale[4];
    float color[4];
};

glcb::ProgramDesc flatColour() {
    glcb::ProgramDesc desc;
    desc.vertex =
        "#version 300 es\n"
        "layout(location = 0) in vec3 a_pos;\n"
        "uniform Frame { vec4 os; vec4 color; };\n"
        "void main() { gl_Position = vec4(a_pos.xy * os.z + os.xy, a_pos.z, 1.0); }\n";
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
    ASSERT_FALSE(realgl::hasExtension("GL_ANGLE_multi_draw"));

    // When
    glcb::Device dev(realgl::angleApi());

    // Then
    EXPECT_TRUE(realgl::hasExtension("GL_ANGLE_multi_draw"));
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
        row.offered = realgl::offersExtension(row.nativeName);
        if (row.offered) offered += std::string(" ") + row.nativeName;
    }

    // When
    const glcb::Device dev(realgl::angleApi());

    // Then
    for (const Row& row : rows) EXPECT_EQ(dev.caps().*row.capability, row.offered) << row.nativeName;
    EXPECT_FALSE(offered.empty()) << "the driver offers none of them: nothing was compared";
    GTEST_LOG_(INFO) << "offered:" << offered;
}

// Scenario: without the entry points nothing is requested
//   When a device is created the default way
//   Then the context still has multi-draw off and the caps say so
TEST_F(AngleExtensionsTest, DefaultDeviceLeavesExtensionsOff) {
    glcb::Device dev;
    EXPECT_FALSE(realgl::hasExtension("GL_ANGLE_multi_draw"));
    EXPECT_FALSE(dev.caps().multiDraw);
}

// Scenario: one multi-draw call draws every range
//   Given a device with multi-draw and a quad of two triangles
//   When both triangles are drawn as two ranges of one multiDrawIndexed in red
//   Then a pixel in each triangle is red
TEST_F(AngleExtensionsTest, MultiDrawDrawsEveryRange) {
    // Given
    glcb::Device dev(realgl::angleApi());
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
    glcb::Device dev(realgl::angleApi());
    if (!dev.caps().polygonMode) {
        GTEST_SKIP() << "this backend does not offer polygon mode";
    }
    const GLuint vao = quad();
    glcb::Pipeline wire;
    wire.program = dev.program(flatColour());
    wire.wireframe = true;

    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(dev.createPipeline(wire));
    cb.setUniforms(0, Frame{{0, 0, 0.9f, 0}, {1, 1, 1, 1}});
    cb.setVertexArray(vao);
    cb.drawIndexed(6);
    dev.submit(bluePass(), cb);

    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    EXPECT_THAT(pixel(48, 20), ElementsAreArray({0, 0, 255, 255}));
}

// Scenario: zero-to-one clip depth is accepted by the driver
//   Given a device whose backend offers clip control
//   When zero-to-one depth is switched on and off again
//   Then both calls succeed without a GL error
TEST_F(AngleExtensionsTest, ClipControlIsAccepted) {
    glcb::Device dev(realgl::angleApi());
    if (!dev.caps().clipControl) {
        GTEST_SKIP() << "this backend does not offer clip control";
    }
    EXPECT_TRUE(dev.setDepthZeroToOne(true));
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    EXPECT_TRUE(dev.setDepthZeroToOne(false));
}

// Scenario: a clamped depth bias and depth clamp are accepted by the driver
//   Given a device whose backend offers both
//   When the quad is drawn with a pipeline that uses them
//   Then the draw succeeds and the pixel is drawn
TEST_F(AngleExtensionsTest, DepthBiasClampAndDepthClampAreAccepted) {
    glcb::Device dev(realgl::angleApi());
    if (!dev.caps().polygonOffsetClamp || !dev.caps().depthClamp) {
        GTEST_SKIP() << "this backend does not offer both";
    }
    const GLuint vao = quad();
    glcb::Pipeline p;
    p.program = dev.program(flatColour());
    p.depthClamp = true;
    p.depthBias = {{-1.0f, -1.0f, -0.01f}};

    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(dev.createPipeline(p));
    cb.setUniforms(0, Frame{{0, 0, 1, 0}, {0, 1, 0, 1}});
    cb.setVertexArray(vao);
    cb.drawIndexed(6);
    dev.submit(bluePass(), cb);

    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    EXPECT_THAT(pixel(32, 32), ElementsAreArray({0, 255, 0, 255}));
}

}  // namespace
