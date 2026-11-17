// Feature: the extension table for a context made by ANGLE, the desktop
// target. ANGLE keeps an extension off until it is requested, as a browser
// does, and hands out its entry points through the loader the application
// already has (eglGetProcAddress, glfwGetProcAddress).
#include "glcb/angle.h"

#include "test/gl_test.h"

#include <algorithm>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

// What the fake ANGLE was asked to do through its entry points.
struct Asked {
    std::set<std::string> missing;  // entry points the loader does not have
    bool requestWorks = true;       // whether a request turns the extension on
    std::vector<std::string> requested;
    std::vector<int32_t> counts;
    std::vector<uintptr_t> offsets;
    std::vector<GLenum> clipControl, polygonMode;
    std::vector<float> polygonOffsetClamp;
};
Asked g_asked;

void requestExtension(const GLchar* name) {
    g_asked.requested.emplace_back(name);
    if (!g_asked.requestWorks) return;
    auto& offered = g_gl.requestable;
    offered.erase(std::remove(offered.begin(), offered.end(), name), offered.end());
    g_gl.extensions.emplace_back(name);
}
void multiDrawElements(GLenum, const GLsizei* counts, GLenum, const void* const* offsets, GLsizei n) {
    for (GLsizei i = 0; i < n; ++i) {
        g_asked.counts.push_back(counts[i]);
        g_asked.offsets.push_back(reinterpret_cast<uintptr_t>(offsets[i]));
    }
}
void clipControl(GLenum origin, GLenum depth) { g_asked.clipControl.insert(g_asked.clipControl.end(), {origin, depth}); }
void polygonOffsetClamp(GLfloat factor, GLfloat units, GLfloat clamp) {
    g_asked.polygonOffsetClamp.insert(g_asked.polygonOffsetClamp.end(), {factor, units, clamp});
}
void polygonMode(GLenum face, GLenum mode) { g_asked.polygonMode.insert(g_asked.polygonMode.end(), {face, mode}); }

// The application's loader, as eglGetProcAddress is.
glcb::angle::Proc load(const char* name) {
    const std::string n = name;
    if (g_asked.missing.count(n)) return nullptr;
    if (n == "glRequestExtensionANGLE") return reinterpret_cast<glcb::angle::Proc>(requestExtension);
    if (n == "glMultiDrawElementsANGLE") return reinterpret_cast<glcb::angle::Proc>(multiDrawElements);
    if (n == "glClipControlEXT") return reinterpret_cast<glcb::angle::Proc>(clipControl);
    if (n == "glPolygonOffsetClampEXT") return reinterpret_cast<glcb::angle::Proc>(polygonOffsetClamp);
    if (n == "glPolygonModeANGLE") return reinterpret_cast<glcb::angle::Proc>(polygonMode);
    return nullptr;
}

class AngleTest : public gltest::GlTest {
protected:
    AngleTest() { g_asked = Asked{}; }
    glcb::PassDesc pass() {
        glcb::PassDesc d;
        d.width = d.height = 8;
        return d;
    }
};

// Scenario: an extension the context offers is requested
//   Given a context that lists depth clamp as requestable
//   When a device is created with ANGLE's table
//   Then ANGLE is asked for it by its native name and the capability is on
TEST_F(AngleTest, RequestsWhatTheContextOffers) {
    // Given
    g_gl.requestable = {"GL_EXT_depth_clamp"};

    // When
    const glcb::Device dev(glcb::angle::api(load));

    // Then
    EXPECT_THAT(g_asked.requested, ElementsAre("GL_EXT_depth_clamp"));
    EXPECT_TRUE(dev.caps().depthClamp);
}

// Scenario: an extension that is already on is not requested again
//   Given a context with depth clamp on
//   When a device is created with ANGLE's table
//   Then the capability is on and nothing was requested
TEST_F(AngleTest, LeavesAloneWhatIsAlreadyOn) {
    // Given
    g_gl.extensions = {"GL_EXT_depth_clamp"};

    // When
    const glcb::Device dev(glcb::angle::api(load));

    // Then
    EXPECT_TRUE(dev.caps().depthClamp);
    EXPECT_THAT(g_asked.requested, IsEmpty());
}

// Scenario: an extension the context does not have stays off
//   Given a context that neither has nor offers any extension
//   When a device is created with ANGLE's table
//   Then nothing is requested and no optional capability is on
TEST_F(AngleTest, WhatTheContextDoesNotHaveStaysOff) {
    // Given / When
    const glcb::Device dev(glcb::angle::api(load));

    // Then
    const glcb::Caps& caps = dev.caps();
    EXPECT_THAT(g_asked.requested, IsEmpty());
    EXPECT_FALSE(caps.multiDraw || caps.clipControl || caps.depthClamp || caps.polygonOffsetClamp ||
                 caps.polygonMode || caps.timerQuery || caps.colorBufferFloat || caps.floatBlend ||
                 caps.textureFloatLinear);
}

// Scenario: a request that does not take effect leaves the capability off
//   Given a context that lists depth clamp as requestable but does not turn it on when asked
//   When a device is created with ANGLE's table
//   Then it was asked for, and the capability is off
TEST_F(AngleTest, ARequestThatDoesNotTakeLeavesTheCapabilityOff) {
    // Given
    g_gl.requestable = {"GL_EXT_depth_clamp"};
    g_asked.requestWorks = false;

    // When
    const glcb::Device dev(glcb::angle::api(load));

    // Then
    EXPECT_THAT(g_asked.requested, ElementsAre("GL_EXT_depth_clamp"));
    EXPECT_FALSE(dev.caps().depthClamp);
}

// Scenario: a loader without the request entry point
//   Given a context that lists depth clamp as requestable
//   And a loader that does not know glRequestExtensionANGLE
//   When a device is created with ANGLE's table
//   Then the capability is off
//   But an extension that is already on still counts
TEST_F(AngleTest, WithoutTheRequestEntryPointOnlyWhatIsOnCounts) {
    // Given
    g_gl.requestable = {"GL_EXT_depth_clamp"};
    g_gl.extensions = {"GL_EXT_float_blend"};
    g_asked.missing = {"glRequestExtensionANGLE"};

    // When
    const glcb::Device dev(glcb::angle::api(load));

    // Then
    EXPECT_FALSE(dev.caps().depthClamp);
    EXPECT_TRUE(dev.caps().floatBlend);
}

// Scenario: the device's calls reach ANGLE's entry points
//   Given a context that offers multi-draw, clip control, the clamped depth bias and polygon mode
//   When a device with ANGLE's table multi-draws two index ranges with a
//       wireframe pipeline biased by (1, 2, clamp 0.5), then one with a plain
//       pipeline, and switches zero-to-one depth on and off
//   Then the ranges went to glMultiDrawElementsANGLE as counts and byte offsets
//   And the bias went to glPolygonOffsetClampEXT
//   And the polygon mode was set to lines, then back to fill, for both faces
//   And clip control was set to zero-to-one, then to minus-one-to-one, lower-left both times
TEST_F(AngleTest, CallsReachTheEntryPoints) {
    // Given
    g_gl.requestable = {"GL_ANGLE_multi_draw", "GL_EXT_clip_control", "GL_EXT_polygon_offset_clamp",
                        "GL_ANGLE_polygon_mode"};
    glcb::Device dev(glcb::angle::api(load));
    ASSERT_TRUE(dev.caps().multiDraw && dev.caps().clipControl && dev.caps().polygonOffsetClamp &&
                dev.caps().polygonMode);
    glcb::Pipeline wire;
    wire.wireframe = true;
    wire.depthBias = {{1.0f, 2.0f, 0.5f}};

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const int32_t counts[] = {3, 6};
    const uint32_t firsts[] = {0, 3};
    cb.setPipeline(dev.createPipeline(wire));
    cb.setVertexArray(2);
    cb.multiDrawIndexed(counts, firsts, 2);
    cb.setPipeline(dev.createPipeline(glcb::Pipeline{}));
    cb.draw(3);
    dev.submit(pass(), cb);
    EXPECT_TRUE(dev.setDepthZeroToOne(true));
    EXPECT_TRUE(dev.setDepthZeroToOne(false));

    // Then
    EXPECT_THAT(g_asked.counts, ElementsAre(3, 6));
    EXPECT_THAT(g_asked.offsets, ElementsAre(0u, 12u));
    EXPECT_THAT(g_asked.polygonOffsetClamp, ElementsAre(1.0f, 2.0f, 0.5f));
    EXPECT_THAT(g_asked.polygonMode, ElementsAre(GL_FRONT_AND_BACK, 0x1B01u /* GL_LINE_ANGLE */, GL_FRONT_AND_BACK,
                                                 0x1B02u /* GL_FILL_ANGLE */));
    EXPECT_THAT(g_asked.clipControl,
                ElementsAre(0x8CA1u /* GL_LOWER_LEFT_EXT */, 0x935Fu /* GL_ZERO_TO_ONE_EXT */, 0x8CA1u,
                            0x935Eu /* GL_NEGATIVE_ONE_TO_ONE_EXT */));
}

// Scenario: an extension without its entry point stays off
//   Given a context that offers multi-draw, clip control, the clamped depth bias and polygon mode
//   And a loader that knows how to request extensions and nothing else
//   When a device is created with ANGLE's table
//   Then none of the four capabilities is on, so the device never calls through a null pointer
TEST_F(AngleTest, AnExtensionWithoutItsEntryPointStaysOff) {
    // Given
    g_gl.requestable = {"GL_ANGLE_multi_draw", "GL_EXT_clip_control", "GL_EXT_polygon_offset_clamp",
                        "GL_ANGLE_polygon_mode"};
    g_asked.missing = {"glMultiDrawElementsANGLE", "glClipControlEXT", "glPolygonOffsetClampEXT",
                       "glPolygonModeANGLE"};

    // When
    const glcb::Device dev(glcb::angle::api(load));

    // Then
    const glcb::Caps& caps = dev.caps();
    EXPECT_FALSE(caps.multiDraw || caps.clipControl || caps.polygonOffsetClamp || caps.polygonMode);
}

// Scenario: what a context has and what it offers can be asked directly
//   Given a context with float blend on and depth clamp requestable
//   When it is asked what it has and what it offers
//   Then it has float blend and not depth clamp
//   And it offers both, and not polygon mode
TEST_F(AngleTest, HasWhatIsOnAndOffersWhatCanBeRequested) {
    // Given
    g_gl.extensions = {"GL_EXT_float_blend"};
    g_gl.requestable = {"GL_EXT_depth_clamp"};

    // When / Then
    EXPECT_TRUE(glcb::angle::has("GL_EXT_float_blend"));
    EXPECT_FALSE(glcb::angle::has("GL_EXT_depth_clamp"));
    EXPECT_TRUE(glcb::angle::offers("GL_EXT_float_blend"));
    EXPECT_TRUE(glcb::angle::offers("GL_EXT_depth_clamp"));
    EXPECT_FALSE(glcb::angle::offers("GL_ANGLE_polygon_mode"));
}

// Scenario: the table cannot be built without a loader
//   Given an application that has no loader to hand over
//   When ANGLE's table is asked for with no loader
//   Then that is a contract violation
TEST_F(AngleTest, NeedsALoader) {
#ifndef NDEBUG
    // Given / When / Then
    EXPECT_DEATH(glcb::angle::api(nullptr), "load");
#endif
}

}  // namespace
