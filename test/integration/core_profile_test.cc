// Feature: the library built without the WebGL extension layer
// (GLCB_WEBGL_EXT = 0), as on native GLES 3.0. Every optional feature has to
// report itself absent and take its core fallback.
#include "glcb/glcb.h"

#include "test/gl_test.h"

#include <cstdint>
#include <string>
#include <vector>

#if GLCB_WEBGL_EXT
#error "this suite must build with GLCB_WEBGL_EXT = 0"
#endif

namespace {

using gltest::calls;
using gltest::inOrder;
using gltest::js;
using gltest::trace;

class CoreProfileTest : public gltest::GlTest {
protected:
    glcb::PassDesc pass() {
        glcb::PassDesc d;
        d.width = d.height = 8;
        return d;
    }
};

// Scenario: no extension is reported
//   Given a device on a context without the extension layer
//   When its capabilities are read and zero-to-one depth is asked for
//   Then every optional capability is off and zero-to-one depth is refused
TEST_F(CoreProfileTest, AllOptionalCapabilitiesAreOff) {
    // Given
    glcb::Device dev;

    // When
    const glcb::Caps& caps = dev.caps();
    const bool zeroToOne = dev.setDepthZeroToOne(true);

    // Then
    EXPECT_FALSE(caps.multiDraw || caps.clipControl || caps.depthClamp || caps.polygonOffsetClamp ||
                 caps.polygonMode || caps.timerQuery || caps.colorBufferFloat || caps.floatBlend ||
                 caps.textureFloatLinear);
    EXPECT_FALSE(zeroToOne);
    EXPECT_THAT(g_log, ::testing::ElementsAre("B[99]=gl.createBuffer();")) << trace();  // its frame UBO, nothing else
}

// Scenario: the device reports the limits compute is planned against
//   Given a context whose captures hold 6 arrays, with 24 vertex attributes and 65536-byte uniform blocks
//   When a device is created
//   Then its capabilities carry those three numbers
//   And its profile hands them to the planner, with captures held to the 4 targets a capture command carries
TEST_F(CoreProfileTest, ReportsTheLimitsComputeIsPlannedAgainst) {
    // Given
    g_gl.maxTfSeparate = 6;
    g_gl.maxVertexAttribs = 24;
    g_gl.maxUniformBlockSize = 65536;

    // When
    const glcb::Device dev;

    // Then
    EXPECT_EQ(dev.caps().tfSeparate, 6u);
    EXPECT_EQ(dev.caps().vertexAttribs, 24u);
    EXPECT_EQ(dev.caps().uniformBlockSize, 65536u);
    const glcb::kernel::Profile profile = dev.profile();
    EXPECT_EQ(profile.captures, 4u);
    EXPECT_EQ(profile.attributes, 24u);
    EXPECT_EQ(profile.blockBytes, 65536u);
}

// Scenario: a context that captures fewer arrays than a capture command carries
//   Given a context whose captures hold 3 arrays
//   When a device is created
//   Then its profile says 3
TEST_F(CoreProfileTest, AProfileNeverPromisesMoreCapturesThanTheContextHas) {
    // Given
    g_gl.maxTfSeparate = 3;

    // When
    const glcb::Device dev;

    // Then
    EXPECT_EQ(dev.profile().captures, 3u);
}

// Scenario: the device asks its extension table by WebGL name
//   Given a table whose enable() notes what it is asked for and grants nothing
//   When a device is created
//   Then it was asked for each of the nine optional extensions once, by the
//       name the WebGL registry gives it
TEST_F(CoreProfileTest, AsksForEachExtensionByItsWebGlName) {
    // Given
    static std::vector<std::string> asked;
    asked.clear();
    glcb::ext::Api api;
    api.enable = [](const char* webglName) {
        asked.emplace_back(webglName);
        return false;
    };

    // When
    const glcb::Device dev(api);

    // Then
    EXPECT_THAT(asked, ::testing::UnorderedElementsAre(
                           "WEBGL_multi_draw", "EXT_clip_control", "EXT_polygon_offset_clamp", "WEBGL_polygon_mode",
                           "EXT_depth_clamp", "EXT_disjoint_timer_query_webgl2", "EXT_color_buffer_float",
                           "EXT_float_blend", "OES_texture_float_linear"));
}

// Scenario: every optional pipeline feature takes its core path
//   Given a pipeline asking for wireframe, depth clamp and a clamped depth bias
//   When two index ranges are drawn with multiDrawIndexed in a timed pass
//   Then each range is its own glDrawElements, the bias goes through
//       glPolygonOffset, and no query is started
TEST_F(CoreProfileTest, FeaturesFallBackToCore) {
    // Given
    glcb::Device dev;
    glcb::Pipeline p;
    p.wireframe = true;
    p.depthClamp = true;
    p.depthBias = {{1.0f, 2.0f, 0.5f}};
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const int32_t counts[] = {3, 3};
    const uint32_t firsts[] = {0, 3};
    glcb::PassDesc timed = pass();
    timed.timer = 0;

    // When
    cb.setPipeline(dev.createPipeline(p));
    cb.setVertexArray(2);
    cb.multiDrawIndexed(counts, firsts, 2);
    dev.submit(timed, cb);

    // Then
    EXPECT_TRUE(inOrder({js("gl.polygonOffset", 1, 2), js("gl.drawElements", GL_TRIANGLES, 3, GL_UNSIGNED_INT, 0),
                         js("gl.drawElements", GL_TRIANGLES, 3, GL_UNSIGNED_INT, 12)}));
    EXPECT_EQ(calls("gl.beginQuery") + calls("MD.") + calls("PM.") + calls("POC.") + calls("CC."), 0) << trace();
    EXPECT_DOUBLE_EQ(dev.gpuMs(0), 0.0);
}

// What the injected extension entry points were called with.
struct Recorded {
    std::vector<std::string> enabled;
    std::vector<GLsizei> counts;
    std::vector<uintptr_t> offsets;
    std::vector<bool> clipControl;
};
Recorded g_recorded;

glcb::ext::Api recordingApi() {
    glcb::ext::Api api;
    api.enable = [](const char* name) {
        g_recorded.enabled.emplace_back(name);
        return std::string(name) == "WEBGL_multi_draw" || std::string(name) == "EXT_clip_control" ||
               std::string(name) == "WEBGL_polygon_mode";
    };
    api.multiDrawElements = [](GLenum, const GLsizei* counts, GLenum, const void* const* offsets, GLsizei n) {
        for (GLsizei i = 0; i < n; ++i) {
            g_recorded.counts.push_back(counts[i]);
            g_recorded.offsets.push_back(reinterpret_cast<uintptr_t>(offsets[i]));
        }
    };
    api.clipControl = [](bool zeroToOne) { g_recorded.clipControl.push_back(zeroToOne); };
    // polygonMode is left null on purpose
    return api;
}

// Scenario: a native backend supplies the extension entry points
//   Given an entry-point table that grants multi-draw and clip control
//   When a device is created with it, two index ranges are multi-drawn and
//       zero-to-one depth is requested
//   Then those capabilities are on and the calls go to the table, not to core GL
TEST_F(CoreProfileTest, InjectedEntryPointsAreUsed) {
    // Given
    g_recorded = Recorded{};
    glcb::Device dev(recordingApi());
    ASSERT_TRUE(dev.caps().multiDraw);
    ASSERT_TRUE(dev.caps().clipControl);
    EXPECT_FALSE(dev.caps().depthClamp);

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const int32_t counts[] = {3, 3};
    const uint32_t firsts[] = {0, 3};
    cb.setPipeline(dev.createPipeline(glcb::Pipeline{}));
    cb.setVertexArray(2);
    cb.multiDrawIndexed(counts, firsts, 2);
    dev.submit(pass(), cb);
    EXPECT_TRUE(dev.setDepthZeroToOne(true));

    // Then
    EXPECT_THAT(g_recorded.counts, ::testing::ElementsAre(3, 3));
    EXPECT_THAT(g_recorded.offsets, ::testing::ElementsAre(0u, 12u));
    EXPECT_THAT(g_recorded.clipControl, ::testing::ElementsAre(true));
    EXPECT_EQ(calls("gl.drawElements"), 0) << trace();
    EXPECT_THAT(g_recorded.enabled, ::testing::Contains("EXT_disjoint_timer_query_webgl2"));
}

// Scenario: an extension is granted but its entry point is missing
//   Given a table whose enable() accepts WEBGL_polygon_mode but has no polygonMode function
//   When a device is created with it
//   Then the capability stays off
//   When a wireframe pipeline is drawn
//   Then the device does not call through a null pointer
TEST_F(CoreProfileTest, CapabilityNeedsItsEntryPoint) {
    // Given
    g_recorded = Recorded{};

    // When
    glcb::Device dev(recordingApi());

    // Then
    EXPECT_FALSE(dev.caps().polygonMode);

    // When / Then
    glcb::Pipeline wire;
    wire.wireframe = true;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(dev.createPipeline(wire));
    cb.draw(3);
    dev.submit(pass(), cb);  // must not crash
}

// Scenario: a table that grants every extension but brings no entry points
//   Given enable() answers yes to everything and all function entries are null
//   When a device is created with that table
//   Then the capabilities that work through an entry point are off
//   And the ones that are plain GL state (depth clamp, timer queries) are on
TEST_F(CoreProfileTest, GrantsWithoutEntryPointsOnlyEnableStateFeatures) {
    // Given
    glcb::ext::Api api;
    api.enable = [](const char*) { return true; };

    // When
    glcb::Device dev(api);

    // Then
    const glcb::Caps& caps = dev.caps();
    EXPECT_FALSE(caps.multiDraw || caps.clipControl || caps.polygonOffsetClamp || caps.polygonMode);
    EXPECT_TRUE(caps.depthClamp && caps.timerQuery && caps.colorBufferFloat);
    EXPECT_FALSE(dev.setDepthZeroToOne(true));
}

// Scenario: a native build reads a staging buffer by mapping it
//   Given a pending 6-byte read on a context without getBufferSubData
//   When its fence has signaled and the next submit runs
//   Then the staging buffer is mapped for reading, copied out and unmapped
//   And the slot holds the bytes
TEST_F(CoreProfileTest, ReadbackMapsTheStagingBuffer) {
    // Given
    glcb::Device dev;
    glcb::PassDesc compute;
    compute.raster = false;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.readBuffer(0, 11, 0, 6);
    dev.submit(compute, cb);
    cb.reset();
    g_gl.readbackData = {9, 8, 7, 6, 5, 4};
    g_gl.waitResult = GL_ALREADY_SIGNALED;

    // When
    dev.submit(compute, cb);

    // Then
    EXPECT_TRUE(inOrder({
        "gl.clientWaitSync(SY[1],0,0);",
        js("gl.bindBuffer", GL_COPY_READ_BUFFER, "B[100]"),
        js("native.mapBufferRange", GL_COPY_READ_BUFFER, 0, 6, GL_MAP_READ_BIT),
        js("native.unmapBuffer", GL_COPY_READ_BUFFER),
        js("gl.bindBuffer", GL_COPY_READ_BUFFER, "B[0]"),
        "gl.deleteSync(SY[1]);",
    }));
    const glcb::Readback got = dev.readback(0);
    ASSERT_EQ(got.size, 6u);
    EXPECT_EQ(std::vector<uint8_t>(got.data, got.data + got.size), g_gl.readbackData);
}

// Scenario: the map fails
//   Given a delivered read of {1, 2} and a second pending read
//   When mapping the staging buffer fails
//   Then the slot holds zeros, not the previous bytes, and nothing is unmapped
TEST_F(CoreProfileTest, FailedMapDeliversZeros) {
    // Given
    glcb::Device dev;
    glcb::PassDesc compute;
    compute.raster = false;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.readBuffer(0, 11, 0, 2);
    g_gl.readbackData = {1, 2};
    g_gl.waitResult = GL_ALREADY_SIGNALED;
    dev.submit(compute, cb);
    dev.submit(compute, cb);  // delivers the first, stages the second
    ASSERT_EQ(dev.readback(0).data[0], 1);

    // When
    g_gl.mapFails = true;
    cb.reset();
    dev.submit(compute, cb);

    // Then
    const glcb::Readback got = dev.readback(0);
    EXPECT_EQ(got.sequence, 2u);
    ASSERT_EQ(got.size, 2u);
    EXPECT_EQ(got.data[0], 0);
    EXPECT_EQ(got.data[1], 0);
    EXPECT_EQ(calls("native.unmapBuffer"), 1) << trace();
}

}  // namespace
