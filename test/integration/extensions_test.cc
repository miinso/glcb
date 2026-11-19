// Feature: optional WebGL2 extensions are used when the context has them and
// degrade to a fallback (or to nothing) when it does not.
#include "glcb/glcb.h"

#include "test/gl_test.h"

namespace {

using gltest::calls;
using gltest::inOrder;
using gltest::js;
using gltest::trace;

glcb::PassDesc pass() {
    glcb::PassDesc d;
    d.width = d.height = 8;
    return d;
}

class ExtensionsTest : public gltest::GlTest {
protected:
    // Two triangles of a 16-bit index buffer as separate sub-draws.
    void recordTwoRanges(glcb::CommandBuffer& cb, glcb::PipelineId p) {
        const int32_t counts[] = {3, 3};
        const uint32_t firsts[] = {0, 3};
        cb.setPipeline(p);
        cb.setVertexArray(2, GL_UNSIGNED_SHORT);
        cb.multiDrawIndexed(counts, firsts, 2);
    }
};

// Scenario: each capability follows its own extension
//   Given a context that offers every optional extension but one
//   When a device is created
//   Then the capability of that one is off
//   And every other capability is on
TEST_F(ExtensionsTest, EachCapabilityFollowsItsOwnExtension) {
    struct Row {
        const char* name;
        bool MockGl::*offered;
        bool glcb::Caps::*capability;
    };
    const Row rows[] = {
        {"WEBGL_multi_draw", &MockGl::multiDraw, &glcb::Caps::multiDraw},
        {"EXT_clip_control", &MockGl::clipControl, &glcb::Caps::clipControl},
        {"EXT_polygon_offset_clamp", &MockGl::polygonOffsetClamp, &glcb::Caps::polygonOffsetClamp},
        {"WEBGL_polygon_mode", &MockGl::polygonMode, &glcb::Caps::polygonMode},
        {"EXT_depth_clamp", &MockGl::depthClamp, &glcb::Caps::depthClamp},
        {"EXT_disjoint_timer_query_webgl2", &MockGl::timerQuery, &glcb::Caps::timerQuery},
        {"EXT_color_buffer_float", &MockGl::colorBufferFloat, &glcb::Caps::colorBufferFloat},
        {"EXT_float_blend", &MockGl::floatBlend, &glcb::Caps::floatBlend},
        {"OES_texture_float_linear", &MockGl::textureFloatLinear, &glcb::Caps::textureFloatLinear},
    };
    for (const Row& missing : rows) {
        // Given
        g_gl = MockGl{};
        g_gl.timerQuery = true;  // the fake context leaves this one off by default
        g_gl.*missing.offered = false;

        // When
        const glcb::Device dev;

        // Then
        for (const Row& row : rows)
            EXPECT_EQ(dev.caps().*row.capability, &row != &missing) << row.name << ", on a context without " << missing.name;
    }
}

// Scenario: the device reports the limits compute is planned against
//   Given a context whose captures hold 6 arrays, with 24 vertex attributes and 65536-byte uniform blocks
//   When a device is created
//   Then its capabilities carry those three numbers
//   And its profile hands them to the planner, with captures held to the 4 targets a capture command carries
TEST_F(ExtensionsTest, ReportsTheLimitsComputeIsPlannedAgainst) {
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
TEST_F(ExtensionsTest, AProfileNeverPromisesMoreCapturesThanTheContextHas) {
    // Given
    g_gl.maxTfSeparate = 3;

    // When
    const glcb::Device dev;

    // Then
    EXPECT_EQ(dev.profile().captures, 3u);
}

// Scenario: the device reports what a kernel's framebuffer can take
//   Given a context with 8 draw buffers but 3 colour attachments, whose fragment shaders sample 32 units
//   And one with 3 draw buffers but 8 attachments, and 8 units
//   And one with 8 of each
//   When a device is created on each
//   Then its capabilities carry the units, and the smaller of draw buffers and attachments
//   And its profile hands them to the planner, held to the 4 arrays a bind group writes
//     and the 16 units a device tracks
TEST_F(ExtensionsTest, ReportsWhatAKernelsFramebufferCanTake) {
    // Given
    g_gl.maxDrawBuffers = 8;
    g_gl.maxColorAttachments = 3;
    g_gl.maxTextureUnits = 32;

    // When
    const glcb::Device fewAttachments;
    g_gl.maxDrawBuffers = 3;
    g_gl.maxColorAttachments = 8;
    g_gl.maxTextureUnits = 8;
    const glcb::Device fewDrawBuffers;
    g_gl.maxDrawBuffers = 8;
    const glcb::Device wide;

    // Then
    EXPECT_EQ(fewAttachments.caps().drawBuffers, 3u);
    EXPECT_EQ(fewAttachments.profile().drawBuffers, 3u);
    EXPECT_EQ(fewAttachments.caps().textureUnits, 32u);
    EXPECT_EQ(fewAttachments.profile().fragmentUnits, 16u);
    EXPECT_EQ(fewDrawBuffers.caps().drawBuffers, 3u);
    EXPECT_EQ(fewDrawBuffers.caps().textureUnits, 8u);
    EXPECT_EQ(fewDrawBuffers.profile().fragmentUnits, 8u);
    EXPECT_EQ(wide.caps().drawBuffers, 8u);
    EXPECT_EQ(wide.profile().drawBuffers, 4u);
}

// Scenario: float arrays in textures are planned only where float textures can be drawn into
//   Given a context with EXT_color_buffer_float and one without
//   When a device is created on each
//   Then the first one's profile has float targets and the second one's has none
TEST_F(ExtensionsTest, FloatTargetsFollowTheColourBufferFloatExtension) {
    // Given / When
    const glcb::Device with;
    g_gl.colorBufferFloat = false;
    const glcb::Device without;

    // Then
    EXPECT_TRUE(with.profile().floatTargets);
    EXPECT_FALSE(without.profile().floatTargets);
}

// Scenario: the device reports how many arrays a vertex shader can gather
//   Given a context whose vertex shaders sample 20 texture units, and one whose sample 8
//   When a device is created on each
//   Then its capabilities carry that number
//   And its profile hands it to the planner, held to the 16 units a device tracks
TEST_F(ExtensionsTest, ReportsTheUnitsGathersArePlannedAgainst) {
    // Given
    g_gl.maxVertexTextureUnits = 20;

    // When
    const glcb::Device wide;
    g_gl.maxVertexTextureUnits = 8;
    const glcb::Device narrow;

    // Then
    EXPECT_EQ(wide.caps().vertexTextureUnits, 20u);
    EXPECT_EQ(wide.profile().vertexUnits, 16u);
    EXPECT_EQ(narrow.caps().vertexTextureUnits, 8u);
    EXPECT_EQ(narrow.profile().vertexUnits, 8u);
}

// Scenario: the device reports how large a texture may be
//   Given a context whose textures may be 8192 texels a side
//   When a device is created
//   Then its capabilities carry that number
TEST_F(ExtensionsTest, ReportsTheLargestTextureSide) {
    // Given
    g_gl.maxTextureSize = 8192;

    // When
    const glcb::Device dev;

    // Then
    EXPECT_EQ(dev.caps().textureSize, 8192u);
}

// Scenario: a device can be held to textures smaller than the context's
//   Given a context whose textures may be 16384 texels a side
//   When one device is created held to 8192 a side, and another held to 32768
//   Then the first reports 8192, and an array of 67108864 floats in a texture is 8192 rows of 8192 on it:
//     the rows it has on every context of that size, whatever this one could hold
//   And the second reports the context's 16384: a device is given no more than the context has
TEST_F(ExtensionsTest, ADeviceCanBeHeldToSmallerTextures) {
    // Given
    g_gl.maxTextureSize = 16384;

    // When
    glcb::Device held(glcb::ext::defaultApi(), 8192);
    const glcb::Device over(glcb::ext::defaultApi(), 32768);
    const size_t from = g_log.size();
    const glcb::kernel::Type f32{glcb::kernel::Scalar::F32, 1};
    std::string why;
    const glcb::ArrayId large = held.createArray(f32, 1u << 26, nullptr, glcb::kernel::Home::Texture, &why);

    // Then
    EXPECT_EQ(held.caps().textureSize, 8192u);
    EXPECT_EQ(over.caps().textureSize, 16384u);
    ASSERT_NE(large, 0u) << why;
    EXPECT_TRUE(inOrder({js("gl.texStorage2D", GL_TEXTURE_2D, 1, GL_R32F, 8192, 8192)}, from)) << trace(from);
}

// Scenario: a device that is held to nothing has the context's textures
//   Given a context whose textures may be 16384 texels a side
//   When a device is created with no side to be held to
//   Then it reports 16384, and 67108864 floats are 16384 rows of 4096 on it
TEST_F(ExtensionsTest, ADeviceHeldToNothingHasTheContextsTextures) {
    // Given
    g_gl.maxTextureSize = 16384;

    // When
    glcb::Device dev;
    const size_t from = g_log.size();
    const glcb::kernel::Type f32{glcb::kernel::Scalar::F32, 1};
    std::string why;
    const glcb::ArrayId large = dev.createArray(f32, 1u << 26, nullptr, glcb::kernel::Home::Texture, &why);

    // Then
    EXPECT_EQ(dev.caps().textureSize, 16384u);
    ASSERT_NE(large, 0u) << why;
    EXPECT_TRUE(inOrder({js("gl.texStorage2D", GL_TEXTURE_2D, 1, GL_R32F, 4096, 16384)}, from)) << trace(from);
}

// Scenario: WEBGL_multi_draw collapses sub-draws into one call
//   Given a context with WEBGL_multi_draw
//   When two index ranges are recorded with multiDrawIndexed and submitted
//   Then one multiDrawElementsWEBGL call carries both counts and byte offsets
//   And glDrawElements is not called
TEST_F(ExtensionsTest, MultiDrawIsOneCallWithTheExtension) {
    // Given
    glcb::Device dev;
    ASSERT_TRUE(dev.caps().multiDraw);
    glcb::CommandBuffer cb(dev.caps().uboAlign);

    // When
    recordTwoRanges(cb, dev.createPipeline(glcb::Pipeline{}));
    dev.submit(pass(), cb);

    // Then
    EXPECT_EQ(calls(js("MD.multiDrawElementsWEBGL", GL_TRIANGLES, "[3,3]", 0, GL_UNSIGNED_SHORT, "[0,6]", 0, 2)), 1) << trace();
    EXPECT_EQ(calls("gl.drawElements"), 0) << trace();
}

// Scenario: multiDrawIndexed without the extension
//   Given a context without WEBGL_multi_draw
//   When two index ranges are recorded with multiDrawIndexed and submitted
//   Then each range is drawn with its own glDrawElements, in order
TEST_F(ExtensionsTest, MultiDrawFallsBackToALoop) {
    // Given
    g_gl.multiDraw = false;
    glcb::Device dev;
    ASSERT_FALSE(dev.caps().multiDraw);
    glcb::CommandBuffer cb(dev.caps().uboAlign);

    // When
    recordTwoRanges(cb, dev.createPipeline(glcb::Pipeline{}));
    dev.submit(pass(), cb);

    // Then
    EXPECT_TRUE(inOrder({js("gl.drawElements", GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, 0),
                         js("gl.drawElements", GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, 6)}));
    EXPECT_EQ(calls("MD."), 0) << trace();
}

// Scenario: wireframe follows the pipeline
//   Given a context with WEBGL_polygon_mode
//   When a wireframe pipeline is drawn and then a filled one
//   Then polygon mode is set to LINE and then back to FILL
TEST_F(ExtensionsTest, WireframeSwitchesPolygonModeBothWays) {
    // Given
    glcb::Device dev;
    glcb::Pipeline wire, fill;
    wire.wireframe = true;
    const glcb::PipelineId w = dev.createPipeline(wire), f = dev.createPipeline(fill);
    glcb::CommandBuffer cb(dev.caps().uboAlign);

    // When
    cb.setPipeline(w);
    cb.draw(3);
    cb.setPipeline(f);
    cb.draw(3);
    dev.submit(pass(), cb);

    // Then
    EXPECT_TRUE(inOrder({js("PM.polygonModeWEBGL", GL_FRONT_AND_BACK, GL_LINE_WEBGL), "gl.drawArrays",
                         js("PM.polygonModeWEBGL", GL_FRONT_AND_BACK, GL_FILL_WEBGL), "gl.drawArrays"}));
}

// Scenario: pipeline features whose extension is missing are ignored
//   Given a context without polygon mode, depth clamp or polygon offset clamp
//   When a pipeline asking for wireframe, depth clamp and a clamped depth bias is drawn
//   Then no extension entry point is called
//   And the depth bias is applied unclamped through glPolygonOffset
TEST_F(ExtensionsTest, MissingExtensionsDegradeQuietly) {
    // Given
    g_gl.polygonMode = g_gl.depthClamp = g_gl.polygonOffsetClamp = false;
    glcb::Device dev;
    glcb::Pipeline p;
    p.wireframe = true;
    p.depthClamp = true;
    p.depthBias[0] = 1.0f;
    p.depthBias[2] = 0.5f;
    glcb::CommandBuffer cb(dev.caps().uboAlign);

    // When
    cb.setPipeline(dev.createPipeline(p));
    cb.draw(3);
    dev.submit(pass(), cb);

    // Then
    EXPECT_EQ(calls("PM.") + calls("POC.") + calls(js("gl.enable", glcb::ext::kDepthClamp)), 0) << trace();
    EXPECT_TRUE(inOrder({js("gl.enable", GL_POLYGON_OFFSET_FILL), js("gl.polygonOffset", 1, 0), "gl.drawArrays"}));
}

// Scenario: depth bias and depth clamp with their extensions
//   Given a context with EXT_polygon_offset_clamp and EXT_depth_clamp
//   When a pipeline with bias (-1, -2, clamp 0.25) and depth clamp is drawn twice
//   Then the clamped offset and the depth clamp enable are each issued once
TEST_F(ExtensionsTest, DepthBiasAndClampUseTheirExtensions) {
    // Given
    glcb::Device dev;
    glcb::Pipeline p;
    p.depthClamp = true;
    p.depthBias[0] = -1.0f;
    p.depthBias[1] = -2.0f;
    p.depthBias[2] = 0.25f;
    const glcb::PipelineId id = dev.createPipeline(p);
    glcb::CommandBuffer cb(dev.caps().uboAlign);

    // When
    for (int i = 0; i < 2; ++i) {
        cb.setPipeline(id);
        cb.draw(3);
    }
    dev.submit(pass(), cb);

    // Then
    EXPECT_EQ(calls(js("POC.polygonOffsetClampEXT", -1, -2, 0.25)), 1) << trace();
    EXPECT_EQ(calls(js("gl.enable", glcb::ext::kDepthClamp)), 1) << trace();
    EXPECT_EQ(calls("gl.polygonOffset"), 0) << trace();
}

// Scenario: a pipeline that differs only in its bias clamp sends its own bias
//   Given a context with EXT_polygon_offset_clamp
//   And two pipelines with bias (0, 4), one clamped to 0.25 and one not clamped
//   When one is drawn after the other
//   Then the clamped offset is issued for each, the clamped one first
TEST_F(ExtensionsTest, BiasClampAloneIsAChangeOfBias) {
    // Given
    glcb::Device dev;
    glcb::Pipeline clamped;
    clamped.depthBias = {{0.0f, 4.0f, 0.25f}};
    glcb::Pipeline free = clamped;
    free.depthBias[2] = 0.0f;
    const glcb::PipelineId first = dev.createPipeline(clamped);
    const glcb::PipelineId second = dev.createPipeline(free);
    glcb::CommandBuffer cb(dev.caps().uboAlign);

    // When
    cb.setPipeline(first);
    cb.draw(3);
    cb.setPipeline(second);
    cb.draw(3);
    dev.submit(pass(), cb);

    // Then
    EXPECT_TRUE(inOrder({js("POC.polygonOffsetClampEXT", 0, 4, 0.25), "gl.drawArrays",
                         js("POC.polygonOffsetClampEXT", 0, 4, 0), "gl.drawArrays"}))
        << trace();
}

// Scenario: zero-to-one clip depth is only available with EXT_clip_control
//   Given one context with the extension and one without
//   When setDepthZeroToOne(true), then (false), is called on the first
//   Then it issues clipControlEXT with ZERO_TO_ONE, then NEGATIVE_ONE_TO_ONE, and reports true
//   When setDepthZeroToOne(true) is called on the second
//   Then it issues nothing and reports false
TEST_F(ExtensionsTest, ClipControlReportsAvailability) {
    {
        // Given
        glcb::Device dev;

        // When / Then
        EXPECT_TRUE(dev.setDepthZeroToOne(true));
        EXPECT_EQ(calls(js("CC.clipControlEXT", GL_LOWER_LEFT_EXT, GL_ZERO_TO_ONE_EXT)), 1) << trace();
        EXPECT_TRUE(dev.setDepthZeroToOne(false));
        EXPECT_EQ(calls(js("CC.clipControlEXT", GL_LOWER_LEFT_EXT, GL_NEGATIVE_ONE_TO_ONE_EXT)), 1) << trace();
    }
    g_log.clear();
    g_gl.clipControl = false;
    {
        glcb::Device dev;

        // When / Then
        EXPECT_FALSE(dev.setDepthZeroToOne(true));
        EXPECT_EQ(calls("CC."), 0) << trace();
    }
}

// Scenario: a depth bias given only in units
//   Given a pipeline with depthBias (0, 4, 0)
//   When it is drawn
//   Then polygon offset is enabled and set to (0, 4)
TEST_F(ExtensionsTest, UnitsOnlyDepthBiasStillEnablesOffset) {
    // Given
    g_gl.polygonOffsetClamp = false;
    glcb::Device dev;
    glcb::Pipeline p;
    p.depthBias[1] = 4.0f;
    glcb::CommandBuffer cb(dev.caps().uboAlign);

    // When
    cb.setPipeline(dev.createPipeline(p));
    cb.draw(3);
    dev.submit(pass(), cb);

    // Then
    EXPECT_TRUE(inOrder({js("gl.enable", GL_POLYGON_OFFSET_FILL), js("gl.polygonOffset", 0, 4)}));
}

class TimerTest : public gltest::GlTest {
protected:
    glcb::PassDesc timed() {
        glcb::PassDesc d = pass();
        d.timer = 3;
        return d;
    }
};

// Scenario: a timed pass is bracketed by a time-elapsed query
//   Given a context with EXT_disjoint_timer_query_webgl2
//   When a pass with a timer slot is submitted
//   Then the query begins before the framebuffer is bound and ends after the pass
TEST_F(TimerTest, QueryBracketsThePass) {
    // Given
    g_gl.timerQuery = true;
    glcb::Device dev;
    glcb::CommandBuffer cb(dev.caps().uboAlign);

    // When
    dev.submit(timed(), cb);

    // Then
    EXPECT_TRUE(inOrder({js("gl.beginQuery", glcb::ext::kTimeElapsed, "Q[500]"), "gl.bindFramebuffer",
                         "gl.invalidateFramebuffer", js("gl.endQuery", glcb::ext::kTimeElapsed)}));
}

// Scenario: results arrive late and the ring never overruns
//   Given a GPU that has not finished any query yet
//   When a timed pass is submitted six times
//   Then only four queries are started (the ring size) and gpuMs stays 0
//   When the GPU then reports 2,000,000 ns and the pass is submitted again
//   Then gpuMs is 2.0 and a new query can start
TEST_F(TimerTest, PendingQueriesAreBoundedAndResolveLater) {
    // Given
    g_gl.timerQuery = true;
    glcb::Device dev;
    glcb::CommandBuffer cb(dev.caps().uboAlign);

    // When
    for (int i = 0; i < 6; ++i) dev.submit(timed(), cb);

    // Then
    EXPECT_EQ(calls("gl.beginQuery"), 4) << trace();
    EXPECT_EQ(calls("gl.endQuery"), 4) << trace();
    EXPECT_DOUBLE_EQ(dev.gpuMs(3), 0.0);

    // When
    g_gl.queryReady = true;
    g_gl.queryResultNs = 2000000;
    dev.submit(timed(), cb);

    // Then
    EXPECT_DOUBLE_EQ(dev.gpuMs(3), 2.0);
    EXPECT_EQ(calls("gl.beginQuery"), 5) << trace();
}

// Scenario: the first timer slot times its pass like any other
//   Given a context with EXT_disjoint_timer_query_webgl2
//   When a pass on timer slot 0 is submitted, the GPU reports 3,000,000 ns and the pass is submitted again
//   Then a query was started for it and gpuMs(0) is 3.0
TEST_F(TimerTest, SlotZeroIsATimerSlot) {
    // Given
    g_gl.timerQuery = true;
    glcb::Device dev;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    glcb::PassDesc first = pass();
    first.timer = 0;

    // When
    dev.submit(first, cb);
    g_gl.queryReady = true;
    g_gl.queryResultNs = 3000000;
    dev.submit(first, cb);

    // Then
    EXPECT_EQ(calls("gl.beginQuery"), 2) << trace();
    EXPECT_DOUBLE_EQ(dev.gpuMs(0), 3.0);
}

// Scenario: a disjoint GPU event invalidates the measurement
//   Given a finished query and a context reporting GPU_DISJOINT
//   When the result is polled
//   Then the previous gpuMs value is kept
TEST_F(TimerTest, DisjointResultsAreDiscarded) {
    // Given
    g_gl.timerQuery = true;
    glcb::Device dev;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    dev.submit(timed(), cb);
    g_gl.queryReady = true;
    g_gl.queryResultNs = 5000000;
    g_gl.gpuDisjoint = true;

    // When
    dev.submit(timed(), cb);

    // Then
    EXPECT_DOUBLE_EQ(dev.gpuMs(3), 0.0);
}

// Scenario: an untimed pass on a context that has the timer extension
//   Given a context with EXT_disjoint_timer_query_webgl2
//   When a pass without a timer slot is submitted
//   Then no query is started
TEST_F(TimerTest, UntimedPassStartsNoQuery) {
    // Given
    g_gl.timerQuery = true;
    glcb::Device dev;
    glcb::CommandBuffer cb(dev.caps().uboAlign);

    // When
    dev.submit(pass(), cb);

    // Then
    EXPECT_EQ(calls("gl.beginQuery") + calls("gl.endQuery"), 0) << trace();
}

// Scenario: timers are inert without the extension
//   Given a context without EXT_disjoint_timer_query_webgl2
//   When a timed pass is submitted
//   Then no query call is made and gpuMs is 0
TEST_F(TimerTest, NoQueriesWithoutTheExtension) {
    // Given
    glcb::Device dev;
    glcb::CommandBuffer cb(dev.caps().uboAlign);

    // When
    dev.submit(timed(), cb);

    // Then
    EXPECT_EQ(calls("gl.beginQuery") + calls("gl.endQuery") + calls("gl.getQueryParameter") + calls("Q["), 0) << trace();
    EXPECT_DOUBLE_EQ(dev.gpuMs(3), 0.0);
}

}  // namespace
