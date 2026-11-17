// Feature: transform feedback as the compute path. WebGL2 rejects a draw when
// a feedback target is bound anywhere else, so binding hygiene is the spec.
#include "glcb/glcb.h"

#include "test/gl_test.h"

namespace {

using gltest::calls;
using gltest::inOrder;
using gltest::js;
using gltest::trace;

class TransformFeedbackTest : public gltest::GlTest {
protected:
    glcb::PassDesc compute() {
        glcb::PassDesc d;
        d.raster = false;
        return d;
    }
    glcb::Pipeline points(GLuint programId) {
        glcb::Pipeline p;
        p.program = programId;
        p.topology = GL_POINTS;
        p.depthTest = false;
        return p;
    }
};

// Scenario: CPU data is uploaded, then stepped on the GPU into a second buffer
//   Given a stream that updates buffer 10, then captures a 4-point draw into buffer 11
//   When it is submitted in a compute pass
//   Then the upload happens first
//   And COPY_WRITE is released before buffer 11 becomes a feedback target
//   And the draw sits between begin/end with the rasterizer off
//   And the target is unbound afterwards so it can feed the next draw
//   And the rasterizer is on again when the pass ends
TEST_F(TransformFeedbackTest, UploadThenCaptureFollowsWebGlBindingRules) {
    // Given
    glcb::Device dev;
    const glcb::PipelineId integrate = dev.createPipeline(points(1));
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const float x[3] = {1, 2, 3};
    const glcb::TfTarget out[] = {{11, 0, 0}};
    cb.updateBuffer(10, 0, x, sizeof x);
    cb.beginTransformFeedback(integrate, out, 1);
    cb.setVertexArray(1);
    cb.draw(4);
    cb.endTransformFeedback();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        js("gl.bindBuffer", GL_COPY_WRITE_BUFFER, "B[10]"),
        "gl.bufferSubData",
        "gl.useProgram(P[1]);",
        js("gl.bindBuffer", GL_COPY_WRITE_BUFFER, "B[0]"),
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[11]"),
        js("gl.enable", GL_RASTERIZER_DISCARD),
        js("gl.beginTransformFeedback", GL_POINTS),
        "gl.bindVertexArray(V[1]);",
        js("gl.drawArrays", GL_POINTS, 0, 4),
        "gl.endTransformFeedback();",
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[0]"),
        js("gl.disable", GL_RASTERIZER_DISCARD),
    }));
    EXPECT_EQ(calls("gl.bindFramebuffer"), 0) << trace();
}

// Scenario: several targets, one of them a sub-range
//   Given targets buffer 11 (whole) and buffer 12 (bytes 64..192)
//   When a capture is submitted
//   Then index 0 is bound with bindBufferBase and index 1 with bindBufferRange
//   And both indices are unbound after the capture
TEST_F(TransformFeedbackTest, TargetsBindByBaseOrRangeAndAreAllReleased) {
    // Given
    glcb::Device dev;
    const glcb::PipelineId p = dev.createPipeline(points(1));
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{11, 0, 0}, {12, 64, 128}};

    // When
    cb.beginTransformFeedback(p, out, 2);
    cb.draw(4);
    cb.endTransformFeedback();
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[11]"),
        js("gl.bindBufferRange", GL_TRANSFORM_FEEDBACK_BUFFER, 1, "B[12]", 64, 128),
        "gl.endTransformFeedback();",
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[0]"),
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 1, "B[0]"),
    }));
}

// Scenario: capture while still rasterizing
//   Given a raster pass and a capture recorded with rasterizerDiscard = false
//   When it is submitted
//   Then rasterizer discard is never toggled
TEST_F(TransformFeedbackTest, CaptureInsideARasterPassKeepsRasterizing) {
    // Given
    glcb::Device dev;
    const glcb::PipelineId p = dev.createPipeline(points(1));
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{11, 0, 0}};
    glcb::PassDesc raster;
    raster.width = raster.height = 8;

    // When
    cb.beginTransformFeedback(p, out, 1, /*rasterizerDiscard=*/false);
    cb.draw(4);
    cb.endTransformFeedback();
    dev.submit(raster, cb);

    // Then
    EXPECT_EQ(calls(js("gl.enable", GL_RASTERIZER_DISCARD)) + calls(js("gl.disable", GL_RASTERIZER_DISCARD)), 0) << trace();
    EXPECT_EQ(calls("gl.beginTransformFeedback"), 1) << trace();
}

// The remaining scenarios are contract violations: the device asserts in debug
// builds instead of sending GL a sequence that ES 3.0 / WebGL2 would reject.
#ifndef NDEBUG

// Scenario: indexed draw inside a capture
//   Given an open capture
//   When drawIndexed is replayed
//   Then the device aborts (ES 3.0 only allows glDrawArrays here)
TEST_F(TransformFeedbackTest, IndexedDrawInsideCaptureIsRejected) {
    // Given
    glcb::Device dev;
    const glcb::PipelineId p = dev.createPipeline(points(1));
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{11, 0, 0}};
    cb.beginTransformFeedback(p, out, 1);
    cb.drawIndexed(3);
    cb.endTransformFeedback();
    glcb::PassDesc raster;

    // When / Then
    EXPECT_DEATH(dev.submit(raster, cb), "indexed draw inside transform feedback");
}

// Scenario: program switch inside a capture
//   Given an open capture
//   When setPipeline is replayed
//   Then the device aborts
TEST_F(TransformFeedbackTest, PipelineSwitchInsideCaptureIsRejected) {
    // Given
    glcb::Device dev;
    const glcb::PipelineId p = dev.createPipeline(points(1));
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{11, 0, 0}};
    cb.beginTransformFeedback(p, out, 1);
    cb.setPipeline(p);
    cb.endTransformFeedback();

    // When / Then
    EXPECT_DEATH(dev.submit(compute(), cb), "program switch");
}

// Scenario: a capture needs an exact primitive mode
//   Given a triangle-strip pipeline
//   When a capture with it is replayed
//   Then the device aborts (mode must be POINTS, LINES or TRIANGLES)
TEST_F(TransformFeedbackTest, StripTopologyIsRejected) {
    // Given
    glcb::Device dev;
    glcb::Pipeline strip = points(1);
    strip.topology = GL_TRIANGLE_STRIP;
    const glcb::PipelineId p = dev.createPipeline(strip);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{11, 0, 0}};
    cb.beginTransformFeedback(p, out, 1);
    cb.endTransformFeedback();

    // When / Then
    EXPECT_DEATH(dev.submit(compute(), cb), "transform feedback needs POINTS, LINES or TRIANGLES");
}

// Scenario: an unterminated capture
//   Given a stream that begins a capture and never ends it
//   When it is replayed
//   Then the device aborts at the end of the stream
TEST_F(TransformFeedbackTest, UnterminatedCaptureIsRejected) {
    // Given
    glcb::Device dev;
    const glcb::PipelineId p = dev.createPipeline(points(1));
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{11, 0, 0}};
    cb.beginTransformFeedback(p, out, 1);

    // When / Then
    EXPECT_DEATH(dev.submit(compute(), cb), "stream ended inside transform feedback");
}

// Scenario: drawing in a compute pass without discarding
//   Given a compute pass and a plain draw outside any capture
//   When it is replayed
//   Then the device aborts (nothing to rasterize into)
TEST_F(TransformFeedbackTest, PlainDrawInComputePassIsRejected) {
    // Given
    glcb::Device dev;
    const glcb::PipelineId p = dev.createPipeline(points(1));
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(p);
    cb.draw(4);

    // When / Then
    EXPECT_DEATH(dev.submit(compute(), cb), "draw outside a raster pass needs a discarding capture");
}

#endif  // NDEBUG

}  // namespace
