// Feature: a recorded command stream is replayed onto GL through a
// redundant-state filter, with one uniform upload per submit.
#include "glcb/glcb.h"

#include "test/gl_test.h"

namespace {

using gltest::calls;
using gltest::inOrder;
using gltest::js;
using gltest::trace;

struct Block {
    float v[16];
};

glcb::PassDesc pass(int32_t w = 64, int32_t h = 64) {
    glcb::PassDesc d;
    d.width = w;
    d.height = h;
    return d;
}

glcb::Pipeline program(GLuint id) {
    glcb::Pipeline p;
    p.program = id;
    return p;
}

class DeviceTest : public gltest::GlTest {};

// Scenario: recording never touches GL
//   Given a device
//   When every kind of command is recorded into a stream
//   Then no GL call has been made
//   And the stream reports it is not empty
TEST_F(DeviceTest, RecordingIssuesNoGlCalls) {
    // Given
    glcb::Device dev;
    const glcb::PipelineId p = dev.createPipeline(program(1));
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    EXPECT_TRUE(cb.empty());
    g_log.clear();  // creating the device made its frame UBO

    // When
    const float data[3] = {1, 2, 3};
    const int32_t counts[] = {3};
    const uint32_t firsts[] = {0};
    const glcb::TfTarget out[] = {{11, 0, 0}};
    cb.setPipeline(p);
    cb.setViewport(0, 0, 8, 8);
    cb.setVertexArray(2);
    cb.setUniforms(0, Block{});
    cb.setUniformBuffer(1, 7, 0, 64);
    cb.setTexture(0, GL_TEXTURE_2D, 5, 3);
    cb.updateBuffer(10, 0, data, sizeof data);
    cb.draw(3);
    cb.drawIndexed(3);
    cb.multiDrawIndexed(counts, firsts, 1);
    cb.beginTransformFeedback(p, out, 1);
    cb.endTransformFeedback();
    cb.readBuffer(0, 11, 0, 12);
    cb.readPixels(1, 0, 0, 8, 8);

    // Then
    EXPECT_TRUE(g_log.empty()) << trace();
    EXPECT_FALSE(cb.empty());
    cb.reset();
    EXPECT_TRUE(cb.empty());
}

// Scenario: two draws share pipeline, vertex array and texture
//   Given a stream that sets the same pipeline, VAO, texture and sampler before each of two draws
//   When the stream is submitted
//   Then the program, VAO, texture and sampler are each bound once
//   And both draws are issued
TEST_F(DeviceTest, RedundantStateIsFiltered) {
    // Given
    glcb::Device dev;
    const glcb::PipelineId p = dev.createPipeline(program(1));
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    for (int i = 0; i < 2; ++i) {
        cb.setPipeline(p);
        cb.setVertexArray(7);
        cb.setTexture(0, GL_TEXTURE_2D, 5, 3);
        cb.drawIndexed(6);
    }

    // When
    dev.submit(pass(), cb);

    // Then
    EXPECT_EQ(calls("gl.useProgram"), 1) << trace();
    EXPECT_EQ(calls("gl.bindVertexArray"), 1) << trace();
    EXPECT_EQ(calls("gl.bindTexture"), 1) << trace();
    EXPECT_EQ(calls("gl.bindSampler"), 1) << trace();
    EXPECT_EQ(calls("gl.activeTexture"), 1) << trace();
    EXPECT_EQ(calls("gl.drawElements"), 2) << trace();
}

// Scenario: an identical second frame
//   Given a stream that was already submitted once
//   When the same stream is submitted again
//   Then only pass setup, the uniform upload and the draw reach GL
TEST_F(DeviceTest, SecondIdenticalFrameReusesAllBindings) {
    // Given
    glcb::Device dev;
    const glcb::PipelineId p = dev.createPipeline(program(1));
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(p);
    cb.setVertexArray(7);
    cb.setTexture(0, GL_TEXTURE_2D, 5, 3);
    cb.setUniforms(0, Block{});
    cb.drawIndexed(6);
    dev.submit(pass(), cb);
    const size_t firstFrame = g_log.size();

    // When
    dev.submit(pass(), cb);

    // Then
    const std::vector<std::string> second(g_log.begin() + std::ptrdiff_t(firstFrame), g_log.end());
    g_log = second;
    EXPECT_EQ(calls("gl.useProgram") + calls("gl.bindVertexArray") + calls("gl.bindTexture") +
                  calls("gl.bindSampler") + calls("gl.viewport") + calls("gl.enable") +
                  calls("gl.disable") + calls("gl.depthFunc") + calls("gl.bindBufferRange"),
              0)
        << trace();
    EXPECT_EQ(calls("gl.bufferData"), 1) << trace();
    EXPECT_EQ(calls("gl.clear("), 1) << trace();
    EXPECT_EQ(calls("gl.drawElements"), 1) << trace();
}

// Scenario: uniform data is a snapshot taken at record time
//   Given a uniform block recorded with first value 1
//   When the caller overwrites its copy with -1 before submit
//   Then the uploaded bytes still hold 1
TEST_F(DeviceTest, UniformsAreSnapshottedAtRecordTime) {
    // Given
    glcb::Device dev;
    const glcb::PipelineId p = dev.createPipeline(program(1));
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    float value[4] = {1, 0, 0, 0};
    cb.setPipeline(p);
    cb.setUniforms(0, value, sizeof value);
    cb.draw(3);

    // When
    value[0] = -1;
    dev.submit(pass(), cb);

    // Then
    // (1.0f little-endian = 00 00 80 3f)
    EXPECT_EQ(calls("gl.bufferData(" + std::to_string(GL_UNIFORM_BUFFER) + ",new Uint8Array([0,0,128,63,"), 1) << trace();
}

// Scenario: streams recorded separately share one frame uniform buffer
//   Given stream A with two uniform blocks and stream B with one, all 64 bytes
//   And an offset alignment of 256
//   When both are submitted in one pass
//   Then there is exactly one uniform upload
//   And the blocks are bound at offsets 0, 256 and 512 of the frame buffer
TEST_F(DeviceTest, UniformOffsetsAreRebasedAcrossStreams) {
    // Given
    glcb::Device dev;
    const glcb::PipelineId p = dev.createPipeline(program(1));
    glcb::CommandBuffer cbs[2] = {glcb::CommandBuffer(dev.caps().uboAlign), glcb::CommandBuffer(dev.caps().uboAlign)};
    cbs[0].setPipeline(p);
    cbs[0].setUniforms(0, Block{});
    cbs[0].draw(3);
    cbs[0].setUniforms(0, Block{});
    cbs[0].draw(3);
    cbs[1].setPipeline(p);
    cbs[1].setUniforms(0, Block{});
    cbs[1].draw(3);

    // When
    dev.submit(pass(), cbs, 2);

    // Then
    EXPECT_EQ(calls("gl.bufferData"), 1) << trace();
    EXPECT_TRUE(inOrder({js("gl.bindBufferRange", GL_UNIFORM_BUFFER, 0, "B[99]", 0, 64),
                         js("gl.bindBufferRange", GL_UNIFORM_BUFFER, 0, "B[99]", 256, 64),
                         js("gl.bindBufferRange", GL_UNIFORM_BUFFER, 0, "B[99]", 512, 64)}));
    EXPECT_EQ(calls("gl.bindBufferRange"), 3) << trace();
}

// Scenario: a caller-owned uniform buffer is bound as given
//   Given a stream that binds buffer 7 at offset 128 on slot 2
//   When it is submitted after another stream that staged frame uniforms
//   Then buffer 7 is bound at offset 128, not rebased
TEST_F(DeviceTest, PersistentUniformBufferIsNotRebased) {
    // Given
    glcb::Device dev;
    const glcb::PipelineId p = dev.createPipeline(program(1));
    glcb::CommandBuffer cbs[2] = {glcb::CommandBuffer(dev.caps().uboAlign), glcb::CommandBuffer(dev.caps().uboAlign)};
    cbs[0].setPipeline(p);
    cbs[0].setUniforms(0, Block{});
    cbs[0].draw(3);
    cbs[1].setPipeline(p);
    cbs[1].setUniformBuffer(2, 7, 128, 64);
    cbs[1].draw(3);

    // When
    dev.submit(pass(), cbs, 2);

    // Then
    EXPECT_EQ(calls(js("gl.bindBufferRange", GL_UNIFORM_BUFFER, 2, "B[7]", 128, 64)), 1) << trace();
}

// Scenario: a pass clears depth after a pipeline disabled depth writes
//   Given a first pass drawn with a pipeline whose depthWrite is false
//   When a second pass that clears depth begins
//   Then the depth mask is re-enabled before glClear
TEST_F(DeviceTest, ClearReenablesDepthMask) {
    // Given
    glcb::Device dev;
    glcb::Pipeline noWrite = program(1);
    noWrite.depthWrite = false;
    const glcb::PipelineId p = dev.createPipeline(noWrite);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(p);
    cb.draw(3);
    dev.submit(pass(), cb);
    g_log.clear();

    // When
    dev.submit(pass(), cb);

    // Then
    EXPECT_TRUE(inOrder({"gl.depthMask(true);", "gl.clear(", "gl.depthMask(false);", "gl.drawArrays"}));
}

// Scenario: depth mask and func are dead state while the depth test is off
//   Given a pipeline with depthTest false and a non-default depthFunc
//   When it is drawn in a pass that does not clear depth
//   Then neither glDepthMask nor glDepthFunc is called
TEST_F(DeviceTest, DepthStateIsSkippedWhileTestIsOff) {
    // Given
    glcb::Device dev;
    glcb::Pipeline overlay = program(1);
    overlay.depthTest = false;
    overlay.depthFunc = GL_GREATER;
    const glcb::PipelineId p = dev.createPipeline(overlay);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(p);
    cb.draw(3);
    glcb::PassDesc d = pass();
    d.clearDepth = false;

    // When
    dev.submit(d, cb);

    // Then
    EXPECT_EQ(calls("gl.depthMask") + calls("gl.depthFunc"), 0) << trace();
    EXPECT_EQ(calls(js("gl.disable", GL_DEPTH_TEST)), 1) << trace();
}

// Scenario: pipeline state changes are applied as deltas
//   Given an opaque culled pipeline and an alpha-blended one on the same program
//   When both are drawn in one stream
//   Then the program is bound once
//   And blending is enabled and its function set once
//   And face culling is enabled once
TEST_F(DeviceTest, PipelineSwitchAppliesOnlyTheDifference) {
    // Given
    glcb::Device dev;
    glcb::Pipeline opaque = program(1);
    opaque.cull = GL_BACK;
    glcb::Pipeline alpha = opaque;
    alpha.blend = true;
    alpha.blendFunc[0] = GL_SRC_ALPHA;
    alpha.blendFunc[1] = GL_ONE_MINUS_SRC_ALPHA;
    const glcb::PipelineId a = dev.createPipeline(opaque), b = dev.createPipeline(alpha);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(a);
    cb.draw(3);
    cb.setPipeline(b);
    cb.draw(3);

    // When
    dev.submit(pass(), cb);

    // Then
    EXPECT_EQ(calls("gl.useProgram"), 1) << trace();
    EXPECT_EQ(calls(js("gl.enable", GL_CULL_FACE)), 1) << trace();
    EXPECT_EQ(calls(js("gl.cullFace", GL_BACK)), 1) << trace();
    EXPECT_EQ(calls(js("gl.enable", GL_BLEND)), 1) << trace();
    EXPECT_EQ(calls(js("gl.blendFuncSeparate", GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ZERO)), 1) << trace();
}

// Scenario: foreign code changed GL state behind the device's back
//   Given a stream that was submitted once
//   When invalidate() is called and the stream is submitted again
//   Then program and VAO are bound again
TEST_F(DeviceTest, InvalidateForcesStateToBeReapplied) {
    // Given
    glcb::Device dev;
    const glcb::PipelineId p = dev.createPipeline(program(1));
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(p);
    cb.setVertexArray(7);
    cb.draw(3);
    dev.submit(pass(), cb);

    // When
    dev.invalidate();
    dev.submit(pass(), cb);

    // Then
    EXPECT_EQ(calls("gl.useProgram"), 2) << trace();
    EXPECT_EQ(calls("gl.bindVertexArray"), 2) << trace();
}

// Scenario: the first index is converted to a byte offset by index type
//   Given a VAO with 16-bit indices
//   When 6 indices are drawn starting at index 3
//   Then glDrawElements receives byte offset 6
//   And an instanced draw goes through glDrawElementsInstanced
TEST_F(DeviceTest, IndexedDrawOffsetFollowsIndexType) {
    // Given
    glcb::Device dev;
    const glcb::PipelineId p = dev.createPipeline(program(1));
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(p);
    cb.setVertexArray(7, GL_UNSIGNED_SHORT);

    // When
    cb.drawIndexed(6, 3);
    cb.drawIndexed(6, 3, 4);
    dev.submit(pass(), cb);

    // Then
    EXPECT_EQ(calls(js("gl.drawElements", GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 6)), 1) << trace();
    EXPECT_EQ(calls(js("gl.drawElementsInstanced", GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 6, 4)), 1) << trace();
}

// Scenario: depth is discarded at the end of a pass
//   Given the default framebuffer, an offscreen framebuffer, and a pass that keeps depth
//   When each pass is submitted
//   Then the default framebuffer invalidates GL_DEPTH
//   And the offscreen one invalidates GL_DEPTH_ATTACHMENT
//   And the pass that keeps depth invalidates nothing
TEST_F(DeviceTest, DepthIsInvalidatedPerFramebufferKind) {
    // Given
    glcb::Device dev;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    glcb::PassDesc screen = pass(), offscreen = pass(), keep = pass();
    offscreen.fbo = 4;
    keep.discardDepth = false;

    // When / Then
    dev.submit(screen, cb);
    EXPECT_EQ(calls(js("gl.invalidateFramebuffer", GL_FRAMEBUFFER, "[" + std::to_string(GL_DEPTH) + "]")), 1) << trace();
    g_log.clear();
    dev.submit(offscreen, cb);
    EXPECT_EQ(calls(js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[4]")), 1) << trace();
    EXPECT_EQ(calls(js("gl.invalidateFramebuffer", GL_FRAMEBUFFER, "[" + std::to_string(GL_DEPTH_ATTACHMENT) + "]")), 1) << trace();
    g_log.clear();
    dev.submit(keep, cb);
    EXPECT_EQ(calls("gl.invalidateFramebuffer"), 0) << trace();
}

// Scenario: a compute-only pass leaves the framebuffer alone
//   Given a pass with raster = false
//   When a stream that only updates a buffer is submitted
//   Then no framebuffer is bound, cleared or invalidated and no viewport is set
//   And the buffer data is uploaded through GL_COPY_WRITE_BUFFER
TEST_F(DeviceTest, ComputePassTouchesNoFramebuffer) {
    // Given
    glcb::Device dev;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const uint8_t data[4] = {1, 2, 3, 4};
    cb.updateBuffer(10, 8, data, sizeof data);
    glcb::PassDesc compute;
    compute.raster = false;

    // When
    dev.submit(compute, cb);

    // Then
    EXPECT_EQ(calls("gl.bindFramebuffer") + calls("gl.clear") + calls("gl.invalidateFramebuffer") + calls("gl.viewport"), 0) << trace();
    EXPECT_TRUE(inOrder({js("gl.bindBuffer", GL_COPY_WRITE_BUFFER, "B[10]"),
                         js("gl.bufferSubData", GL_COPY_WRITE_BUFFER, 8, "new Uint8Array([1,2,3,4])")}));
}

// Scenario: a stream narrows the viewport inside a pass
//   Given a 64x64 pass
//   When the stream sets viewport (8, 8, 16, 16) twice and draws
//   Then the pass viewport is set first, the stream's once after it
TEST_F(DeviceTest, StreamViewportOverridesThePassViewport) {
    // Given
    glcb::Device dev;
    const glcb::PipelineId p = dev.createPipeline(program(1));
    glcb::CommandBuffer cb(dev.caps().uboAlign);

    // When
    cb.setPipeline(p);
    cb.setViewport(8, 8, 16, 16);
    cb.setViewport(8, 8, 16, 16);
    cb.draw(3);
    dev.submit(pass(), cb);

    // Then
    EXPECT_TRUE(inOrder({js("gl.viewport", 0, 0, 64, 64), js("gl.viewport", 8, 8, 16, 16), "gl.drawArrays"}));
    EXPECT_EQ(calls("gl.viewport"), 2) << trace();
}

// Scenario: a pass that clears nothing
//   Given a pass with clearColor and clearDepth off
//   When it is submitted
//   Then glClear is not called
//   And a pass that clears only depth passes just the depth bit
TEST_F(DeviceTest, ClearMaskFollowsThePassDescription) {
    // Given
    glcb::Device dev;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    glcb::PassDesc none = pass(), depthOnly = pass();
    none.clearColor = none.clearDepth = false;
    depthOnly.clearColor = false;

    // When / Then
    dev.submit(none, cb);
    EXPECT_EQ(calls("gl.clear"), 0) << trace();
    g_log.clear();
    dev.submit(depthOnly, cb);
    EXPECT_EQ(calls(js("gl.clear", GL_DEPTH_BUFFER_BIT)), 1) << trace();
    EXPECT_EQ(calls("gl.clearColor"), 0) << trace();
}

// Scenario: instanced non-indexed draw
//   Given a stream with a pipeline set
//   When 4 vertices are drawn with 10 instances
//   Then glDrawArraysInstanced is used
TEST_F(DeviceTest, InstancedDrawUsesTheInstancedEntryPoint) {
    // Given
    glcb::Device dev;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(dev.createPipeline(program(1)));

    // When
    cb.draw(4, 0, 10);
    dev.submit(pass(), cb);

    // Then
    EXPECT_EQ(calls(js("gl.drawArraysInstanced", GL_TRIANGLES, 0, 4, 10)), 1) << trace();
    EXPECT_EQ(calls("gl.drawArrays("), 0) << trace();
}

// Scenario: face culling transitions
//   Given pipelines culling none, back, front, none
//   When they are drawn in that order
//   Then culling is enabled once (none -> back), the face changes twice,
//       and culling is disabled once at the end
TEST_F(DeviceTest, CullFaceEnablesOnceAcrossFaceChanges) {
    // Given
    glcb::Device dev;
    glcb::Pipeline none = program(1), back = program(1), front = program(1);
    back.cull = GL_BACK;
    front.cull = GL_FRONT;
    const glcb::PipelineId n = dev.createPipeline(none), b = dev.createPipeline(back), f = dev.createPipeline(front);
    glcb::CommandBuffer cb(dev.caps().uboAlign);

    // When
    for (glcb::PipelineId id : {n, b, f, n}) {
        cb.setPipeline(id);
        cb.draw(3);
    }
    dev.submit(pass(), cb);

    // Then
    EXPECT_TRUE(inOrder({js("gl.disable", GL_CULL_FACE), js("gl.enable", GL_CULL_FACE), js("gl.cullFace", GL_BACK),
                         js("gl.cullFace", GL_FRONT), js("gl.disable", GL_CULL_FACE)}));
    EXPECT_EQ(calls(js("gl.enable", GL_CULL_FACE)), 1) << trace();
}

// Scenario: two blended pipelines with the same blend function
//   Given two programs that both blend with (SRC_ALPHA, ONE_MINUS_SRC_ALPHA)
//   When both are drawn
//   Then the blend function is set once
TEST_F(DeviceTest, SharedBlendFunctionIsSetOnce) {
    // Given
    glcb::Device dev;
    glcb::Pipeline a = program(1), b = program(2);
    for (glcb::Pipeline* p : {&a, &b}) {
        p->blend = true;
        p->blendFunc[0] = GL_SRC_ALPHA;
        p->blendFunc[1] = GL_ONE_MINUS_SRC_ALPHA;
    }
    glcb::CommandBuffer cb(dev.caps().uboAlign);

    // When
    cb.setPipeline(dev.createPipeline(a));
    cb.draw(3);
    cb.setPipeline(dev.createPipeline(b));
    cb.draw(3);
    dev.submit(pass(), cb);

    // Then
    EXPECT_EQ(calls("gl.useProgram"), 2) << trace();
    EXPECT_EQ(calls("gl.blendFuncSeparate"), 1) << trace();
}

// Scenario: a texture unit is rebound when either the target or the texture changes
//   Given unit 0 holding 2D texture 5
//   When texture 6 (2D), then texture 6 as a cube map, are bound to unit 0
//   Then each is bound, and the active unit is selected only once
TEST_F(DeviceTest, TextureRebindsOnTargetOrNameChange) {
    // Given
    glcb::Device dev;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(dev.createPipeline(program(1)));
    cb.setTexture(0, GL_TEXTURE_2D, 5);

    // When
    cb.setTexture(0, GL_TEXTURE_2D, 6);
    cb.setTexture(0, GL_TEXTURE_CUBE_MAP, 6);
    cb.draw(3);
    dev.submit(pass(), cb);

    // Then
    EXPECT_TRUE(inOrder({js("gl.bindTexture", GL_TEXTURE_2D, "T[5]"), js("gl.bindTexture", GL_TEXTURE_2D, "T[6]"),
                         js("gl.bindTexture", GL_TEXTURE_CUBE_MAP, "T[6]")}));
    EXPECT_EQ(calls("gl.activeTexture"), 1) << trace();
}

// Scenario: a texture and its sampler go to the unit they were set for
//   Given a stream that sets texture 5 on unit 1, then texture 6 with sampler 3 on unit 2
//   When it is submitted
//   Then unit 1 is selected before texture 5 is bound, and unit 2 before texture 6
//   And sampler 3 is bound on unit 2
TEST_F(DeviceTest, TextureAndSamplerGoToTheirUnit) {
    // Given
    glcb::Device dev;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(dev.createPipeline(program(1)));
    cb.setTexture(1, GL_TEXTURE_2D, 5);
    cb.setTexture(2, GL_TEXTURE_2D, 6, 3);
    cb.draw(3);

    // When
    dev.submit(pass(), cb);

    // Then
    EXPECT_TRUE(inOrder({js("gl.activeTexture", GL_TEXTURE0 + 1), js("gl.bindTexture", GL_TEXTURE_2D, "T[5]"),
                         js("gl.activeTexture", GL_TEXTURE0 + 2), js("gl.bindTexture", GL_TEXTURE_2D, "T[6]")}))
        << trace();
    EXPECT_EQ(calls(js("gl.bindSampler", 2, "S[3]")), 1) << trace();
}

// Scenario: a uniform range is rebound when offset or size changes
//   Given buffer 7 bound on slot 0 as (offset 0, size 64)
//   When the same buffer is bound as (256, 64), then as (256, 128), then buffer 8 as (256, 128)
//   Then all four ranges are bound, and repeating the last one is filtered
TEST_F(DeviceTest, UniformRangeRebindsOnOffsetOrSizeChange) {
    // Given
    glcb::Device dev;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(dev.createPipeline(program(1)));
    cb.setUniformBuffer(0, 7, 0, 64);

    // When
    cb.setUniformBuffer(0, 7, 256, 64);
    cb.setUniformBuffer(0, 7, 256, 128);
    cb.setUniformBuffer(0, 8, 256, 128);
    cb.setUniformBuffer(0, 8, 256, 128);
    cb.draw(3);
    dev.submit(pass(), cb);

    // Then
    EXPECT_TRUE(inOrder({js("gl.bindBufferRange", GL_UNIFORM_BUFFER, 0, "B[7]", 0, 64),
                         js("gl.bindBufferRange", GL_UNIFORM_BUFFER, 0, "B[7]", 256, 64),
                         js("gl.bindBufferRange", GL_UNIFORM_BUFFER, 0, "B[7]", 256, 128),
                         js("gl.bindBufferRange", GL_UNIFORM_BUFFER, 0, "B[8]", 256, 128)}));
    EXPECT_EQ(calls("gl.bindBufferRange"), 4) << trace();
}

// Scenario: pipeline ids survive growth of the pipeline table
//   Given a stream recorded against the first pipeline
//   When a thousand more pipelines are created before submit
//   Then the draw still uses the first pipeline's program
TEST_F(DeviceTest, PipelineIdsStayValidAsTheTableGrows) {
    // Given
    glcb::Device dev;
    const glcb::PipelineId first = dev.createPipeline(program(42));
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(first);
    cb.draw(3);

    // When
    for (GLuint i = 0; i < 1000; ++i) (void)dev.createPipeline(program(1000 + i));
    dev.submit(pass(), cb);

    // Then
    EXPECT_EQ(calls("gl.useProgram(P[42]);"), 1) << trace();
}

// Scenario: a stream does not inherit the pipeline of the stream before it
//   Given stream A that sets a pipeline and draws
//   And stream B that draws without setting one
//   When both are submitted in one pass
//   Then the device rejects stream B's draw (debug builds)
TEST_F(DeviceTest, StreamMustSetItsOwnPipeline) {
    // Given
    glcb::Device dev;
    const glcb::PipelineId p = dev.createPipeline(program(1));
    glcb::CommandBuffer cbs[2] = {glcb::CommandBuffer(dev.caps().uboAlign), glcb::CommandBuffer(dev.caps().uboAlign)};
    cbs[0].setPipeline(p);
    cbs[0].draw(3);
    cbs[1].draw(3);

#ifndef NDEBUG
    // When / Then
    EXPECT_DEATH(dev.submit(pass(), cbs, 2), "draw before setPipeline in this stream");
#endif
}

}  // namespace
