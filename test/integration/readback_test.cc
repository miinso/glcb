// Feature: asynchronous readback. A request copies into a staging buffer and
// leaves a fence; the bytes are fetched on a later submit, once the fence has
// signaled, so no call ever waits for the GPU.
#include "glcb/glcb.h"

#include "test/gl_test.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace {

using gltest::calls;
using gltest::inOrder;
using gltest::js;
using gltest::trace;

class ReadbackTest : public gltest::GlTest {
protected:
    static glcb::PassDesc compute() {
        glcb::PassDesc d;
        d.raster = false;
        return d;
    }
    static glcb::PassDesc raster() {
        glcb::PassDesc d;
        d.width = d.height = 64;
        return d;
    }
    // One submit that asks for `size` bytes of buffer 11 on `slot`.
    static void request(glcb::Device& dev, uint32_t slot, uint32_t size, uint32_t offset = 0) {
        glcb::CommandBuffer cb(dev.caps().uboAlign);
        cb.readBuffer(slot, 11, offset, size);
        dev.submit(compute(), cb);
    }
    // One submit that records nothing; it still polls.
    static void tick(glcb::Device& dev) {
        const glcb::CommandBuffer cb(dev.caps().uboAlign);
        dev.submit(compute(), cb);
    }
};

// Scenario: a buffer read is staged, not fetched
//   Given a stream that asks for 48 bytes of buffer 11 from offset 8
//   When it is submitted
//   Then the device creates a staging buffer and sizes it without data
//   And copies the range into it through COPY_READ, which it releases again
//   And leaves a fence, then flushes so the fence can signal
//   And nothing has been read back yet
TEST_F(ReadbackTest, ReadBufferCopiesIntoStagingAndLeavesAFence) {
    // Given
    glcb::Device dev;

    // When
    request(dev, 0, 48, 8);

    // Then
    EXPECT_TRUE(inOrder({
        "B[100]=gl.createBuffer();",
        js("gl.bindBuffer", GL_COPY_WRITE_BUFFER, "B[100]"),
        js("gl.bufferData", GL_COPY_WRITE_BUFFER, 48, GL_STREAM_READ),
        js("gl.bindBuffer", GL_COPY_READ_BUFFER, "B[11]"),
        js("gl.copyBufferSubData", GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 8, 0, 48),
        js("gl.bindBuffer", GL_COPY_READ_BUFFER, "B[0]"),
        js("SY[1]=gl.fenceSync", GL_SYNC_GPU_COMMANDS_COMPLETE, 0),
        "gl.flush();",
    }));
    EXPECT_EQ(calls("gl.getBufferSubData"), 0) << trace();
    EXPECT_EQ(dev.readback(0).sequence, 0u);
    EXPECT_EQ(dev.readback(0).size, 0u);
}

// Scenario: the fence has not signaled
//   Given a pending read
//   When two more submits go by
//   Then each asks the fence once, without waiting
//   And nothing is fetched or delivered, and no further flush is issued
TEST_F(ReadbackTest, NothingIsDeliveredWhileTheFenceIsPending) {
    // Given
    glcb::Device dev;
    request(dev, 0, 48);

    // When
    tick(dev);
    tick(dev);

    // Then
    EXPECT_EQ(calls("gl.clientWaitSync(SY[1],0,0);"), 2) << trace();
    EXPECT_EQ(calls("gl.clientWaitSync"), 2) << trace();
    EXPECT_EQ(calls("gl.getBufferSubData"), 0) << trace();
    EXPECT_EQ(calls("gl.deleteSync"), 0) << trace();
    EXPECT_EQ(calls("gl.flush"), 1) << trace();
    EXPECT_EQ(dev.readback(0).sequence, 0u);
}

// Scenario: the fence signals
//   Given a pending 6-byte read and a GPU that has finished it
//   When the next submit runs
//   Then the staging buffer is fetched through COPY_READ with getBufferSubData
//   And the binding is released and the fence deleted
//   And the slot holds the bytes with sequence 1
TEST_F(ReadbackTest, BytesArriveOnTheSubmitAfterTheFenceSignals) {
    // Given
    glcb::Device dev;
    request(dev, 0, 6);
    g_gl.readbackData = {1, 2, 3, 4, 5, 6};
    g_gl.waitResult = GL_ALREADY_SIGNALED;
    const size_t mark = g_log.size();

    // When
    tick(dev);

    // Then
    EXPECT_EQ(trace(mark), std::string("\ntrace:\n") +
                               "  gl.clientWaitSync(SY[1],0,0);\n" +
                               "  " + js("gl.bindBuffer", GL_COPY_READ_BUFFER, "B[100]") + "\n" +
                               "  " + js("gl.getBufferSubData", GL_COPY_READ_BUFFER, 0, "RB[RB.length]=new Uint8Array(6)") + "\n" +
                               "  " + js("gl.bindBuffer", GL_COPY_READ_BUFFER, "B[0]") + "\n" +
                               "  gl.deleteSync(SY[1]);\n");
    const glcb::Readback got = dev.readback(0);
    ASSERT_EQ(got.size, 6u);
    EXPECT_EQ(std::vector<uint8_t>(got.data, got.data + got.size), g_gl.readbackData);
    EXPECT_EQ(got.sequence, 1u);
}

// Scenario: the fence signals during the poll itself
//   Given a pending read
//   When clientWaitSync answers CONDITION_SATISFIED
//   Then the read is delivered just the same
TEST_F(ReadbackTest, ConditionSatisfiedDelivers) {
    // Given
    glcb::Device dev;
    request(dev, 0, 4);

    // When
    g_gl.waitResult = GL_CONDITION_SATISFIED;
    tick(dev);

    // Then
    EXPECT_EQ(dev.readback(0).sequence, 1u);
    EXPECT_EQ(dev.readback(0).size, 4u);
}

// Scenario: the wait fails
//   Given a pending read
//   When clientWaitSync answers WAIT_FAILED
//   Then nothing is fetched
TEST_F(ReadbackTest, WaitFailedDeliversNothing) {
    // Given
    glcb::Device dev;
    request(dev, 0, 4);

    // When
    g_gl.waitResult = GL_WAIT_FAILED;
    tick(dev);

    // Then
    EXPECT_EQ(calls("gl.getBufferSubData"), 0) << trace();
    EXPECT_EQ(dev.readback(0).sequence, 0u);
}

// Scenario: a frame that reads nothing back
//   Given a stream with a draw and no read request
//   When it is submitted
//   Then no fence, flush or fence poll reaches GL
TEST_F(ReadbackTest, SubmitWithoutReadbacksNeitherFencesNorFlushes) {
    // Given
    glcb::Device dev;
    glcb::Pipeline pipeline;
    pipeline.program = 1;
    const glcb::PipelineId p = dev.createPipeline(pipeline);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(p);
    cb.setVertexArray(1);
    cb.draw(3);

    // When
    dev.submit(raster(), cb);

    // Then
    EXPECT_EQ(calls("SY["), 0) << trace();
    EXPECT_EQ(calls("gl.flush"), 0) << trace();
    EXPECT_EQ(calls("gl.clientWaitSync"), 0) << trace();
}

// Scenario: two slots are read in one submit
//   Given one stream asking for 8 bytes on slot 0 and 16 bytes on slot 3
//   When it is submitted and the GPU finishes
//   Then there are two staging buffers and two fences but a single flush, after both
//   And each slot delivers its own size
TEST_F(ReadbackTest, SlotsAreIndependentAndShareOneFlush) {
    // Given
    glcb::Device dev;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.readBuffer(0, 11, 0, 8);
    cb.readBuffer(3, 10, 0, 16);

    // When
    dev.submit(compute(), cb);
    g_gl.waitResult = GL_ALREADY_SIGNALED;
    tick(dev);

    // Then
    EXPECT_EQ(calls("gl.flush"), 1) << trace();
    EXPECT_TRUE(inOrder({"SY[1]=gl.fenceSync", "SY[2]=gl.fenceSync", "gl.flush();"}));
    EXPECT_EQ(calls("B[100]=") + calls("B[101]="), 2) << trace();
    EXPECT_EQ(dev.readback(0).size, 8u);
    EXPECT_EQ(dev.readback(3).size, 16u);
    EXPECT_EQ(dev.readback(0).sequence, 1u);
    EXPECT_EQ(dev.readback(3).sequence, 1u);
    EXPECT_EQ(dev.readback(1).sequence, 0u);
}

// Scenario: a device has sixteen readback slots
//   Given a stream asking for 8 bytes on slot 15, the last one
//   When it is submitted and the GPU finishes
//   Then that slot delivers them
TEST_F(ReadbackTest, ADeviceHasSixteenReadbackSlots) {
    // Given
    glcb::Device dev;
    ASSERT_EQ(glcb::Device::kReadbacks, 16u);

    // When
    request(dev, 15, 8);
    g_gl.waitResult = GL_ALREADY_SIGNALED;
    tick(dev);

    // Then
    EXPECT_EQ(dev.readback(15).size, 8u);
    EXPECT_EQ(dev.readback(15).sequence, 1u);
}

// Scenario: reads of one slot complete oldest first
//   Given two pending reads on slot 0
//   When the fences are not signaled
//   Then only the oldest fence is asked
//   When they are signaled
//   Then both are fetched in order on one submit and the slot holds the newest
TEST_F(ReadbackTest, CompletesInOrderAndStopsAtTheFirstPendingFence) {
    // Given
    glcb::Device dev;
    request(dev, 0, 4);
    request(dev, 0, 12);  // polls SY[1] once

    // When
    tick(dev);

    // Then
    EXPECT_EQ(calls("gl.clientWaitSync(SY[1]"), 2) << trace();
    EXPECT_EQ(calls("gl.clientWaitSync(SY[2]"), 0) << trace();

    // When
    g_gl.waitResult = GL_ALREADY_SIGNALED;
    tick(dev);

    // Then
    EXPECT_TRUE(inOrder({
        js("gl.getBufferSubData", GL_COPY_READ_BUFFER, 0, "RB[RB.length]=new Uint8Array(4)"),
        "gl.deleteSync(SY[1]);",
        js("gl.getBufferSubData", GL_COPY_READ_BUFFER, 0, "RB[RB.length]=new Uint8Array(12)"),
        "gl.deleteSync(SY[2]);",
    }));
    EXPECT_EQ(dev.readback(0).sequence, 2u);
    EXPECT_EQ(dev.readback(0).size, 12u);
}

// Scenario: the GPU never catches up
//   Given fences that never signal
//   When the same slot is requested on six submits
//   Then four reads are staged and the other two are dropped
TEST_F(ReadbackTest, AFullSlotDropsFurtherRequests) {
    // Given
    glcb::Device dev;

    // When
    for (int i = 0; i < 6; ++i) request(dev, 0, 4);

    // Then
    EXPECT_EQ(calls("gl.copyBufferSubData"), 4) << trace();
    EXPECT_EQ(calls("SY["), 4) << trace();
    EXPECT_EQ(calls("gl.flush"), 4) << trace();
    EXPECT_EQ(calls("B[10"), 4) << trace();  // B[100]..B[103]
}

// Scenario: pixel requests are bounded the same way
//   Given fences that never signal
//   When pixels are requested on five submits
//   Then four reads are staged and the fifth is dropped
TEST_F(ReadbackTest, AFullSlotDropsPixelRequestsToo) {
    // Given
    glcb::Device dev;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.readPixels(0, 0, 0, 1, 1);

    // When
    for (int i = 0; i < 5; ++i) dev.submit(raster(), cb);

    // Then
    EXPECT_EQ(calls("gl.readPixels"), 4) << trace();
    EXPECT_EQ(calls("SY["), 4) << trace();
}

// Scenario: staging buffers are recycled
//   Given a GPU that finishes every read by the next submit
//   When five 48-byte reads go through one slot
//   Then four staging buffers exist and each was sized once
//   When a 96-byte read and then a 16-byte read follow
//   Then only the larger one resizes its staging buffer
TEST_F(ReadbackTest, StagingIsReusedAndOnlyGrows) {
    // Given
    glcb::Device dev;
    g_gl.waitResult = GL_ALREADY_SIGNALED;

    // When
    for (int i = 0; i < 5; ++i) request(dev, 0, 48);

    // Then
    EXPECT_EQ(calls("B[10"), 4) << trace();
    EXPECT_EQ(calls(js("gl.bufferData", GL_COPY_WRITE_BUFFER, 48, GL_STREAM_READ)), 4) << trace();
    EXPECT_EQ(calls("gl.copyBufferSubData"), 5) << trace();

    // When
    request(dev, 0, 96);
    request(dev, 0, 16);

    // Then
    EXPECT_EQ(calls("B[10"), 4) << trace();
    EXPECT_EQ(calls("gl.bufferData"), 5) << trace();
    EXPECT_EQ(calls(js("gl.bufferData", GL_COPY_WRITE_BUFFER, 96, GL_STREAM_READ)), 1) << trace();
    EXPECT_EQ(calls("gl.copyBufferSubData"), 7) << trace();
}

// Scenario: pixels are packed into a staging buffer
//   Given a raster pass whose stream draws and then asks for a 2x3 block at (4, 8)
//   When it is submitted
//   Then readPixels runs after the draw with a pack buffer of 24 bytes bound
//   And the pack binding is released before the fence
//   When the GPU finishes and one more submit goes by
//   Then the bytes arrive like any other read
TEST_F(ReadbackTest, ReadPixelsPacksIntoStagingAndFences) {
    // Given
    glcb::Device dev;
    glcb::Pipeline pipeline;
    pipeline.program = 1;
    const glcb::PipelineId p = dev.createPipeline(pipeline);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(p);
    cb.setVertexArray(1);
    cb.draw(3);
    cb.readPixels(2, 4, 8, 2, 3);

    // When
    dev.submit(raster(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        "gl.drawArrays",
        "B[100]=gl.createBuffer();",
        js("gl.bindBuffer", GL_PIXEL_PACK_BUFFER, "B[100]"),
        js("gl.bufferData", GL_PIXEL_PACK_BUFFER, 24, GL_STREAM_READ),
        js("gl.readPixels", 4, 8, 2, 3, GL_RGBA, GL_UNSIGNED_BYTE, 0),
        js("gl.bindBuffer", GL_PIXEL_PACK_BUFFER, "B[0]"),
        "SY[1]=gl.fenceSync",
        "gl.flush();",
    }));

    // When
    g_gl.waitResult = GL_ALREADY_SIGNALED;
    tick(dev);

    // Then
    EXPECT_TRUE(inOrder({
        js("gl.bindBuffer", GL_COPY_READ_BUFFER, "B[100]"),
        js("gl.getBufferSubData", GL_COPY_READ_BUFFER, 0, "RB[RB.length]=new Uint8Array(24)"),
    }));
    EXPECT_EQ(dev.readback(2).size, 24u);
    EXPECT_EQ(dev.readback(2).sequence, 1u);
}

// Scenario: a feedback target is read right after its capture
//   Given a stream that captures into buffer 11 and then asks for its bytes
//   When it is submitted
//   Then the target is unbound from transform feedback before it is bound for the copy
TEST_F(ReadbackTest, FeedbackTargetIsReadAfterItIsUnbound) {
    // Given
    glcb::Device dev;
    glcb::Pipeline points;
    points.program = 1;
    points.topology = GL_POINTS;
    points.depthTest = false;
    const glcb::PipelineId p = dev.createPipeline(points);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{11, 0, 0}};
    cb.beginTransformFeedback(p, out, 1);
    cb.setVertexArray(1);
    cb.draw(4);
    cb.endTransformFeedback();
    cb.readBuffer(0, 11, 0, 48);

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        "gl.endTransformFeedback",
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[0]"),
        js("gl.bindBuffer", GL_COPY_READ_BUFFER, "B[11]"),
        "gl.copyBufferSubData",
        js("gl.bindBuffer", GL_COPY_READ_BUFFER, "B[0]"),
    }));
}

// Scenario: the Emscripten build never maps a buffer
//   Given a GPU that finishes every read by the next submit
//   When a read is requested and the next submit delivers it
//   Then no native-only call was made (WebGL2 has no MAP_READ)
TEST_F(ReadbackTest, WebGlBuildNeverMapsABuffer) {
    // Given
    glcb::Device dev;
    g_gl.waitResult = GL_ALREADY_SIGNALED;

    // When
    request(dev, 0, 4);
    tick(dev);

    // Then
    ASSERT_EQ(dev.readback(0).sequence, 1u);
    EXPECT_EQ(calls("native."), 0) << trace();
}

// Scenario: the device is destroyed with reads outstanding
//   Given one delivered read and one still pending
//   When the device goes away
//   Then both staging buffers and the pending fence are deleted, the delivered fence only once
TEST_F(ReadbackTest, TeardownReleasesStagingBuffersAndPendingFences) {
    // Given
    auto dev = std::make_unique<glcb::Device>();
    g_gl.waitResult = GL_ALREADY_SIGNALED;
    request(*dev, 0, 4);
    tick(*dev);  // SY[1] delivered and deleted
    g_gl.waitResult = GL_TIMEOUT_EXPIRED;
    request(*dev, 0, 4);  // SY[2] pending

    // When
    dev.reset();

    // Then
    EXPECT_EQ(calls("gl.deleteBuffer(B[99]);"), 1) << trace();
    EXPECT_EQ(calls("gl.deleteBuffer(B[100]);"), 1) << trace();
    EXPECT_EQ(calls("gl.deleteBuffer(B[101]);"), 1) << trace();
    EXPECT_EQ(calls("gl.deleteBuffer"), 3) << trace();
    EXPECT_EQ(calls("gl.deleteSync(SY[1]);"), 1) << trace();
    EXPECT_EQ(calls("gl.deleteSync(SY[2]);"), 1) << trace();
}

#ifndef NDEBUG

using ReadbackDeathTest = ReadbackTest;

// Scenario: pixels requested from a compute pass
//   Given a compute pass, which binds no framebuffer
//   When a readPixels request is replayed
//   Then the device aborts
TEST_F(ReadbackDeathTest, ReadPixelsNeedsARasterPass) {
    // Given
    glcb::Device dev;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.readPixels(0, 0, 0, 1, 1);

    // When / Then
    EXPECT_DEATH(dev.submit(compute(), cb), "readPixels outside a raster pass");
}

// Scenario: a buffer requested while a capture is open
//   Given an open transform feedback capture
//   When a readBuffer request is replayed
//   Then the device aborts (the source could be a bound target)
TEST_F(ReadbackDeathTest, ReadBufferInsideACaptureAborts) {
    // Given
    glcb::Device dev;
    glcb::Pipeline points;
    points.topology = GL_POINTS;
    const glcb::PipelineId p = dev.createPipeline(points);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{11, 0, 0}};
    cb.beginTransformFeedback(p, out, 1);
    cb.readBuffer(0, 11, 0, 4);
    cb.endTransformFeedback();

    // When / Then
    EXPECT_DEATH(dev.submit(compute(), cb), "readBuffer inside transform feedback");
}

// Scenario: a slot that does not exist
//   Given a request on slot 16 of 16
//   When it is replayed
//   Then the device aborts
TEST_F(ReadbackDeathTest, SlotOutOfRangeAborts) {
    // Given
    glcb::Device dev;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.readBuffer(glcb::Device::kReadbacks, 11, 0, 4);

    // When / Then
    EXPECT_DEATH(dev.submit(compute(), cb), "readback slot out of range");
}

#endif  // NDEBUG

}  // namespace
