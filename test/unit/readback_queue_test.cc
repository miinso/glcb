// Unit: glcb::ReadbackQueue, the bookkeeping for readbacks that are waiting
// on the GPU: N reusable slots in FIFO order, and the latest finished payload.
#include "glcb/readback.h"

#include <gtest/gtest.h>

#include <cstring>

namespace {

// Scenario: nothing has been read back yet
//   Given a new queue
//   When its result and its state are asked for
//   Then the sequence is 0, the payload is empty and nothing is pending
TEST(ReadbackQueue, StartsWithNoResult) {
    // Given
    glcb::ReadbackQueue<4> q;

    // When / Then
    EXPECT_EQ(q.sequence(), 0u);
    EXPECT_TRUE(q.bytes().empty());
    EXPECT_FALSE(q.pending());
    EXPECT_FALSE(q.full());
}

// Scenario: requests take slots in order until none is left
//   Given a new queue of four slots
//   When four requests begin
//   Then they use slots 0..3 and the queue is full
TEST(ReadbackQueue, BeginHandsOutSlotsUntilFull) {
    // Given
    glcb::ReadbackQueue<4> q;

    // When / Then
    for (uint32_t i = 0; i < 4; ++i) EXPECT_EQ(q.begin(16), i);
    EXPECT_TRUE(q.full());
    EXPECT_TRUE(q.pending());
}

// Scenario: the oldest request finishes first, with its own size
//   Given a 4-byte request followed by an 8-byte one
//   When the front is asked for
//   Then it is slot 0 with 4 bytes
//   When that request is completed
//   Then the front is slot 1 with 8 bytes
TEST(ReadbackQueue, CompletesOldestFirst) {
    // Given
    glcb::ReadbackQueue<4> q;
    (void)q.begin(4);
    (void)q.begin(8);

    // When / Then
    EXPECT_EQ(q.frontSlot(), 0u);
    EXPECT_EQ(q.frontSize(), 4u);

    // When
    (void)q.completeFront();

    // Then
    EXPECT_EQ(q.frontSlot(), 1u);
    EXPECT_EQ(q.frontSize(), 8u);
}

// Scenario: completing delivers the bytes the caller wrote
//   Given a pending 4-byte request
//   When it is completed and the returned storage is filled with 1, 2, 3, 4
//   Then the payload is those four bytes and the sequence is 1
TEST(ReadbackQueue, CompletedPayloadIsWhatWasWritten) {
    // Given
    glcb::ReadbackQueue<4> q;
    (void)q.begin(4);

    // When
    const uint8_t data[4] = {1, 2, 3, 4};
    std::memcpy(q.completeFront(), data, sizeof data);

    // Then
    ASSERT_EQ(q.bytes().size(), 4u);
    EXPECT_EQ(std::memcmp(q.bytes().data(), data, sizeof data), 0);
    EXPECT_EQ(q.sequence(), 1u);
    EXPECT_FALSE(q.pending());
}

// Scenario: the last result stays readable while new requests are in flight
//   Given one completed 4-byte readback
//   When another request begins
//   Then the payload and the sequence are unchanged
TEST(ReadbackQueue, ResultSurvivesNewRequests) {
    // Given
    glcb::ReadbackQueue<4> q;
    (void)q.begin(4);
    q.completeFront()[0] = 42;

    // When
    (void)q.begin(64);

    // Then
    EXPECT_EQ(q.bytes().size(), 4u);
    EXPECT_EQ(q.bytes()[0], 42);
    EXPECT_EQ(q.sequence(), 1u);
}

// Scenario: a finished slot is handed out again
//   Given a full queue
//   When the oldest request completes and a new one begins
//   Then the new request gets slot 0
TEST(ReadbackQueue, SlotsAreReused) {
    // Given
    glcb::ReadbackQueue<4> q;
    for (int i = 0; i < 4; ++i) (void)q.begin(1);

    // When
    (void)q.completeFront();
    const bool fullAfterCompleting = q.full();
    const uint32_t slot = q.begin(1);

    // Then
    EXPECT_FALSE(fullAfterCompleting);
    EXPECT_EQ(slot, 0u);
}

// Scenario: each completion counts
//   Given a new queue
//   When three requests begin and complete
//   Then the sequence is 3 and the payload has the size of the last one
TEST(ReadbackQueue, SequenceCountsCompletions) {
    // Given
    glcb::ReadbackQueue<4> q;

    // When
    for (uint32_t size = 1; size <= 3; ++size) {
        (void)q.begin(size);
        (void)q.completeFront();
    }

    // Then
    EXPECT_EQ(q.sequence(), 3u);
    EXPECT_EQ(q.bytes().size(), 3u);
}

}  // namespace
