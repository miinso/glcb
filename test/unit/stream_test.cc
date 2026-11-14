// Unit: glcb::alignUp and glcb::Stream, the byte stream commands are recorded into.
#include "glcb/stream.h"

#include <gtest/gtest.h>

#include <cstring>
#include <vector>

namespace {

struct Pair {
    uint32_t a, b;
};

std::vector<glcb::Stream::Record> records(const glcb::Stream& s) {
    std::vector<glcb::Stream::Record> out;
    glcb::Stream::Record r;
    for (glcb::Stream::Reader reader(s); reader.next(r);) out.push_back(r);
    return out;
}

// Scenario: a value already on the boundary stays put
//   Given alignment 8
//   Then 0 -> 0 and 8 -> 8
TEST(AlignUp, KeepsAlignedValues) {
    EXPECT_EQ(glcb::alignUp(0, 8), 0u);
    EXPECT_EQ(glcb::alignUp(8, 8), 8u);
}

// Scenario: a value past the boundary moves to the next one
//   Given alignment 8
//   Then 1 -> 8 and 9 -> 16
TEST(AlignUp, RoundsUpToTheNextMultiple) {
    EXPECT_EQ(glcb::alignUp(1, 8), 8u);
    EXPECT_EQ(glcb::alignUp(9, 8), 16u);
}

// Scenario: the alignment need not be a power of two
//   (GL only promises UNIFORM_BUFFER_OFFSET_ALIGNMENT is positive)
//   Then 5 aligned to 3 is 6
TEST(AlignUp, WorksForNonPowerOfTwo) {
    EXPECT_EQ(glcb::alignUp(5, 3), 6u);
}

// Scenario: a new stream
//   Then it is empty and a reader yields nothing
TEST(Stream, StartsEmpty) {
    glcb::Stream s;
    EXPECT_TRUE(s.empty());
    EXPECT_TRUE(records(s).empty());
}

// Scenario: one command round-trips
//   Given a stream
//   When a payload {7, 9} is pushed with op 3
//   Then the reader yields one record with op 3 and payload {7, 9}
TEST(Stream, PushedCommandReadsBack) {
    // Given
    glcb::Stream s;

    // When
    s.push(3, Pair{7, 9});

    // Then
    const auto r = records(s);
    ASSERT_EQ(r.size(), 1u);
    EXPECT_EQ(r[0].op, 3u);
    EXPECT_EQ(r[0].as<Pair>().a, 7u);
    EXPECT_EQ(r[0].as<Pair>().b, 9u);
    EXPECT_FALSE(s.empty());
}

// Scenario: commands come back in record order
//   When ops 1, 2, 3 are pushed
//   Then the reader yields 1, 2, 3
TEST(Stream, PreservesOrder) {
    glcb::Stream s;
    for (uint32_t op = 1; op <= 3; ++op) s.push(op, Pair{op, op});
    const auto r = records(s);
    ASSERT_EQ(r.size(), 3u);
    for (uint32_t i = 0; i < 3; ++i) EXPECT_EQ(r[i].op, i + 1);
}

// Scenario: every record ends on an 8-byte boundary
//   When a 4-byte payload is pushed, then another command
//   Then the stream size is a multiple of 8 after each push
//   And the second command is still readable
TEST(Stream, RecordsArePaddedToEightBytes) {
    glcb::Stream s;
    s.push(1, uint32_t{0xAABBCCDD});
    EXPECT_EQ(s.bytes() % 8, 0u);
    s.push(2, Pair{1, 2});
    EXPECT_EQ(s.bytes() % 8, 0u);
    const auto r = records(s);
    ASSERT_EQ(r.size(), 2u);
    EXPECT_EQ(r[0].as<uint32_t>(), 0xAABBCCDDu);
    EXPECT_EQ(r[1].as<Pair>().b, 2u);
}

// Scenario: variable-length data rides behind the payload
//   When a command is opened with payload {5, 0}, five bytes are appended, and it is closed
//   Then the record's trailing bytes are those five bytes
//   And the next command is unaffected
TEST(Stream, TrailingBytesFollowThePayload) {
    // Given
    glcb::Stream s;
    const uint8_t tail[5] = {1, 2, 3, 4, 5};

    // When
    const size_t at = s.open(9, Pair{5, 0});
    s.blob(tail, sizeof tail);
    s.close(at);
    s.push(10, Pair{0, 0});

    // Then
    const auto r = records(s);
    ASSERT_EQ(r.size(), 2u);
    EXPECT_EQ(r[0].op, 9u);
    EXPECT_EQ(std::memcmp(r[0].after<Pair>(), tail, sizeof tail), 0);
    EXPECT_GE(r[0].size, sizeof(Pair) + sizeof tail);
    EXPECT_EQ(r[1].op, 10u);
}

// Scenario: clearing reuses the allocation
//   Given a stream with commands
//   When it is cleared
//   Then it is empty and its capacity is unchanged
TEST(Stream, ClearKeepsCapacity) {
    glcb::Stream s;
    for (uint32_t i = 0; i < 100; ++i) s.push(i, Pair{i, i});
    const size_t capacity = s.capacity();
    s.clear();
    EXPECT_TRUE(s.empty());
    EXPECT_EQ(s.capacity(), capacity);
}

}  // namespace
