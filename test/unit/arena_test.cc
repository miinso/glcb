// Unit: glcb::UniformArena, the per-stream staging area for uniform blocks.
#include "glcb/arena.h"

#include <gtest/gtest.h>

#include <cstring>
#include <vector>

namespace {

// Scenario: the first block starts at zero
//   Given an empty arena with alignment 256
//   When a 64-byte block is put
//   Then its offset is 0 and the arena holds 64 bytes
TEST(UniformArena, FirstBlockStartsAtZero) {
    // Given
    glcb::UniformArena arena(256);
    EXPECT_TRUE(arena.empty());
    const uint8_t block[64] = {};

    // When
    const uint32_t offset = arena.put(block, sizeof block);

    // Then
    EXPECT_EQ(offset, 0u);
    EXPECT_EQ(arena.size(), 64u);
}

// Scenario: later blocks start on the alignment
//   Given an arena with alignment 256 holding one 64-byte block
//   When a second and third block are put
//   Then their offsets are 256 and 512
TEST(UniformArena, BlocksStartOnTheAlignment) {
    // Given
    glcb::UniformArena arena(256);
    const uint8_t block[64] = {};
    (void)arena.put(block, sizeof block);

    // When
    const uint32_t second = arena.put(block, sizeof block);
    const uint32_t third = arena.put(block, sizeof block);

    // Then
    EXPECT_EQ(second, 256u);
    EXPECT_EQ(third, 512u);
}

// Scenario: a block is a copy, not a reference
//   Given a value 42 put into the arena
//   When the caller overwrites its variable with 7
//   Then the arena still holds 42
TEST(UniformArena, PutCopiesTheBytes) {
    // Given
    glcb::UniformArena arena(16);
    uint32_t value = 42;
    const uint32_t at = arena.put(&value, sizeof value);

    // When
    value = 7;

    // Then
    uint32_t stored;
    std::memcpy(&stored, arena.data() + at, sizeof stored);
    EXPECT_EQ(stored, 42u);
}

// Scenario: clearing starts over at zero
//   Given an arena with one block
//   When it is cleared and a block is put
//   Then the offset is 0 again
TEST(UniformArena, ClearStartsOver) {
    // Given
    glcb::UniformArena arena(256);
    const uint8_t block[8] = {};
    (void)arena.put(block, sizeof block);

    // When
    arena.clear();
    const bool emptied = arena.empty();
    const uint32_t offset = arena.put(block, sizeof block);

    // Then
    EXPECT_TRUE(emptied);
    EXPECT_EQ(offset, 0u);
}

// Scenario: arenas are concatenated into one frame buffer
//   Given arena A with 8 bytes of 0xAA and arena B with 8 bytes of 0xBB, alignment 256
//   When both are appended to an empty frame
//   Then A lands at base 0 and B at base 256, bytes intact
TEST(UniformArena, AppendToReturnsAlignedBases) {
    // Given
    glcb::UniformArena a(256), b(256);
    const std::vector<uint8_t> aa(8, 0xAA), bb(8, 0xBB);
    (void)a.put(aa.data(), 8);
    (void)b.put(bb.data(), 8);
    std::vector<uint8_t> frame;

    // When
    const uint32_t baseA = a.appendTo(frame);
    const uint32_t baseB = b.appendTo(frame);

    // Then
    EXPECT_EQ(baseA, 0u);
    EXPECT_EQ(baseB, 256u);
    ASSERT_EQ(frame.size(), 264u);
    EXPECT_EQ(frame[0], 0xAA);
    EXPECT_EQ(frame[256], 0xBB);
}

// Scenario: an empty arena adds nothing to the frame
//   Given a frame that already holds 8 bytes
//   When an empty arena is appended
//   Then the frame is still 8 bytes (no padding is uploaded for it)
TEST(UniformArena, EmptyArenaDoesNotPadTheFrame) {
    // Given
    glcb::UniformArena empty(256);
    std::vector<uint8_t> frame(8, 0);

    // When
    (void)empty.appendTo(frame);

    // Then
    EXPECT_EQ(frame.size(), 8u);
}

}  // namespace
