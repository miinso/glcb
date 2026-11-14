// Unit: glcb::indexStride and glcb::indexOffset, index-buffer arithmetic.
#include "glcb/glcb.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <type_traits>

namespace {

// Scenario: each GL index type has its byte width
//   Then UNSIGNED_BYTE is 1, UNSIGNED_SHORT is 2 and UNSIGNED_INT is 4
TEST(IndexStride, MatchesTheIndexType) {
    EXPECT_EQ(glcb::indexStride(GL_UNSIGNED_BYTE), 1u);
    EXPECT_EQ(glcb::indexStride(GL_UNSIGNED_SHORT), 2u);
    EXPECT_EQ(glcb::indexStride(GL_UNSIGNED_INT), 4u);
}

// Scenario: GL takes the first index as a byte offset disguised as a pointer
//   Given 16-bit indices
//   Then first index 3 is byte offset 6, and first index 0 is the null offset
//   And with 8-bit indices the offset is the index itself
TEST(IndexOffset, IsFirstIndexTimesStride) {
    EXPECT_EQ(glcb::indexOffset(3, GL_UNSIGNED_SHORT), reinterpret_cast<const void*>(uintptr_t{6}));
    EXPECT_EQ(glcb::indexOffset(3, GL_UNSIGNED_BYTE), reinterpret_cast<const void*>(uintptr_t{3}));
    EXPECT_EQ(glcb::indexOffset(5, GL_UNSIGNED_INT), reinterpret_cast<const void*>(uintptr_t{20}));
    EXPECT_EQ(glcb::indexOffset(0, GL_UNSIGNED_INT), nullptr);
}

// Scenario: a device is a unique owner of GL objects
//   Then it can be neither copied nor moved
TEST(DeviceType, IsNeitherCopyableNorMovable) {
    EXPECT_FALSE(std::is_copy_constructible<glcb::Device>::value);
    EXPECT_FALSE(std::is_copy_assignable<glcb::Device>::value);
    EXPECT_FALSE(std::is_move_constructible<glcb::Device>::value);
    EXPECT_FALSE(std::is_move_assignable<glcb::Device>::value);
}

// Scenario: a default-constructed capture command holds no garbage
//   Then its pipeline, target count and discard flag are zero
TEST(BeginTfCommand, DefaultsToZero) {
    glcb::cmd::BeginTF c;
    EXPECT_EQ(c.pipeline, 0u);
    EXPECT_EQ(c.count, 0u);
    EXPECT_EQ(c.discard, 0u);
}

}  // namespace
