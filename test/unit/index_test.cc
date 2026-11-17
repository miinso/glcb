// Unit: glcb::indexStride and glcb::indexOffset, index-buffer arithmetic.
#include "glcb/glcb.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <type_traits>

namespace {

// Scenario: each GL index type has its byte width
//   Given the three index types GL draws with
//   When the stride of each is asked for
//   Then UNSIGNED_BYTE is 1, UNSIGNED_SHORT is 2 and UNSIGNED_INT is 4
TEST(IndexStride, MatchesTheIndexType) {
    // Given / When / Then
    EXPECT_EQ(glcb::indexStride(GL_UNSIGNED_BYTE), 1u);
    EXPECT_EQ(glcb::indexStride(GL_UNSIGNED_SHORT), 2u);
    EXPECT_EQ(glcb::indexStride(GL_UNSIGNED_INT), 4u);
}

// Scenario: GL takes the first index as a byte offset disguised as a pointer
//   Given 16-bit indices
//   When a first index is turned into the offset GL takes
//   Then first index 3 is byte offset 6, and first index 0 is the null offset
//   And with 8-bit indices the offset is the index itself
TEST(IndexOffset, IsFirstIndexTimesStride) {
    // Given / When / Then
    EXPECT_EQ(glcb::indexOffset(3, GL_UNSIGNED_SHORT), reinterpret_cast<const void*>(uintptr_t{6}));
    EXPECT_EQ(glcb::indexOffset(3, GL_UNSIGNED_BYTE), reinterpret_cast<const void*>(uintptr_t{3}));
    EXPECT_EQ(glcb::indexOffset(5, GL_UNSIGNED_INT), reinterpret_cast<const void*>(uintptr_t{20}));
    EXPECT_EQ(glcb::indexOffset(0, GL_UNSIGNED_INT), nullptr);
}

// Scenario: a device is a unique owner of GL objects
//   Given the device type
//   When it is asked whether it can be constructed or assigned from another device
//   Then it can be neither copied nor moved
TEST(DeviceType, IsNeitherCopyableNorMovable) {
    // Given / When / Then
    EXPECT_FALSE(std::is_copy_constructible<glcb::Device>::value);
    EXPECT_FALSE(std::is_copy_assignable<glcb::Device>::value);
    EXPECT_FALSE(std::is_move_constructible<glcb::Device>::value);
    EXPECT_FALSE(std::is_move_assignable<glcb::Device>::value);
}

// Scenario: a default-constructed capture command holds no garbage
//   Given a capture command nothing has been written to
//   When its fields are read
//   Then its pipeline, target count and discard flag are zero
TEST(BeginTfCommand, DefaultsToZero) {
    // Given
    glcb::cmd::BeginTF c;
    // When / Then
    EXPECT_EQ(c.pipeline, 0u);
    EXPECT_EQ(c.count, 0u);
    EXPECT_EQ(c.discard, 0u);
}

}  // namespace
