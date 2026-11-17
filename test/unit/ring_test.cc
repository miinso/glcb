// Unit: glcb::Ring<N>, slot bookkeeping for in-flight GPU queries.
#include "glcb/ring.h"

#include <gtest/gtest.h>

namespace {

// Scenario: a new ring
//   Given a ring nothing has been pushed to
//   When its state is asked for
//   Then it is empty, not full, and holds 0
TEST(Ring, StartsEmpty) {
    // Given
    glcb::Ring<4> ring;
    // When / Then
    EXPECT_TRUE(ring.empty());
    EXPECT_FALSE(ring.full());
    EXPECT_EQ(ring.size(), 0u);
}

// Scenario: pushes hand out consecutive slots
//   Given an empty ring of four slots
//   When four entries are pushed
//   Then they get slots 0, 1, 2, 3 and the ring is full
TEST(Ring, PushHandsOutConsecutiveSlots) {
    // Given
    glcb::Ring<4> ring;
    // When / Then
    for (uint32_t i = 0; i < 4; ++i) EXPECT_EQ(ring.push(), i);
    EXPECT_TRUE(ring.full());
    EXPECT_EQ(ring.size(), 4u);
}

// Scenario: the front is the oldest entry
//   Given slots 0 and 1 pushed
//   When the front is asked for, and again after one pop
//   Then it is 0, and then 1
TEST(Ring, FrontIsOldest) {
    // Given
    glcb::Ring<4> ring;
    (void)ring.push();
    (void)ring.push();
    // When
    const uint32_t first = ring.front();
    ring.pop();
    const uint32_t second = ring.front();
    // Then
    EXPECT_EQ(first, 0u);
    EXPECT_EQ(second, 1u);
}

// Scenario: a popped slot is reused
//   Given a full ring
//   When the oldest entry is popped and one is pushed
//   Then the new entry gets slot 0 and the ring is full again
TEST(Ring, SlotsWrapAround) {
    // Given
    glcb::Ring<4> ring;
    for (int i = 0; i < 4; ++i) (void)ring.push();
    // When
    ring.pop();
    const bool fullAfterPop = ring.full();
    const uint32_t slot = ring.push();
    // Then
    EXPECT_FALSE(fullAfterPop);
    EXPECT_EQ(slot, 0u);
    EXPECT_TRUE(ring.full());
    EXPECT_EQ(ring.front(), 1u);
}

// Scenario: popping everything empties it
//   Given two pushed entries
//   When both are popped
//   Then the ring is empty
TEST(Ring, PopToEmpty) {
    // Given
    glcb::Ring<4> ring;
    (void)ring.push();
    (void)ring.push();
    // When
    ring.pop();
    ring.pop();
    // Then
    EXPECT_TRUE(ring.empty());
}

}  // namespace
