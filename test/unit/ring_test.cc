// Unit: glcb::Ring<N>, slot bookkeeping for in-flight GPU queries.
#include "glcb/ring.h"

#include <gtest/gtest.h>

namespace {

// Scenario: a new ring
//   Then it is empty, not full, and holds 0
TEST(Ring, StartsEmpty) {
    glcb::Ring<4> ring;
    EXPECT_TRUE(ring.empty());
    EXPECT_FALSE(ring.full());
    EXPECT_EQ(ring.size(), 0u);
}

// Scenario: pushes hand out consecutive slots
//   When four entries are pushed
//   Then they get slots 0, 1, 2, 3 and the ring is full
TEST(Ring, PushHandsOutConsecutiveSlots) {
    glcb::Ring<4> ring;
    for (uint32_t i = 0; i < 4; ++i) EXPECT_EQ(ring.push(), i);
    EXPECT_TRUE(ring.full());
    EXPECT_EQ(ring.size(), 4u);
}

// Scenario: the front is the oldest entry
//   Given slots 0 and 1 pushed
//   Then front is 0, and after one pop front is 1
TEST(Ring, FrontIsOldest) {
    glcb::Ring<4> ring;
    (void)ring.push();
    (void)ring.push();
    EXPECT_EQ(ring.front(), 0u);
    ring.pop();
    EXPECT_EQ(ring.front(), 1u);
}

// Scenario: a popped slot is reused
//   Given a full ring
//   When the oldest entry is popped and one is pushed
//   Then the new entry gets slot 0 and the ring is full again
TEST(Ring, SlotsWrapAround) {
    glcb::Ring<4> ring;
    for (int i = 0; i < 4; ++i) (void)ring.push();
    ring.pop();
    EXPECT_FALSE(ring.full());
    EXPECT_EQ(ring.push(), 0u);
    EXPECT_TRUE(ring.full());
    EXPECT_EQ(ring.front(), 1u);
}

// Scenario: popping everything empties it
//   Given two pushed entries
//   When both are popped
//   Then the ring is empty
TEST(Ring, PopToEmpty) {
    glcb::Ring<4> ring;
    (void)ring.push();
    (void)ring.push();
    ring.pop();
    ring.pop();
    EXPECT_TRUE(ring.empty());
}

}  // namespace
