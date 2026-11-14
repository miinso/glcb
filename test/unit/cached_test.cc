// Unit: glcb::Cached<T>, one slot of the redundant-state filter.
#include "glcb/cached.h"

#include <gtest/gtest.h>

#include <array>

namespace {

// Scenario: nothing is known about GL state at start
//   Given a fresh slot
//   Then setting any value, even T's default, reports a change
TEST(Cached, UnknownAcceptsEvenTheDefaultValue) {
    glcb::Cached<unsigned> slot;
    EXPECT_FALSE(slot.known());
    EXPECT_TRUE(slot.set(0));
    EXPECT_TRUE(slot.known());
}

// Scenario: setting the same value again is filtered
//   Given a slot holding 5
//   Then set(5) reports no change
TEST(Cached, SameValueIsFiltered) {
    glcb::Cached<unsigned> slot;
    slot.set(5);
    EXPECT_FALSE(slot.set(5));
}

// Scenario: a different value replaces the old one
//   Given a slot holding 5
//   Then set(6) reports a change and the slot holds 6
TEST(Cached, DifferentValueUpdates) {
    glcb::Cached<unsigned> slot;
    slot.set(5);
    EXPECT_TRUE(slot.set(6));
    EXPECT_EQ(slot.value(), 6u);
    EXPECT_TRUE(slot.is(6));
    EXPECT_FALSE(slot.is(5));
}

// Scenario: is() never matches an unknown slot
//   Given a fresh slot
//   Then is(0) is false
TEST(Cached, UnknownMatchesNothing) {
    glcb::Cached<unsigned> slot;
    EXPECT_FALSE(slot.is(0));
}

// Scenario: reset forgets the value
//   Given a slot holding 5
//   When it is reset
//   Then set(5) reports a change again
TEST(Cached, ResetForgets) {
    glcb::Cached<unsigned> slot;
    slot.set(5);
    slot.reset();
    EXPECT_FALSE(slot.known());
    EXPECT_TRUE(slot.set(5));
}

// Scenario: compound state compares as a whole
//   Given a slot holding the viewport {0, 0, 64, 64}
//   Then the same rectangle is filtered and one differing in width is not
TEST(Cached, ComparesCompoundValues) {
    glcb::Cached<std::array<int, 4>> viewport;
    viewport.set({0, 0, 64, 64});
    EXPECT_FALSE(viewport.set({0, 0, 64, 64}));
    EXPECT_TRUE(viewport.set({0, 0, 65, 64}));
}

}  // namespace
