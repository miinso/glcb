// Unit: glcb::Cached<T>, one slot of the redundant-state filter.
#include "glcb/cached.h"

#include <gtest/gtest.h>

#include <array>

namespace {

// Scenario: nothing is known about GL state at start
//   Given a fresh slot
//   When it is set to 0, the default of its type
//   Then setting any value, even T's default, reports a change
TEST(Cached, UnknownAcceptsEvenTheDefaultValue) {
    // Given
    glcb::Cached<unsigned> slot;
    EXPECT_FALSE(slot.known());
    // When
    const bool changed = slot.set(0);
    // Then
    EXPECT_TRUE(changed);
    EXPECT_TRUE(slot.known());
}

// Scenario: setting the same value again is filtered
//   Given a slot holding 5
//   When 5 is set again
//   Then set(5) reports no change
TEST(Cached, SameValueIsFiltered) {
    // Given
    glcb::Cached<unsigned> slot;
    slot.set(5);
    // When
    const bool changed = slot.set(5);
    // Then
    EXPECT_FALSE(changed);
}

// Scenario: a different value replaces the old one
//   Given a slot holding 5
//   When 6 is set
//   Then set(6) reports a change and the slot holds 6
TEST(Cached, DifferentValueUpdates) {
    // Given
    glcb::Cached<unsigned> slot;
    slot.set(5);
    // When
    const bool changed = slot.set(6);
    // Then
    EXPECT_TRUE(changed);
    EXPECT_EQ(slot.value(), 6u);
    EXPECT_TRUE(slot.is(6));
    EXPECT_FALSE(slot.is(5));
}

// Scenario: is() never matches an unknown slot
//   Given a fresh slot
//   When it is asked whether it holds 0, the default of its type
//   Then is(0) is false
TEST(Cached, UnknownMatchesNothing) {
    // Given
    glcb::Cached<unsigned> slot;
    // When
    const bool matches = slot.is(0);
    // Then
    EXPECT_FALSE(matches);
}

// Scenario: reset forgets the value
//   Given a slot holding 5
//   When it is reset
//   Then set(5) reports a change again
TEST(Cached, ResetForgets) {
    // Given
    glcb::Cached<unsigned> slot;
    slot.set(5);
    // When
    slot.reset();
    // Then
    EXPECT_FALSE(slot.known());
    EXPECT_TRUE(slot.set(5));
}

// Scenario: compound state compares as a whole
//   Given a slot holding the viewport {0, 0, 64, 64}
//   When the same rectangle is set again, and then one a unit wider
//   Then the same rectangle is filtered and one differing in width is not
TEST(Cached, ComparesCompoundValues) {
    // Given
    glcb::Cached<std::array<int, 4>> viewport;
    viewport.set({0, 0, 64, 64});
    // When
    const bool same = viewport.set({0, 0, 64, 64});
    const bool wider = viewport.set({0, 0, 65, 64});
    // Then
    EXPECT_FALSE(same);
    EXPECT_TRUE(wider);
}

}  // namespace
