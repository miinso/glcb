// Unit: glcb::fnv1a and glcb::Hasher, the hashing behind cache keys.
#include "glcb/hash.h"

#include <gtest/gtest.h>

namespace {

// Scenario: the hash matches the published FNV-1a 64-bit vectors
//   Given the empty string and the string "a"
//   When each is hashed
//   Then "" hashes to the offset basis and "a" to 0xaf63dc4c8601ec8c
TEST(Fnv1a, MatchesReferenceVectors) {
    // Given / When / Then
    EXPECT_EQ(glcb::fnv1a(""), 0xcbf29ce484222325ull);
    EXPECT_EQ(glcb::fnv1a("a"), 0xaf63dc4c8601ec8cull);
}

// Scenario: one changed character changes the hash
//   Given two lines of source that differ in one digit
//   When both are hashed
//   Then the hashes differ
TEST(Fnv1a, DistinguishesNearbyStrings) {
    // Given / When / Then
    EXPECT_NE(glcb::fnv1a("s.vel *= 0.5;"), glcb::fnv1a("s.vel *= 0.6;"));
}

// Scenario: a hasher that was fed nothing
//   Given a new hasher
//   When its value is read before anything is fed
//   Then its value is the FNV offset basis
TEST(Hasher, StartsAtTheOffsetBasis) {
    // Given / When / Then
    EXPECT_EQ(glcb::Hasher().value(), 0xcbf29ce484222325ull);
}

// Scenario: raw bytes hash like the one-shot function
//   Given a new hasher
//   When the bytes of "abc" are fed in two pieces
//   Then the value equals fnv1a("abc")
TEST(Hasher, BytesAreStreamed) {
    // Given
    glcb::Hasher h;
    // When
    h.bytes("ab", 2).bytes("c", 1);
    // Then
    EXPECT_EQ(h.value(), glcb::fnv1a("abc"));
}

// Scenario: where one string ends and the next begins is part of the hash
//   Given the same characters split as ("ab", "c") and as ("a", "bc")
//   When each split is fed to a hasher of its own, string by string
//   Then the two values differ
TEST(Hasher, TextFieldsDoNotRunTogether) {
    // Given
    glcb::Hasher x, y;
    // When
    x.text("ab").text("c");
    y.text("a").text("bc");
    // Then
    EXPECT_NE(x.value(), y.value());
}

// Scenario: an empty string still counts as a field
//   Given the string "a" with an empty string before it, and with one after it
//   When each pair is fed to a hasher of its own, string by string
//   Then ("", "a") and ("a", "") differ
TEST(Hasher, EmptyTextIsStillAField) {
    // Given
    glcb::Hasher x, y;
    // When
    x.text("").text("a");
    y.text("a").text("");
    // Then
    EXPECT_NE(x.value(), y.value());
}

// Scenario: integers feed the hash
//   Given two new hashers
//   When one is fed the integer 1 and the other the integer 2
//   Then u32(1) and u32(2) give different values
TEST(Hasher, IntegersChangeTheValue) {
    // Given / When / Then
    EXPECT_NE(glcb::Hasher().u32(1).value(), glcb::Hasher().u32(2).value());
}

}  // namespace
