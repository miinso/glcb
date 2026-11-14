// Unit: glcb::fnv1a and glcb::Hasher, the hashing behind cache keys.
#include "glcb/hash.h"

#include <gtest/gtest.h>

namespace {

// Scenario: the hash matches the published FNV-1a 64-bit vectors
//   Then "" hashes to the offset basis and "a" to 0xaf63dc4c8601ec8c
TEST(Fnv1a, MatchesReferenceVectors) {
    EXPECT_EQ(glcb::fnv1a(""), 0xcbf29ce484222325ull);
    EXPECT_EQ(glcb::fnv1a("a"), 0xaf63dc4c8601ec8cull);
}

// Scenario: one changed character changes the hash
TEST(Fnv1a, DistinguishesNearbyStrings) {
    EXPECT_NE(glcb::fnv1a("s.vel *= 0.5;"), glcb::fnv1a("s.vel *= 0.6;"));
}

// Scenario: a hasher that was fed nothing
//   Then its value is the FNV offset basis
TEST(Hasher, StartsAtTheOffsetBasis) {
    EXPECT_EQ(glcb::Hasher().value(), 0xcbf29ce484222325ull);
}

// Scenario: raw bytes hash like the one-shot function
//   When the bytes of "abc" are fed in two pieces
//   Then the value equals fnv1a("abc")
TEST(Hasher, BytesAreStreamed) {
    glcb::Hasher h;
    h.bytes("ab", 2).bytes("c", 1);
    EXPECT_EQ(h.value(), glcb::fnv1a("abc"));
}

// Scenario: where one string ends and the next begins is part of the hash
//   Given the same characters split as ("ab", "c") and as ("a", "bc")
//   Then the two values differ
TEST(Hasher, TextFieldsDoNotRunTogether) {
    glcb::Hasher x, y;
    x.text("ab").text("c");
    y.text("a").text("bc");
    EXPECT_NE(x.value(), y.value());
}

// Scenario: an empty string still counts as a field
//   Then ("", "a") and ("a", "") differ
TEST(Hasher, EmptyTextIsStillAField) {
    glcb::Hasher x, y;
    x.text("").text("a");
    y.text("a").text("");
    EXPECT_NE(x.value(), y.value());
}

// Scenario: integers feed the hash
//   Then u32(1) and u32(2) give different values
TEST(Hasher, IntegersChangeTheValue) {
    EXPECT_NE(glcb::Hasher().u32(1).value(), glcb::Hasher().u32(2).value());
}

}  // namespace
