// Unit: bench/rounding.h, telling which of two ways of rounding a device
// took for an operation, element by element
#include "bench/rounding.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

using bench::Choice;
using bench::choose;

Choice chosen(const std::vector<float>& got, const std::vector<float>& first, const std::vector<float>& second) {
    return choose(got.data(), first.data(), second.data(), got.size());
}

// Scenario: an element is counted for the candidate whose bits it has
//   Given four results, and two candidates that differ in the second and third element
//   When the results are told apart, the second being the first candidate's and the third the second's
//   Then two elements could tell, one is the first candidate's and one the second's, and none is neither
TEST(Choose, AnElementIsCountedForTheCandidateWhoseBitsItHas) {
    // Given
    const std::vector<float> got = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> first = {1.0f, 2.0f, 9.0f, 4.0f}, second = {1.0f, 5.0f, 3.0f, 4.0f};
    // When
    const Choice c = chosen(got, first, second);
    // Then
    EXPECT_EQ(c.count, 4u);
    EXPECT_EQ(c.open, 2u);
    EXPECT_EQ(c.first, 1u);
    EXPECT_EQ(c.second, 1u);
    EXPECT_EQ(c.neither, 0u);
    EXPECT_EQ(c.worst, 0u);
}

// Scenario: where the candidates agree an element tells nothing
//   Given results that are both candidates', which are the same everywhere
//   When they are told apart
//   Then no element could tell, and none is counted for either or for neither
TEST(Choose, WhereTheCandidatesAgreeAnElementTellsNothing) {
    // Given
    const std::vector<float> same = {0.5f, -0.25f, 0.0f};
    // When
    const Choice c = chosen(same, same, same);
    // Then
    EXPECT_EQ(c.count, 3u);
    EXPECT_EQ(c.open, 0u);
    EXPECT_EQ(c.first + c.second + c.neither, 0u);
}

// Scenario: an element that is neither candidate is measured from the first
//   Given results whose first element is 3 floats above both candidates, which agree there,
//     and whose third is 5 floats below the first candidate where the second is far off
//   When they are told apart
//   Then two elements are neither, the worst 5 ulps from the first candidate, at the third element
//   And the element that could tell and was neither is not counted for a candidate
TEST(Choose, AnElementThatIsNeitherIsMeasuredFromTheFirst) {
    // Given
    float above = 1.0f, below = 2.0f;
    for (int i = 0; i < 3; ++i) above = std::nextafter(above, 2.0f);
    for (int i = 0; i < 5; ++i) below = std::nextafter(below, 0.0f);
    const std::vector<float> got = {above, 7.0f, below};
    const std::vector<float> first = {1.0f, 7.0f, 2.0f}, second = {1.0f, 7.0f, 64.0f};
    // When
    const Choice c = chosen(got, first, second);
    // Then
    EXPECT_EQ(c.open, 1u);
    EXPECT_EQ(c.first, 0u);
    EXPECT_EQ(c.second, 0u);
    EXPECT_EQ(c.neither, 2u);
    EXPECT_EQ(c.worst, 5u);
    EXPECT_EQ(c.at, 2u);
}

// Scenario: of two elements as far off, the first is the one reported
//   Given two results that are each 2 floats from the candidates
//   When they are told apart
//   Then the worst is 2 ulps, at the first of them
TEST(Choose, OfTwoElementsAsFarOffTheFirstIsReported) {
    // Given
    const float off = std::nextafter(std::nextafter(1.0f, 2.0f), 2.0f);
    const std::vector<float> got = {1.0f, off, off}, both = {1.0f, 1.0f, 1.0f};
    // When
    const Choice c = chosen(got, both, both);
    // Then
    EXPECT_EQ(c.neither, 2u);
    EXPECT_EQ(c.worst, 2u);
    EXPECT_EQ(c.at, 1u);
}

// Scenario: the two zeros are one value, and a NaN is a NaN
//   Given a result of minus zero where the first candidate is zero, and a NaN where the second is one
//   When they are told apart
//   Then the first element is the first candidate's and the second the second's
TEST(Choose, TheTwoZerosAreOneValueAndANaNIsANaN) {
    // Given
    const float nan = std::nanf("");
    const std::vector<float> got = {-0.0f, nan}, first = {0.0f, 1.0f}, second = {1.0f, nan};
    // When
    const Choice c = chosen(got, first, second);
    // Then
    EXPECT_EQ(c.open, 2u);
    EXPECT_EQ(c.first, 1u);
    EXPECT_EQ(c.second, 1u);
    EXPECT_EQ(c.neither, 0u);
}

// Scenario: nothing compared has told nothing
//   Given no elements
//   When they are told apart
//   Then every count is zero
TEST(Choose, NothingComparedHasToldNothing) {
    // Given / When
    const Choice c = choose(nullptr, nullptr, nullptr, 0);
    // Then
    EXPECT_EQ(c.count + c.open + c.first + c.second + c.neither, 0u);
}

// Scenario: what was chosen is said in one line
//   Given a choice over 8 elements of which 5 could tell, 4 the first candidate's and 1 the second's
//   When it is said of "x + alpha p", the candidates being "rounded" and "fused"
//   Then the line names the operation, both counts by their candidate, and how many could tell
TEST(Said, WhatWasChosenIsSaidInOneLine) {
    // Given
    Choice c;
    c.count = 8;
    c.open = 5;
    c.first = 4;
    c.second = 1;
    // When
    const std::string line = bench::said("x + alpha p", c, "rounded", "fused");
    // Then
    EXPECT_EQ(line, "x + alpha p: 4 rounded, 1 fused of the 5 of 8 that can tell");
}

// Scenario: elements that are neither are said with how far the worst is
//   Given a choice over 8 elements where 2 are neither candidate, the worst 3 ulps off at element 6
//   When it is said
//   Then the line ends with how many are neither, the distance, the candidate it is measured from and the place
TEST(Said, ElementsThatAreNeitherAreSaidWithHowFarTheWorstIs) {
    // Given
    Choice c;
    c.count = 8;
    c.open = 5;
    c.first = 3;
    c.neither = 2;
    c.worst = 3;
    c.at = 6;
    // When
    const std::string line = bench::said("a / b", c, "rounded", "by the reciprocal");
    // Then
    EXPECT_EQ(line, "a / b: 3 rounded, 0 by the reciprocal of the 5 of 8 that can tell; 2 are neither, "
                    "the worst 3 ulps from rounded at 6");
}

// Scenario: a quotient taken by the reciprocal is often not the rounded quotient
//   Given 65536 pairs of numbers in no pattern, the divisor between a half and one and a half
//   When each quotient is taken as a times the rounded 1 / b
//   Then more than a tenth of them are not the rounded quotient, and none is more than 2 ulps from it
//   And by a power of two it is the rounded quotient always: 1 / b is exact there
TEST(Reciprocal, AQuotientByTheReciprocalIsOftenNotTheRoundedOne) {
    // Given
    uint32_t s = 2463534242u;
    const auto next = [&s] {
        s ^= s << 13, s ^= s >> 17, s ^= s << 5;
        return float(s >> 8) / 16777216.0f;
    };
    // When
    size_t differ = 0;
    uint32_t worst = 0;
    for (int i = 0; i < 65536; ++i) {
        const float a = next() - 0.5f, b = next() + 0.5f;
        const uint32_t apart = bench::ulps(bench::quotientByReciprocal(a, b), a / b);
        differ += apart != 0;
        worst = apart > worst ? apart : worst;
        EXPECT_EQ(bench::quotientByReciprocal(a, 0.25f), a / 0.25f);
    }
    // Then
    EXPECT_GT(differ, 6553u);
    EXPECT_LE(worst, 2u);
    EXPECT_GT(worst, 0u);
}

}  // namespace
