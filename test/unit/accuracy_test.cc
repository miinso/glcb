// Unit: bench/accuracy.h, how far what a GPU computed is from what the CPU expects
#include "bench/accuracy.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using bench::Accuracy;
using bench::compare;
using bench::mulAdd;
using bench::ulps;

// Scenario: a value is no distance from itself
//   Given 1.5
//   When its distance to 1.5 is asked for
//   Then it is 0 ulps
TEST(Ulps, AValueIsNoDistanceFromItself) {
    // Given
    const float value = 1.5f;
    // When
    const uint32_t distance = ulps(value, value);
    // Then
    EXPECT_EQ(distance, 0u);
}

// Scenario: the next float is one ulp away, in either direction and at any size
//   Given 1, a million and the smallest normal float, each with the float after it
//   When the distances are asked for, both ways round
//   Then each is 1 ulp
TEST(Ulps, TheNextFloatIsOneUlpAway) {
    // Given
    const float values[] = {1.0f, 1.0e6f, std::numeric_limits<float>::min()};
    for (const float value : values) {
        const float next = std::nextafter(value, std::numeric_limits<float>::infinity());
        // When
        const uint32_t up = ulps(value, next), down = ulps(next, value);
        // Then
        EXPECT_EQ(up, 1u) << value;
        EXPECT_EQ(down, 1u) << value;
    }
}

// Scenario: the two zeros are one value
//   Given plus zero and minus zero
//   When their distance is asked for
//   Then it is 0 ulps
TEST(Ulps, TheTwoZerosAreOneValue) {
    // Given
    const float plus = 0.0f, minus = -0.0f;
    // When
    const uint32_t distance = ulps(plus, minus);
    // Then
    EXPECT_EQ(distance, 0u);
}

// Scenario: a distance is counted across zero
//   Given the smallest float above zero and the smallest below it
//   When their distance is asked for
//   Then it is 2 ulps: zero lies between them
//   And the negative of a value is as far from it as twice its distance to zero
TEST(Ulps, ADistanceIsCountedAcrossZero) {
    // Given
    const float above = std::numeric_limits<float>::denorm_min(), below = -above;
    // When
    const uint32_t tiny = ulps(above, below);
    const uint32_t mirrored = ulps(-2.5f, 2.5f);
    // Then
    EXPECT_EQ(tiny, 2u);
    EXPECT_EQ(mirrored, 2u * ulps(0.0f, 2.5f));
}

// Scenario: infinity is the float after the largest one
//   Given the largest finite float and infinity
//   When their distance is asked for
//   Then it is 1 ulp
//   And minus infinity to plus infinity is still a distance that can be told
TEST(Ulps, InfinityIsTheFloatAfterTheLargest) {
    // Given
    const float largest = std::numeric_limits<float>::max(), infinity = std::numeric_limits<float>::infinity();
    // When
    const uint32_t step = ulps(largest, infinity);
    const uint32_t whole = ulps(-infinity, infinity);
    // Then
    EXPECT_EQ(step, 1u);
    EXPECT_EQ(whole, 2u * 0x7f800000u);
}

// Scenario: a NaN is as far as can be from any number, and no distance from a NaN
//   Given a NaN and the number 1
//   When the distances are asked for
//   Then NaN to 1 and 1 to NaN are the largest distance there is
//   And NaN to NaN is 0: where a NaN was expected, a NaN is right
TEST(Ulps, ANanIsFarFromAnyNumberAndNoDistanceFromANan) {
    // Given
    const float nan = std::numeric_limits<float>::quiet_NaN(), one = 1.0f;
    // When
    const uint32_t gotNan = ulps(nan, one), wantedNan = ulps(one, nan), both = ulps(nan, -nan);
    // Then
    EXPECT_EQ(gotNan, std::numeric_limits<uint32_t>::max());
    EXPECT_EQ(wantedNan, std::numeric_limits<uint32_t>::max());
    EXPECT_EQ(both, 0u);
}

// Scenario: floats are compared element by element against what is allowed
//   Given five expected floats, and results that are exact, one ulp off, exact, three ulps off and two ulps off
//   When they are compared with 2 ulps allowed
//   Then five were compared, three are off, one is wrong
//   And the worst is 3 ulps, at element 3
TEST(Compare, FloatsAreComparedElementByElementAgainstWhatIsAllowed) {
    // Given
    const auto after = [](float v, int steps) {
        for (int i = 0; i < steps; ++i) v = std::nextafter(v, std::numeric_limits<float>::infinity());
        return v;
    };
    const std::vector<float> want = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    const std::vector<float> got = {1.0f, after(2.0f, 1), 3.0f, after(4.0f, 3), after(5.0f, 2)};
    // When
    const Accuracy a = compare(got.data(), want.data(), want.size(), 2);
    // Then
    EXPECT_EQ(a.count, 5u);
    EXPECT_EQ(a.off, 3u);
    EXPECT_EQ(a.wrong, 1u);
    EXPECT_EQ(a.worst, 3u);
    EXPECT_EQ(a.at, 3u);
    EXPECT_FALSE(a.ok());
}

// Scenario: the first of two equally bad elements is the one reported
//   Given results that are one ulp off at elements 1 and 2
//   When they are compared with 1 ulp allowed
//   Then nothing is wrong, two are off, and the worst is 1 ulp at element 1
TEST(Compare, TheFirstOfTwoEquallyBadElementsIsReported) {
    // Given
    const float next = std::nextafter(8.0f, 9.0f);
    const std::vector<float> want = {8.0f, 8.0f, 8.0f};
    const std::vector<float> got = {8.0f, next, next};
    // When
    const Accuracy a = compare(got.data(), want.data(), want.size(), 1);
    // Then
    EXPECT_TRUE(a.ok());
    EXPECT_EQ(a.off, 2u);
    EXPECT_EQ(a.wrong, 0u);
    EXPECT_EQ(a.worst, 1u);
    EXPECT_EQ(a.at, 1u);
}

// Scenario: nothing compared is nothing wrong
//   Given no elements
//   When they are compared
//   Then the comparison is fine, with 0 compared and a worst of 0
TEST(Compare, NothingComparedIsNothingWrong) {
    // Given
    const float* none = nullptr;
    // When
    const Accuracy a = compare(none, none, 0, 0);
    // Then
    EXPECT_TRUE(a.ok());
    EXPECT_EQ(a.count, 0u);
    EXPECT_EQ(a.worst, 0u);
}

// Scenario: integers are right only when they are the same
//   Given four expected integers and results that differ by one at elements 1 and 3
//   When they are compared
//   Then four were compared, two are off and both are wrong
//   And the first of them, element 1, is the one reported
TEST(Compare, IntegersAreRightOnlyWhenTheyAreTheSame) {
    // Given
    const std::vector<uint32_t> want = {7, 8, 9, 0xffffffffu};
    const std::vector<uint32_t> got = {7, 9, 9, 0xfffffffeu};
    // When
    const Accuracy a = compare(got.data(), want.data(), want.size());
    // Then
    EXPECT_EQ(a.count, 4u);
    EXPECT_EQ(a.off, 2u);
    EXPECT_EQ(a.wrong, 2u);
    EXPECT_EQ(a.at, 1u);
    EXPECT_FALSE(a.ok());
}

// Scenario: integers that are all the same are fine
//   Given three integers and the same three as results
//   When they are compared
//   Then the comparison is fine and nothing is off
TEST(Compare, IntegersThatAreAllTheSameAreFine) {
    // Given
    const std::vector<uint32_t> want = {1, 2, 3};
    // When
    const Accuracy a = compare(want.data(), want.data(), want.size());
    // Then
    EXPECT_TRUE(a.ok());
    EXPECT_EQ(a.count, 3u);
    EXPECT_EQ(a.off, 0u);
}

// Scenario: the reference for x * a + b rounds the product and then the sum
//   Given a thousand values of x, with a = 0.999 and b = 0.25
//   When the reference is computed for each
//   Then it is the float the product rounds to, plus b, rounded again
//   And for some x that is not what one rounding of the exact result gives:
//     the reference does not depend on the compiler fusing the two
TEST(MulAdd, TheReferenceRoundsTheProductAndThenTheSum) {
    // Given
    const float a = 0.999f, b = 0.25f;
    size_t unlikeFused = 0;
    for (int i = 0; i < 1000; ++i) {
        const float x = 0.37f * float(i) + 1.0f;
        // When
        const float reference = mulAdd(x, a, b);
        // Then
        volatile float product = x * a;
        volatile float sum = product + b;
        EXPECT_EQ(reference, sum) << x;
        if (reference != std::fma(x, a, b)) ++unlikeFused;
    }
    EXPECT_GT(unlikeFused, 0u);
}

}  // namespace
