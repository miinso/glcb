// Unit: bench/story.h, what a benchmark story leaves in its two arrays
#include "bench/story.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

using bench::expected;
using bench::Expected;
using bench::Story;

// Scenario: a story is named after its kernel and where its arrays live
//   Given the four stories
//   When their names are asked for
//   Then they are step or gather, then feedback or grid
TEST(Story, IsNamedAfterItsKernelAndWhereItsArraysLive) {
    // Given
    const Story stepBuffers{false, false}, stepTextures{true, false};
    const Story gatherBuffers{false, true}, gatherTextures{true, true};
    // When / Then
    EXPECT_EQ(bench::name(stepBuffers), "step/feedback");
    EXPECT_EQ(bench::name(stepTextures), "step/grid");
    EXPECT_EQ(bench::name(gatherBuffers), "gather/feedback");
    EXPECT_EQ(bench::name(gatherTextures), "gather/grid");
}

// Scenario: stepping adds one to every element each step
//   Given the step story over 4 elements, which start at 7, 8, 9, 10
//   When what 2 steps leave is asked for
//   Then the array written last holds 9, 10, 11, 12
//   And the other, written one step earlier, holds 8, 9, 10, 11
TEST(Story, SteppingAddsOneToEveryElementEachStep) {
    // Given
    const Story story{false, false};
    // When
    const Expected e = expected(story, 4, 2);
    // Then
    EXPECT_EQ(e.a, (std::vector<uint32_t>{9, 10, 11, 12}));
    EXPECT_EQ(e.b, (std::vector<uint32_t>{8, 9, 10, 11}));
}

// Scenario: gathering turns the array round each step
//   Given the gather story over 4 elements, which start at 7, 8, 9, 10
//   When what 2 steps leave is asked for
//   Then the array written last is the right way round again: 9, 10, 11, 12
//   And the other, written one step earlier, is back to front: 11, 10, 9, 8
TEST(Story, GatheringTurnsTheArrayRoundEachStep) {
    // Given
    const Story story{false, true};
    // When
    const Expected e = expected(story, 4, 2);
    // Then
    EXPECT_EQ(e.a, (std::vector<uint32_t>{9, 10, 11, 12}));
    EXPECT_EQ(e.b, (std::vector<uint32_t>{11, 10, 9, 8}));
}

// Scenario: where the arrays live does not change what they hold
//   Given the gather story over buffers and the same over textures
//   When what 6 steps over 5 elements leave is asked for of each
//   Then both expect the same two arrays
TEST(Story, WhereTheArraysLiveDoesNotChangeWhatTheyHold) {
    // Given
    const Story buffers{false, true}, textures{true, true};
    // When
    const Expected inBuffers = expected(buffers, 5, 6), inTextures = expected(textures, 5, 6);
    // Then
    EXPECT_EQ(inBuffers.a, inTextures.a);
    EXPECT_EQ(inBuffers.b, inTextures.b);
    EXPECT_EQ(inBuffers.a, (std::vector<uint32_t>{13, 14, 15, 16, 17}));
}

// Scenario: the count wraps the way a uint in a shader does
//   Given the step story over 2 elements
//   When what 2 to the 32nd plus 2 steps leave is asked for
//   Then it is what 2 steps leave
TEST(Story, TheCountWrapsTheWayAUintInAShaderDoes) {
    // Given
    const Story story{false, false};
    const uint64_t steps = (uint64_t(1) << 32) + 2;
    // When
    const Expected wrapped = expected(story, 2, steps), plain = expected(story, 2, 2);
    // Then
    EXPECT_EQ(wrapped.a, plain.a);
    EXPECT_EQ(wrapped.b, plain.b);
}

// Scenario: arrays that hold what the story leaves are not wrong
//   Given the gather story over 4 elements and the two arrays 2 steps leave
//   When they are judged
//   Then nothing is said
TEST(Story, ArraysThatHoldWhatTheStoryLeavesAreNotWrong) {
    // Given
    const Story story{false, true};
    const Expected e = expected(story, 4, 2);
    // When
    const std::string said = bench::wrong(story, 4, 2, e.a, e.b);
    // Then
    EXPECT_EQ(said, "");
}

// Scenario: one element computed wrongly in the middle of an array is found
//   Given the step story over 6 elements after 2 steps, with elements 3 and 4 of the array written last one too high
//   When the arrays are judged
//   Then it says that 2 of 6 elements of a are wrong, and the first with what it holds and what it should
TEST(Story, OneElementWrongInTheMiddleOfAnArrayIsFound) {
    // Given
    const Story story{false, false};
    Expected e = expected(story, 6, 2);
    ++e.a[3];
    ++e.a[4];
    // When
    const std::string said = bench::wrong(story, 6, 2, e.a, e.b);
    // Then
    EXPECT_EQ(said, "after 2 steps 2 of 6 elements of a are wrong, the first at 3: 13, not 12");
}

// Scenario: an array that is right says nothing for the one written before it
//   Given the gather story over 4 elements after 2 steps, where the array written last is right
//     and the one before it is the right way round, as a gather that did not turn it would leave it
//   When the arrays are judged
//   Then it says that elements of b are wrong, the first at 0
TEST(Story, TheArrayWrittenOneStepEarlierIsJudgedToo) {
    // Given
    const Story story{false, true};
    const Expected e = expected(story, 4, 2);
    const std::vector<uint32_t> unturned = {8, 9, 10, 11};
    // When
    const std::string said = bench::wrong(story, 4, 2, e.a, unturned);
    // Then
    EXPECT_EQ(said, "after 2 steps 4 of 4 elements of b are wrong, the first at 0: 8, not 11");
}

// Scenario: an array that was only read in part is wrong
//   Given the step story over 4 elements after 2 steps, and an array of 3 elements read for the one written last
//   When the arrays are judged
//   Then it says how many elements a holds and how many it should
TEST(Story, AnArrayOfAnotherSizeIsWrong) {
    // Given
    const Story story{false, false};
    const Expected e = expected(story, 4, 2);
    const std::vector<uint32_t> shorter = {9, 10, 11};
    // When
    const std::string said = bench::wrong(story, 4, 2, shorter, e.b);
    // Then
    EXPECT_EQ(said, "a holds 3 elements, not 4");
}

// Scenario: the float story is named blend
//   Given the float story over buffers and over textures
//   When their names are asked for
//   Then they are blend/feedback and blend/grid
TEST(Blend, IsNamedBlend) {
    // Given
    Story buffers{}, textures{};
    buffers.floats = textures.floats = true;
    textures.grid = true;
    // When / Then
    EXPECT_EQ(bench::name(buffers), "blend/feedback");
    EXPECT_EQ(bench::name(textures), "blend/grid");
}

// Scenario: every element starts between 1 and 2, and neighbours start apart
//   Given the elements 0, 1, 4092 and 4093
//   When what they start at is asked for
//   Then element 0 starts at 1, element 1 at 1 and a 4096th, element 4092 just below 2
//   And element 4093 starts at 1 again
TEST(Blend, EveryElementStartsBetweenOneAndTwo) {
    // Given / When
    const float first = bench::blendStart(0), second = bench::blendStart(1);
    const float last = bench::blendStart(4092), again = bench::blendStart(4093);
    // Then
    EXPECT_EQ(first, 1.0f);
    EXPECT_EQ(second, 1.0f + 1.0f / 4096.0f);
    EXPECT_EQ(last, 1.0f + 4092.0f / 4096.0f);
    EXPECT_LT(last, 2.0f);
    EXPECT_EQ(again, 1.0f);
}

// Scenario: what a step adds to an element is its own, never negative, and exact
//   Given the elements 0, 1, 1020 and 1021
//   When what a step adds to each is asked for
//   Then element 0 gets nothing, element 1 two to the minus 21, element 1020 a thousand and twenty times that
//   And element 1021 gets nothing again
TEST(Blend, WhatAStepAddsIsTheElementsOwnAndExact) {
    // Given
    const float unit = 1.0f / 2097152.0f;
    // When / Then
    EXPECT_EQ(bench::blendShare(0), 0.0f);
    EXPECT_EQ(bench::blendShare(1), unit);
    EXPECT_EQ(bench::blendShare(1020), 1020.0f * unit);
    EXPECT_EQ(bench::blendShare(1021), 0.0f);
}

// Scenario: a step keeps 0.999 of an element and adds its share, each rounded
//   Given element 7 holding 1.25
//   When one step is taken on the CPU
//   Then it holds the float 1.25 * 0.999 rounds to, plus its share, rounded again
TEST(Blend, AStepKeepsMostOfAnElementAndAddsItsShare) {
    // Given
    const float x = 1.25f;
    // When
    const float stepped = bench::blendStep(x, 7);
    // Then
    volatile float kept = x * 0.999f;
    volatile float sum = kept + bench::blendShare(7);
    EXPECT_EQ(stepped, sum);
}

// Scenario: the array after some steps is every element stepped that often from its start
//   Given 5 elements
//   When what 0 steps and what 3 steps leave is asked for
//   Then 0 steps leave every element at its start
//   And 3 steps leave element i where three steps take it from its start
TEST(Blend, TheArrayIsEveryElementSteppedFromItsStart) {
    // Given
    const uint32_t n = 5;
    // When
    const std::vector<float> start = bench::blend(n, 0), after = bench::blend(n, 3);
    // Then
    ASSERT_EQ(start.size(), n);
    ASSERT_EQ(after.size(), n);
    for (uint32_t i = 0; i < n; ++i) {
        EXPECT_EQ(start[i], bench::blendStart(i)) << i;
        const float once = bench::blendStep(bench::blendStart(i), i);
        EXPECT_EQ(after[i], bench::blendStep(bench::blendStep(once, i), i)) << i;
    }
}

// Scenario: a step more or less is far outside what a run of 64 steps is allowed
//   Given 20000 elements, which covers every start and every share
//   When what 64 steps and what 65 steps leave is compared, with the ulps allowed after 64 steps
//   Then every element is wrong: the bound cannot hide a missing step
TEST(Blend, AStepMoreIsFarOutsideWhatIsAllowed) {
    // Given
    const uint32_t n = 20000;
    const std::vector<float> ran = bench::blend(n, 64), oneMore = bench::blend(n, 65);
    // When
    const bench::Accuracy a = bench::compare(oneMore.data(), ran.data(), n, bench::ulpsAllowedAfter(64));
    // Then
    EXPECT_EQ(a.wrong, n);
    EXPECT_EQ(bench::ulpsAllowedAfter(64), 256u);
    EXPECT_EQ(bench::ulpsAllowedAfter(1), 4u);
}

// Scenario: floats within what is allowed are fine, and how far off they are is still told
//   Given three expected floats and results where the second is one ulp off
//   When they are judged with 1 ulp allowed
//   Then nothing is wrong
//   And the worst is 1 ulp, with 1 element off
TEST(Blend, FloatsWithinWhatIsAllowedAreFine) {
    // Given
    const std::vector<float> want = {1.0f, 1.5f, 1.75f};
    const std::vector<float> got = {1.0f, std::nextafter(1.5f, 2.0f), 1.75f};
    // When
    const bench::Drift d = bench::judge("a", got, want, 1);
    // Then
    EXPECT_EQ(d.wrong, "");
    EXPECT_EQ(d.worst, 1u);
    EXPECT_EQ(d.off, 1u);
}

// Scenario: a float further off than allowed is named
//   Given four expected floats and results where element 2 is 0.5 too high
//   When they are judged with 1 ulp allowed
//   Then it says that 1 of 4 elements of b is too far from the CPU's, how far, where, and both values
TEST(Blend, AFloatFurtherOffThanAllowedIsNamed) {
    // Given
    const std::vector<float> want = {1.0f, 1.25f, 1.5f, 1.75f};
    const std::vector<float> got = {1.0f, 1.25f, 2.0f, 1.75f};
    // When
    const bench::Drift d = bench::judge("b", got, want, 1);
    // Then
    EXPECT_EQ(d.wrong, "1 of 4 elements of b are more than 1 ulp from the CPU's, the worst 4194304 ulps at 2: 2, not 1.5");
    EXPECT_EQ(d.worst, 4194304u);
    EXPECT_EQ(d.off, 1u);
}

// Scenario: floats read only in part are wrong
//   Given three expected floats and two read back
//   When they are judged
//   Then it says how many elements the array holds and how many it should
TEST(Blend, FloatsOfAnotherSizeAreWrong) {
    // Given
    const std::vector<float> want = {1.0f, 1.25f, 1.5f};
    const std::vector<float> got = {1.0f, 1.25f};
    // When
    const bench::Drift d = bench::judge("a", got, want, 1);
    // Then
    EXPECT_EQ(d.wrong, "a holds 2 elements, not 3");
}

}  // namespace
