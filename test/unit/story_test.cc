// Unit: bench/story.h, what a benchmark story leaves in its two arrays
#include "bench/story.h"

#include <gtest/gtest.h>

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

}  // namespace
