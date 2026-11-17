// Unit: bench/story.h, what a benchmark story leaves in its two arrays
#include "bench/story.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace {

using bench::countStart;
using bench::expected;
using bench::Expected;
using bench::Story;

// The counts the first `n` elements start from, each `up` higher.
std::vector<uint32_t> starts(uint32_t n, uint32_t up) {
    std::vector<uint32_t> x(n);
    for (uint32_t i = 0; i < n; ++i) x[i] = countStart(i) + up;
    return x;
}

// The same back to front.
std::vector<uint32_t> turned(std::vector<uint32_t> x) { return {x.rbegin(), x.rend()}; }

// Scenario: every element of a counted story starts from a number of its own
//   Given the first 65536 elements
//   When the numbers they start from are collected
//   Then no two are the same: an element read from the wrong place is a wrong number
TEST(Story, EveryElementStartsFromANumberOfItsOwn) {
    // Given
    const uint32_t n = 65536;
    // When
    std::set<uint32_t> seen;
    for (uint32_t i = 0; i < n; ++i) seen.insert(countStart(i));
    // Then
    EXPECT_EQ(seen.size(), size_t(n));
}

// Scenario: neighbours start far apart and in no pattern
//   Given the first 4096 elements, a row or two of a texture
//   When the difference between each element's start and the next one's is taken
//   Then no difference comes twice, as it would in a ramp or an array of one value,
//     which a graphics card stores and moves faster than arbitrary numbers
//   And every one of the top 8 bits' 256 values is somewhere among the starts
TEST(Story, NeighboursStartFarApartAndInNoPattern) {
    // Given
    const uint32_t n = 4096;
    // When
    std::set<uint32_t> differences, tops;
    for (uint32_t i = 0; i + 1 < n; ++i) differences.insert(countStart(i + 1) - countStart(i));
    for (uint32_t i = 0; i < n; ++i) tops.insert(countStart(i) >> 24);
    // Then
    EXPECT_EQ(differences.size(), size_t(n - 1));
    EXPECT_EQ(tops.size(), size_t(256));
}

// Scenario: no element of an array a GPU can hold starts from nothing
//   Given the first 65536 elements, and element 1640531527
//   When their starts are looked at
//   Then none of the first is 0, which is what an element nothing was uploaded to holds
//   And the far one is: the only one, as no two elements start from the same number
TEST(Story, NoElementOfAnArrayAGpuCanHoldStartsFromNothing) {
    // Given
    const uint32_t n = 65536, far = 1640531527u;
    // When
    uint32_t zeros = 0;
    for (uint32_t i = 0; i < n; ++i) zeros += countStart(i) == 0 ? 1 : 0;
    // Then
    EXPECT_EQ(zeros, 0u);
    EXPECT_EQ(countStart(far), 0u);
}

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
//   Given the step story over 4 elements
//   When what 2 steps leave is asked for
//   Then every element of the array written last is 2 above its start
//   And of the other, written one step earlier, 1 above
TEST(Story, SteppingAddsOneToEveryElementEachStep) {
    // Given
    const Story story{false, false};
    // When
    const Expected e = expected(story, 4, 2);
    // Then
    EXPECT_EQ(e.a, starts(4, 2));
    EXPECT_EQ(e.b, starts(4, 1));
}

// Scenario: gathering turns the array round each step
//   Given the gather story over 4 elements
//   When what 2 steps leave is asked for
//   Then the array written last is the right way round again, every element 2 above its start
//   And the other, written one step earlier, is back to front, 1 above
TEST(Story, GatheringTurnsTheArrayRoundEachStep) {
    // Given
    const Story story{false, true};
    // When
    const Expected e = expected(story, 4, 2);
    // Then
    EXPECT_EQ(e.a, starts(4, 2));
    EXPECT_EQ(e.b, turned(starts(4, 1)));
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
    EXPECT_EQ(inBuffers.a, starts(5, 6));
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
    EXPECT_EQ(said, "after 2 steps 2 of 6 elements of a are wrong, the first at 3: " +
                        std::to_string(countStart(3) + 3) + ", not " + std::to_string(countStart(3) + 2));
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
    const std::vector<uint32_t> unturned = starts(4, 1);
    // When
    const std::string said = bench::wrong(story, 4, 2, e.a, unturned);
    // Then
    EXPECT_EQ(said, "after 2 steps 4 of 4 elements of b are wrong, the first at 0: " +
                        std::to_string(countStart(0) + 1) + ", not " + std::to_string(countStart(3) + 1));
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

// Scenario: a story that gathers an array in a buffer has it copied before every step
//   Given the gather story over buffers
//   When the copies its steps call for are counted
//   Then there is one a step: the step before wrote the array that is gathered,
//     and before the first nothing had been copied yet
TEST(Copies, AStoryThatGathersABufferCopiesItEveryStep) {
    // Given
    const Story gatherBuffers{false, true};
    // When / Then
    EXPECT_EQ(bench::copies(gatherBuffers, 2), 2u);
    EXPECT_EQ(bench::copies(gatherBuffers, 4096), 4096u);
    EXPECT_EQ(bench::copies(gatherBuffers, uint64_t(1) << 33), uint64_t(1) << 33);
}

// Scenario: an array in a texture is gathered as it is
//   Given the gather story over textures
//   When the copies its steps call for are counted
//   Then there are none
TEST(Copies, AStoryThatGathersATextureCopiesNothing) {
    // Given
    const Story gatherTextures{true, true};
    // When / Then
    EXPECT_EQ(bench::copies(gatherTextures, 64), 0u);
}

// Scenario: a story that gathers nothing has nothing copied
//   Given the step and blend stories, over buffers and over textures
//   When the copies their steps call for are counted
//   Then there are none
TEST(Copies, AStoryThatGathersNothingCopiesNothing) {
    // Given
    const Story stepBuffers{false, false}, stepTextures{true, false};
    const Story blendBuffers{false, false, true}, blendTextures{true, false, true};
    // When / Then
    for (const Story story : {stepBuffers, stepTextures, blendBuffers, blendTextures})
        EXPECT_EQ(bench::copies(story, 64), 0u) << bench::name(story);
}

// Scenario: a device that made the copies the steps call for is not wrong
//   Given the gather story over buffers after 8 steps, and the step story after 8
//   When a device reports 8 copies for the first and none for the second
//   Then nothing is said of either
TEST(Copies, TheCopiesTheStepsCallForAreNotWrong) {
    // Given
    const Story gatherBuffers{false, true}, stepBuffers{false, false};
    // When / Then
    EXPECT_EQ(bench::miscopied(gatherBuffers, 8, 8, 0), "");
    EXPECT_EQ(bench::miscopied(stepBuffers, 8, 0, 0), "");
}

// Scenario: a copy too many or too few is named
//   Given the gather story over buffers after 8 steps
//   When a device reports 9 copies, or 7
//   Then what is said has the steps, the copies made and the copies called for
TEST(Copies, ACopyTooManyOrTooFewIsNamed) {
    // Given
    const Story gatherBuffers{false, true};
    // When
    const std::string more = bench::miscopied(gatherBuffers, 8, 9, 0);
    const std::string fewer = bench::miscopied(gatherBuffers, 8, 7, 0);
    // Then
    EXPECT_EQ(more, "over 8 steps the device copied a gathered array into its texture 9 times, not 8");
    EXPECT_EQ(fewer, "over 8 steps the device copied a gathered array into its texture 7 times, not 8");
}

// Scenario: a copy where none is called for is named
//   Given the gather story over textures after 8 steps
//   When a device reports one copy
//   Then that is wrong: an array in a texture is never copied
TEST(Copies, ACopyWhereNoneIsCalledForIsNamed) {
    // Given
    const Story gatherTextures{true, true};
    // When
    const std::string said = bench::miscopied(gatherTextures, 8, 1, 0);
    // Then
    EXPECT_EQ(said, "over 8 steps the device copied a gathered array into its texture 1 times, not 0");
}

// Scenario: a story told to expect a copy more makes the right count wrong
//   Given the gather story over buffers and the step story after 8 steps, each with the copies its steps call for
//   When each is judged expecting one copy more
//   Then both are wrong: the run that has to fail does, whatever the story
TEST(Copies, ExpectingACopyMoreMakesTheRightCountWrong) {
    // Given
    const Story gatherBuffers{false, true}, stepBuffers{false, false};
    // When
    const std::string gather = bench::miscopied(gatherBuffers, 8, 8, 1);
    const std::string step = bench::miscopied(stepBuffers, 8, 0, 1);
    // Then
    EXPECT_EQ(gather, "over 8 steps the device copied a gathered array into its texture 8 times, not 9");
    EXPECT_EQ(step, "over 8 steps the device copied a gathered array into its texture 0 times, not 1");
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

// Scenario: an array the device stepped as the CPU does has not drifted
//   Given 3000 elements as 64 steps on the CPU leave them
//   When the drift after the accuracy run is asked for
//   Then nothing is wrong and the worst is 0 ulps
//   And with a CPU told to take one step more, every element is wrong
TEST(Blend, AnArraySteppedAsTheCpuDoesHasNotDrifted) {
    // Given
    const uint32_t n = 3000;
    const std::vector<float> ran = bench::blend(n, bench::kAccuracySteps);
    // When
    const bench::Drift same = bench::driftAfterRun(ran, n, 0), oneMore = bench::driftAfterRun(ran, n, 1);
    // Then
    EXPECT_EQ(bench::kAccuracySteps, 64u);
    EXPECT_EQ(same.wrong, "");
    EXPECT_EQ(same.worst, 0u);
    EXPECT_NE(oneMore.wrong, "");
    EXPECT_EQ(oneMore.off, n);
}

// Scenario: a run may drift by what 64 steps are allowed, and no further
//   Given the elements 64 steps leave, with element 10 moved 256 ulps up
//   When the drift after the accuracy run is asked for
//   Then nothing is wrong, and the worst is 256 ulps
//   And with element 10 one ulp further, it is wrong
TEST(Blend, ARunMayDriftByWhatItsStepsAreAllowed) {
    // Given
    const uint32_t n = 100;
    std::vector<float> ran = bench::blend(n, bench::kAccuracySteps);
    for (int i = 0; i < 256; ++i) ran[10] = std::nextafter(ran[10], 4.0f);
    // When
    const bench::Drift atTheBound = bench::driftAfterRun(ran, n, 0);
    ran[10] = std::nextafter(ran[10], 4.0f);
    const bench::Drift past = bench::driftAfterRun(ran, n, 0);
    // Then
    EXPECT_EQ(atTheBound.wrong, "");
    EXPECT_EQ(atTheBound.worst, 256u);
    EXPECT_NE(past.wrong, "");
    EXPECT_EQ(past.worst, 257u);
}

// Scenario: a step may land one ulp from the CPU's, and no further
//   Given 50 elements somewhere along their way, and the same after one step on the CPU
//   When the drift of that step is asked for, then with element 3 one ulp up, then two
//   Then the CPU's own step has no drift
//   And one ulp is fine and told, two ulps are wrong
TEST(Blend, AStepMayLandOneUlpFromTheCpus) {
    // Given
    const uint32_t n = 50;
    const std::vector<float> before = bench::blend(n, 7);
    std::vector<float> after = bench::blend(n, 8);
    // When
    const bench::Drift exact = bench::driftOfStep(before, after, 0);
    after[3] = std::nextafter(after[3], 4.0f);
    const bench::Drift oneUlp = bench::driftOfStep(before, after, 0);
    after[3] = std::nextafter(after[3], 4.0f);
    const bench::Drift twoUlps = bench::driftOfStep(before, after, 0);
    // Then
    EXPECT_EQ(bench::kUlpsAStep, 1u);
    EXPECT_EQ(exact.wrong, "");
    EXPECT_EQ(exact.worst, 0u);
    EXPECT_EQ(oneUlp.wrong, "");
    EXPECT_EQ(oneUlp.worst, 1u);
    EXPECT_EQ(oneUlp.off, 1u);
    EXPECT_NE(twoUlps.wrong, "");
}

// Scenario: a CPU told to take one step more makes a right step wrong
//   Given 50 elements along their way and the same after one step
//   When the drift of that step is asked for with a CPU that takes one step more
//   Then every element is wrong: the run that has to fail can fail on this check alone
TEST(Blend, ACpuToldToTakeOneStepMoreMakesARightStepWrong) {
    // Given
    const uint32_t n = 50;
    const std::vector<float> before = bench::blend(n, 7), after = bench::blend(n, 8);
    // When
    const bench::Drift d = bench::driftOfStep(before, after, 1);
    // Then
    EXPECT_NE(d.wrong, "");
    EXPECT_EQ(d.off, n);
    EXPECT_EQ(bench::driftOfStep(before, bench::blend(n, 9), 1).wrong, "");
}

// Scenario: a step that did not happen is wrong
//   Given 50 elements at their start
//   When the drift of a step is asked for with the same elements as its result
//   Then every element but the one a step leaves in place is wrong
TEST(Blend, AStepThatDidNotHappenIsWrong) {
    // Given
    const uint32_t n = 50;
    const std::vector<float> before = bench::blend(n, 0);
    // When
    const bench::Drift d = bench::driftOfStep(before, before, 0);
    // Then
    EXPECT_NE(d.wrong, "");
    EXPECT_EQ(d.off, n);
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
