// Unit: glcb::reduce. A sum over an array, or over terms gathered from
// several, is folded a window at a time: each stage leaves one element per
// window of the stage before, until one element is left. This unit says what
// the stages are, writes a stage as a kernel, and adds up the same terms in
// the same order on the CPU. Nothing here touches GL.
#include "glcb/reduce.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>

namespace {

using ::testing::ElementsAre;

// Scenario: a million elements fold down to one in four stages
//   Given 1048576 elements and a window of 64
//   When the stages are asked for
//   Then they leave 16384, 256, 4 and 1 elements
TEST(ReduceStages, AMillionElementsFoldDownInFourStages) {
    // Given
    const uint32_t count = 1u << 20, window = 64;
    // When
    const auto stages = glcb::reduce::stages(count, window);
    // Then
    EXPECT_THAT(stages, ElementsAre(16384u, 256u, 4u, 1u));
}

// Scenario: terms that do not fill the last window still take a stage element
//   Given 65 elements and a window of 64
//   When the stages are asked for
//   Then the first leaves 2, the second 1
TEST(ReduceStages, TermsThatDoNotFillAWindowStillTakeAnElement) {
    // Given
    const uint32_t count = 65, window = 64;
    // When
    const auto stages = glcb::reduce::stages(count, window);
    // Then
    EXPECT_THAT(stages, ElementsAre(2u, 1u));
}

// Scenario: a window's worth of elements or fewer is one stage
//   Given 64 elements, then 2, then 1, and a window of 64
//   When the stages are asked for
//   Then each time there is one stage, which leaves 1
TEST(ReduceStages, AWindowsWorthOrFewerIsOneStage) {
    // Given
    const uint32_t window = 64;
    // When
    const auto full = glcb::reduce::stages(64, window);
    const auto two = glcb::reduce::stages(2, window);
    const auto one = glcb::reduce::stages(1, window);
    // Then
    EXPECT_THAT(full, ElementsAre(1u));
    EXPECT_THAT(two, ElementsAre(1u));
    EXPECT_THAT(one, ElementsAre(1u));
}

// Scenario: a sum of nothing is still one element
//   Given no elements
//   When the stages are asked for
//   Then there is one stage, which leaves 1: the element that will hold zero
TEST(ReduceStages, ASumOfNothingIsStillOneElement) {
    // Given
    const uint32_t count = 0;
    // When
    const auto stages = glcb::reduce::stages(count, 64);
    // Then
    EXPECT_THAT(stages, ElementsAre(1u));
}

// Scenario: the largest count folds without wrapping round
//   Given 4294967295 elements and a window of 64
//   When the stages are asked for
//   Then they leave 67108864, 1048576, 16384, 256, 4 and 1
TEST(ReduceStages, TheLargestCountFoldsWithoutWrapping) {
    // Given
    const uint32_t count = 4294967295u;
    // When
    const auto stages = glcb::reduce::stages(count, 64);
    // Then
    EXPECT_THAT(stages, ElementsAre(67108864u, 1048576u, 16384u, 256u, 4u, 1u));
}

// Scenario: a window of two folds like a binary tree
//   Given 5 elements and a window of 2
//   When the stages are asked for
//   Then they leave 3, 2 and 1
TEST(ReduceStages, AWindowOfTwoFoldsLikeABinaryTree) {
    // Given
    const uint32_t count = 5, window = 2;
    // When
    const auto stages = glcb::reduce::stages(count, window);
    // Then
    EXPECT_THAT(stages, ElementsAre(3u, 2u, 1u));
}

#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST  // googletest has no death tests under node
// Scenario: a window folds at least two terms into one
//   Given a window of 1, and one of 0
//   When the stages are asked for
//   Then the contract stops the program: such a window never gets down to one element
TEST(ReduceStagesDeathTest, AWindowFoldsAtLeastTwoTerms) {
    // Given / When / Then
    EXPECT_DEATH((void)glcb::reduce::stages(100, 1), "window");
    EXPECT_DEATH((void)glcb::reduce::stages(100, 0), "window");
}
#endif

}  // namespace
