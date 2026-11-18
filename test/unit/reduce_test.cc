// Unit: glcb::reduce. A sum over an array, or over terms gathered from
// several, is folded a window at a time: each stage leaves one element per
// window of the stage before, until one element is left. This unit says what
// the stages are, writes a stage as a kernel, and adds up the same terms in
// the same order on the CPU. Nothing here touches GL.
#include "glcb/reduce.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

namespace {

using glcb::kernel::Home;
using glcb::kernel::Kernel;
using glcb::kernel::Scalar;
using glcb::kernel::Type;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

const Type f32{Scalar::F32, 1}, vec2{Scalar::F32, 2}, u32{Scalar::U32, 1};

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

// Scenario: a stage is a kernel that reads no array of its own
//   Given a stage named "dot" of float terms load_a(i) * load_b(i), gathering a and b, with a window of 64
//   When the kernel is looked at
//   Then it has that name and no input, one float output named sum, and gathers a and b
TEST(ReduceStage, AStageIsAKernelThatReadsNoArrayOfItsOwn) {
    // Given / When
    const Kernel k = glcb::reduce::stage("dot", f32, {{"a", f32}, {"b", f32}}, "load_a(i) * load_b(i)", 64);
    // Then
    EXPECT_EQ(k.name, "dot");
    EXPECT_THAT(k.in, IsEmpty());
    ASSERT_EQ(k.out.size(), 1u);
    EXPECT_EQ(k.out[0].name, "sum");
    EXPECT_EQ(k.out[0].type.scalar, Scalar::F32);
    EXPECT_EQ(k.out[0].type.lanes, 1);
    ASSERT_EQ(k.gather.size(), 2u);
    EXPECT_EQ(k.gather[0].name, "a");
    EXPECT_EQ(k.gather[1].name, "b");
    EXPECT_THAT(k.params, IsEmpty());
    EXPECT_THAT(k.temps, IsEmpty());
}

// Scenario: a stage adds its window's terms one by one, in the order of their index
//   Given the same stage
//   When its body is read
//   Then the sum starts at zero and takes the term at i = gid * 64 + k for k from 0 to 63, one statement a term
//   And a term past the end of the first gathered array is left out
TEST(ReduceStage, AStageAddsItsWindowsTermsOneByOneInIndexOrder) {
    // Given / When
    const Kernel k = glcb::reduce::stage("dot", f32, {{"a", f32}, {"b", f32}}, "load_a(i) * load_b(i)", 64);
    // Then
    EXPECT_EQ(k.body, "s.sum = float(0);\n"
                      "for (int k = 0; k < 64; ++k) {\n"
                      "  int i = gid * 64 + k;\n"
                      "  if (i < size_a()) s.sum += load_a(i) * load_b(i);\n"
                      "}");
}

// Scenario: a stage writes its own type and starts from that type's zero
//   Given a stage of two-lane float terms, and one of unsigned terms
//   When the kernels are looked at
//   Then the first writes two float lanes and starts from vec2(0)
//   And the second writes one unsigned lane and starts from uint(0)
TEST(ReduceStage, AStageWritesItsTypeAndStartsFromItsZero) {
    // Given / When
    const Kernel pairs = glcb::reduce::stage("pairs", vec2, {{"p", vec2}}, "load_p(i)", 8);
    const Kernel counts = glcb::reduce::stage("counts", u32, {{"n", u32}}, "load_n(i)", 8);
    // Then
    EXPECT_EQ(pairs.out[0].type.scalar, Scalar::F32);
    EXPECT_EQ(pairs.out[0].type.lanes, 2);
    EXPECT_EQ(counts.out[0].type.scalar, Scalar::U32);
    EXPECT_EQ(counts.out[0].type.lanes, 1);
    EXPECT_THAT(pairs.body, HasSubstr("s.sum = vec2(0);"));
    EXPECT_THAT(counts.body, HasSubstr("s.sum = uint(0);"));
    EXPECT_THAT(counts.body, HasSubstr("for (int k = 0; k < 8; ++k)"));
    EXPECT_THAT(counts.body, HasSubstr("int i = gid * 8 + k;"));
}

// Scenario: a stage that sums what the stage before left
//   Given the plain stage of a float sum with a window of 64
//   When the kernel is looked at
//   Then it gathers one array, part, and its term is that array's element
TEST(ReduceStage, ThePlainStageSumsWhatTheStageBeforeLeft) {
    // Given / When
    const Kernel k = glcb::reduce::sumStage("total", f32, 64);
    // Then
    ASSERT_EQ(k.gather.size(), 1u);
    EXPECT_EQ(k.gather[0].name, "part");
    EXPECT_THAT(k.body, HasSubstr("if (i < size_part()) s.sum += load_part(i);"));
}

// Scenario: a stage is planned as a draw over textures
//   Given a stage of float terms and a layout that puts its output in a texture
//   When the program of that one kernel is planned for a context that can draw into float textures
//   Then it is planned for the grid backend with nothing refused
//   And its gathers are a and b, and the array it writes is sum
TEST(ReduceStage, AStageIsPlannedAsADrawOverTextures) {
    // Given
    const Kernel k = glcb::reduce::stage("dot", f32, {{"a", f32}, {"b", f32}}, "load_a(i) * load_b(i)", 64);
    glcb::kernel::Layout layout;
    layout.out = {Home::Texture};
    glcb::kernel::Profile profile;
    profile.floatTargets = true;
    // When
    const glcb::kernel::Plan plan = glcb::kernel::plan({{&k}}, layout, profile);
    // Then
    EXPECT_EQ(plan.why, "");
    EXPECT_EQ(plan.backend, glcb::kernel::Backend::Grid);
    ASSERT_EQ(plan.arrays.out.size(), 1u);
    EXPECT_EQ(plan.arrays.out[0].name, "sum");
    EXPECT_THAT(plan.arrays.in, IsEmpty());
}

#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST  // googletest has no death tests under node
// Scenario: a stage needs an array to take its terms from, and a window
//   Given a stage that gathers nothing, and one with a window of 1
//   When the kernel is asked for
//   Then the contract stops the program
TEST(ReduceStageDeathTest, AStageGathersAnArrayAndFoldsAtLeastTwoTerms) {
    // Given / When / Then
    EXPECT_DEATH((void)glcb::reduce::stage("none", f32, {}, "1.0", 64), "gathers");
    EXPECT_DEATH((void)glcb::reduce::stage("one", f32, {{"a", f32}}, "load_a(i)", 1), "window");
}
#endif

// Scenario: the CPU adds up the terms the stages add up
//   Given 100 terms, term i being i, and a window of 64
//   When they are folded on the CPU
//   Then the result is 4950
TEST(ReduceFolded, TheCpuAddsUpTheTermsTheStagesAddUp) {
    // Given
    const auto term = [](uint32_t i) { return float(i); };
    // When
    const float sum = glcb::reduce::folded<float>(100, 64, term);
    // Then
    EXPECT_EQ(sum, 4950.0f);
}

// Scenario: the terms are added in the stages' order, which is not the order of a plain loop
//   Given the four float terms 1e8, 1, -1e8, 1
//   When they are folded with a window of 2, and then with a window of 4
//   Then the window of 2 gives 0: each window loses its 1 to its 1e8, and the windows cancel
//   And the window of 4 gives 1, as a plain loop does
TEST(ReduceFolded, TheTermsAreAddedInTheStagesOrder) {
    // Given
    const float terms[4] = {1e8f, 1.0f, -1e8f, 1.0f};
    const auto term = [&](uint32_t i) { return terms[i]; };
    // When
    const float byTwos = glcb::reduce::folded<float>(4, 2, term);
    const float byFours = glcb::reduce::folded<float>(4, 4, term);
    // Then
    EXPECT_EQ(byTwos, 0.0f);
    EXPECT_EQ(byFours, 1.0f);
}

// Scenario: every term is asked for once, in the order of its index
//   Given 5 terms and a window of 2
//   When they are folded
//   Then the terms asked for are 0, 1, 2, 3, 4, and the result is their sum: the last window is short
TEST(ReduceFolded, EveryTermIsAskedForOnceInIndexOrder) {
    // Given
    std::vector<uint32_t> asked;
    const auto term = [&](uint32_t i) {
        asked.push_back(i);
        return float(i + 1);
    };
    // When
    const float sum = glcb::reduce::folded<float>(5, 2, term);
    // Then
    EXPECT_THAT(asked, ElementsAre(0u, 1u, 2u, 3u, 4u));
    EXPECT_EQ(sum, 15.0f);
}

// Scenario: a sum of nothing is zero
//   Given no terms
//   When they are folded
//   Then the result is zero and no term was asked for
TEST(ReduceFolded, ASumOfNothingIsZero) {
    // Given
    uint32_t asked = 0;
    const auto term = [&](uint32_t) {
        ++asked;
        return 1.0f;
    };
    // When
    const float sum = glcb::reduce::folded<float>(0, 64, term);
    // Then
    EXPECT_EQ(sum, 0.0f);
    EXPECT_EQ(asked, 0u);
}

// Scenario: unsigned terms wrap round as they do in a shader
//   Given the unsigned terms 0x80000000, 0x80000000 and 5, and a window of 2
//   When they are folded
//   Then the result is 5
TEST(ReduceFolded, UnsignedTermsWrapRound) {
    // Given
    const uint32_t terms[3] = {0x80000000u, 0x80000000u, 5u};
    const auto term = [&](uint32_t i) { return terms[i]; };
    // When
    const uint32_t sum = glcb::reduce::folded<uint32_t>(3, 2, term);
    // Then
    EXPECT_EQ(sum, 5u);
}

// Scenario: many stages fold as the device's stages do
//   Given 1000 terms, term i being 1, and a window of 4, which takes five stages
//   When they are folded
//   Then the result is 1000
TEST(ReduceFolded, ManyStagesFoldDownToOne) {
    // Given
    const auto term = [](uint32_t) { return 1.0f; };
    // When
    const float sum = glcb::reduce::folded<float>(1000, 4, term);
    // Then
    EXPECT_THAT(glcb::reduce::stages(1000, 4), ElementsAre(250u, 63u, 16u, 4u, 1u));
    EXPECT_EQ(sum, 1000.0f);
}

#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST  // googletest has no death tests under node
// Scenario: the CPU's fold needs the window the stages need
//   Given a window of 1
//   When terms are folded
//   Then the contract stops the program
TEST(ReduceFoldedDeathTest, TheFoldNeedsAWindowOfAtLeastTwo) {
    // Given / When / Then
    EXPECT_DEATH((void)glcb::reduce::folded<float>(4, 1, [](uint32_t) { return 1.0f; }), "window");
}
#endif

}  // namespace
