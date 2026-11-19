// Unit: glcb::reduce. A sum over an array, or over terms gathered from
// several, is folded a window at a time: each stage leaves one element per
// window of the stage before, until one element is left. This unit says what
// the stages are, writes a stage as a kernel, and adds up the same terms in
// the same order on the CPU. A window is a run of the index, or, where the
// array takes enough rows of its texture, a square block of it. Nothing here
// touches GL.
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

// Scenario: a large array is summed in square blocks of its texture
//   Given 4194304 elements, which lie in a texture as 1024 rows of 4096, and a window of 64
//   When the windows of a stage over them are asked for
//   Then there are 65536, each a block of 8 by 8 texels of rows of 4096
TEST(ReduceWindows, ALargeArrayIsSummedInSquareBlocksOfItsTexture) {
    // Given
    const uint32_t count = 1u << 22, window = 64;
    // When
    const glcb::reduce::Windows w = glcb::reduce::windows(count, window);
    // Then
    EXPECT_EQ(w.count, 65536u);
    EXPECT_EQ(w.side, 8u);
    EXPECT_EQ(w.row, 4096u);
}

// Scenario: an array of fewer rows than a block is tall is summed in runs
//   Given 7 rows of 4096 elements, then 7 rows and one element more, and a window of 64
//   When the windows are asked for
//   Then the 7 rows are 448 runs of the index
//   And the element that starts an eighth row makes them 512 blocks of 8 by 8
TEST(ReduceWindows, AnArrayOfFewerRowsThanABlockIsTallIsSummedInRuns) {
    // Given
    const uint32_t sevenRows = 4096 * 7, window = 64;
    // When
    const glcb::reduce::Windows runs = glcb::reduce::windows(sevenRows, window);
    const glcb::reduce::Windows blocks = glcb::reduce::windows(sevenRows + 1, window);
    // Then
    EXPECT_EQ(runs.count, 448u);
    EXPECT_EQ(runs.side, 0u);
    EXPECT_EQ(blocks.count, 512u);
    EXPECT_EQ(blocks.side, 8u);
    EXPECT_EQ(blocks.row, 4096u);
}

// Scenario: rows that do not fill the last blocks still take a block each
//   Given 9 rows of 4096 elements and a window of 64
//   When the windows are asked for
//   Then there are 1024: 512 blocks for the first 8 rows and 512 for the ninth
TEST(ReduceWindows, RowsThatDoNotFillTheLastBlocksStillTakeThem) {
    // Given
    const uint32_t count = 4096 * 9, window = 64;
    // When
    const glcb::reduce::Windows w = glcb::reduce::windows(count, window);
    // Then
    EXPECT_EQ(w.count, 1024u);
    EXPECT_EQ(w.side, 8u);
}

// Scenario: a window that is not a square number of terms is summed in runs
//   Given 4194304 elements, and a window of 32, then of 2
//   When the windows are asked for
//   Then they are runs: 131072 of them, then 2097152
TEST(ReduceWindows, AWindowThatIsNoSquareIsSummedInRuns) {
    // Given
    const uint32_t count = 1u << 22;
    // When
    const glcb::reduce::Windows by32 = glcb::reduce::windows(count, 32);
    const glcb::reduce::Windows by2 = glcb::reduce::windows(count, 2);
    // Then
    EXPECT_EQ(by32.count, 131072u);
    EXPECT_EQ(by32.side, 0u);
    EXPECT_EQ(by2.count, 2097152u);
    EXPECT_EQ(by2.side, 0u);
}

// Scenario: the blocks follow the rows of the context's textures
//   Given 4194304 elements in a context whose textures are 2048 a side, and a window of 64
//   When the windows are asked for
//   Then there are 65536 blocks of 8 by 8, of rows of 2048
TEST(ReduceWindows, TheBlocksFollowTheRowsOfTheContext) {
    // Given
    const uint32_t count = 1u << 22, window = 64, maxSide = 2048;
    // When
    const glcb::reduce::Windows w = glcb::reduce::windows(count, window, maxSide);
    // Then
    EXPECT_EQ(w.count, 65536u);
    EXPECT_EQ(w.side, 8u);
    EXPECT_EQ(w.row, 2048u);
}

// Scenario: blocks that do not fill a row of the texture evenly cannot be laid on it
//   Given 4194304 elements in rows of 4096, and a window of 9: a block of 3 by 3, and 4096 is no multiple of 3
//   When the windows are asked for
//   Then they are 466034 runs
TEST(ReduceWindows, BlocksThatDoNotFillARowEvenlyAreSummedInRuns) {
    // Given
    const uint32_t count = 1u << 22, window = 9;
    // When
    const glcb::reduce::Windows w = glcb::reduce::windows(count, window);
    // Then
    EXPECT_EQ(w.count, 466034u);
    EXPECT_EQ(w.side, 0u);
}

// Scenario: an array that fits no texture has no rows to lay blocks on
//   Given 67108864 elements, which would take 16384 rows of 4096 in a context of 4096 a side
//   When the windows are asked for
//   Then they are 1048576 runs
TEST(ReduceWindows, AnArrayThatFitsNoTextureIsSummedInRuns) {
    // Given
    const uint32_t count = 1u << 26, window = 64, maxSide = 4096;
    // When
    const glcb::reduce::Windows w = glcb::reduce::windows(count, window, maxSide);
    // Then
    EXPECT_EQ(w.count, 1048576u);
    EXPECT_EQ(w.side, 0u);
}

// Scenario: the largest window there is is still a window
//   Given 4294967295 elements and a window of 4294967295, which is no square
//   When the windows are asked for
//   Then it is one run
TEST(ReduceWindows, TheLargestWindowIsOneRun) {
    // Given
    const uint32_t count = 0xffffffffu, window = 0xffffffffu;
    // When
    const glcb::reduce::Windows w = glcb::reduce::windows(count, window);
    // Then
    EXPECT_EQ(w.count, 1u);
    EXPECT_EQ(w.side, 0u);
}

// Scenario: the stages of a large sum are blocks first and runs at the end
//   Given 9 rows of 4096 elements and a window of 64
//   When the stages are asked for
//   Then they leave 1024, 16 and 1: the blocks leave more than the 576 that runs would
//   And in a context of 2048 a side the same elements are 18 rows, and leave 768, 12 and 1
TEST(ReduceStages, TheStagesOfALargeSumAreBlocksFirst) {
    // Given
    const uint32_t count = 4096 * 9, window = 64;
    // When
    const auto stages = glcb::reduce::stages(count, window);
    const auto narrow = glcb::reduce::stages(count, window, 2048);
    // Then
    EXPECT_THAT(stages, ElementsAre(1024u, 16u, 1u));
    EXPECT_THAT(narrow, ElementsAre(768u, 12u, 1u));
}

// Scenario: the plan of a sum is the windows of every stage
//   Given 4194304 elements and a window of 64
//   When the plan is asked for
//   Then it is four stages: 65536 blocks of the 1024 rows, 1024 blocks of the 16 rows those leave,
//     and then 16 runs and 1 run, since 1024 elements are one row
//   And the stages are the counts of the plan
TEST(ReducePlan, ThePlanOfASumIsTheWindowsOfEveryStage) {
    // Given
    const uint32_t count = 1u << 22, window = 64;
    // When
    const std::vector<glcb::reduce::Windows> plan = glcb::reduce::plan(count, window);
    // Then
    ASSERT_EQ(plan.size(), 4u);
    EXPECT_EQ(plan[0].count, 65536u);
    EXPECT_EQ(plan[0].side, 8u);
    EXPECT_EQ(plan[1].count, 1024u);
    EXPECT_EQ(plan[1].side, 8u);
    EXPECT_EQ(plan[1].row, 4096u);
    EXPECT_EQ(plan[2].count, 16u);
    EXPECT_EQ(plan[2].side, 0u);
    EXPECT_EQ(plan[3].count, 1u);
    EXPECT_EQ(plan[3].side, 0u);
    EXPECT_THAT(glcb::reduce::stages(count, window), ElementsAre(65536u, 1024u, 16u, 1u));
}

// Scenario: every stage of the plan follows the rows of the context
//   Given 64 elements in a context of 8 a side and a window of 4
//   When the plan is asked for
//   Then the first stage is 16 blocks of 2 by 2 of rows of 8, and the second, over those 16 as 2 rows of 8, is 4
//     blocks of 2 by 2 as well, where a context of longer rows would hold the 16 in one row and take runs
//   And the last is one run
TEST(ReducePlan, EveryStageOfThePlanFollowsTheRowsOfTheContext) {
    // Given
    const uint32_t count = 64, window = 4, maxSide = 8;
    // When
    const std::vector<glcb::reduce::Windows> plan = glcb::reduce::plan(count, window, maxSide);
    // Then
    ASSERT_EQ(plan.size(), 3u);
    EXPECT_EQ(plan[0].count, 16u);
    EXPECT_EQ(plan[0].side, 2u);
    EXPECT_EQ(plan[1].count, 4u);
    EXPECT_EQ(plan[1].side, 2u);
    EXPECT_EQ(plan[1].row, 8u);
    EXPECT_EQ(plan[2].count, 1u);
    EXPECT_EQ(plan[2].side, 0u);
    EXPECT_EQ(glcb::reduce::plan(16, window)[0].side, 0u);
}

// Scenario: the plan of a sum of nothing is one stage of one window
//   Given no elements
//   When the plan is asked for
//   Then it is one stage, of one run
TEST(ReducePlan, ThePlanOfASumOfNothingIsOneStage) {
    // Given / When
    const std::vector<glcb::reduce::Windows> plan = glcb::reduce::plan(0, 64);
    // Then
    ASSERT_EQ(plan.size(), 1u);
    EXPECT_EQ(plan[0].count, 1u);
    EXPECT_EQ(plan[0].side, 0u);
}

// Scenario: an array in rows of 8192 is summed in blocks of those rows
//   Given 67108864 elements where textures may be 8192 a side, which are 8192 rows of 8192, and a window of 64
//   When the stages are planned
//   Then the first sums 1048576 blocks of 8 by 8 of rows of 8192, the second 16384 blocks of the rows of 4096
//     the first left, and the last three are runs that leave 256, 4 and 1
//   And the first stage finds its block among the 1024 of a row and steps over rows of 8192
TEST(ReducePlan, AnArrayInRowsOf8192IsSummedInBlocksOfThoseRows) {
    // Given
    const uint32_t count = 1u << 26, window = 64, side = 8192;
    // When
    const std::vector<glcb::reduce::Windows> plan = glcb::reduce::plan(count, window, side);
    // Then
    ASSERT_EQ(plan.size(), 5u);
    EXPECT_EQ(plan[0].count, 1048576u);
    EXPECT_EQ(plan[0].side, 8u);
    EXPECT_EQ(plan[0].row, 8192u);
    EXPECT_EQ(plan[1].count, 16384u);
    EXPECT_EQ(plan[1].side, 8u);
    EXPECT_EQ(plan[1].row, 4096u);
    EXPECT_EQ(plan[2].count, 256u);
    EXPECT_EQ(plan[2].side, 0u);
    EXPECT_EQ(plan[3].count, 4u);
    EXPECT_EQ(plan[4].count, 1u);
    const Kernel first = glcb::reduce::stage("sum", f32, {{"a", f32}}, "load_a(i)", window, plan[0]);
    EXPECT_THAT(first.body, HasSubstr("int bx = gid & 1023, by = gid >> 10;"));
    EXPECT_THAT(first.body, HasSubstr("int i = ((by * 8 + dy) << 13) + bx * 8 + dx;"));
}

// Scenario: a stage over blocks adds the texels of its block row by row
//   Given a stage of float terms load_a(i) * load_b(i) with a window of 64, over blocks of 8 by 8 of rows of 4096
//   When its body is read
//   Then block gid is block gid mod 512 of block row gid / 512
//   And it asks once whether the block's last texel is an element of the first gathered array
//   And if so the sum takes, for each of the block's 8 rows from the top, its 8 terms in the order of their index
//   And if not it takes them in the same order, leaving out each term past the end of that array
TEST(ReduceStage, AStageOverBlocksAddsTheTexelsOfItsBlockRowByRow) {
    // Given
    const glcb::reduce::Windows blocks = glcb::reduce::windows(1u << 22, 64);
    // When
    const Kernel k = glcb::reduce::stage("dot", f32, {{"a", f32}, {"b", f32}}, "load_a(i) * load_b(i)", 64, blocks);
    // Then
    EXPECT_EQ(k.body, "s.sum = float(0);\n"
                      "int bx = gid & 511, by = gid >> 9;\n"
                      "if (((by * 8 + 7) << 12) + bx * 8 + 7 < size_a()) {\n"
                      "  for (int dy = 0; dy < 8; ++dy)\n"
                      "    for (int dx = 0; dx < 8; ++dx) {\n"
                      "      int i = ((by * 8 + dy) << 12) + bx * 8 + dx;\n"
                      "      s.sum += load_a(i) * load_b(i);\n"
                      "    }\n"
                      "} else {\n"
                      "  for (int dy = 0; dy < 8; ++dy)\n"
                      "    for (int dx = 0; dx < 8; ++dx) {\n"
                      "      int i = ((by * 8 + dy) << 12) + bx * 8 + dx;\n"
                      "      if (i < size_a()) s.sum += load_a(i) * load_b(i);\n"
                      "    }\n"
                      "}");
    EXPECT_EQ(k.out[0].name, "sum");
    EXPECT_EQ(k.gather.size(), 2u);
}

// Scenario: a stage over blocks is written for the block and the row it is given
//   Given the plain stage of an unsigned sum with a window of 16, over blocks of 4 by 4 of rows of 2048
//   When its body is read
//   Then it starts from uint(0), finds its block among the 512 of a row, and steps 4 by 4 over rows of 2048
//   And the texel it asks about is the block's last: 3 rows down and 3 along
TEST(ReduceStage, AStageOverBlocksIsWrittenForItsBlockAndItsRow) {
    // Given
    const glcb::reduce::Windows blocks = glcb::reduce::windows(1u << 22, 16, 2048);
    // When
    const Kernel k = glcb::reduce::sumStage("total", u32, 16, blocks);
    // Then
    ASSERT_EQ(blocks.side, 4u);
    EXPECT_THAT(k.body, HasSubstr("s.sum = uint(0);"));
    EXPECT_THAT(k.body, HasSubstr("int bx = gid & 511, by = gid >> 9;"));
    EXPECT_THAT(k.body, HasSubstr("for (int dy = 0; dy < 4; ++dy)"));
    EXPECT_THAT(k.body, HasSubstr("for (int dx = 0; dx < 4; ++dx)"));
    EXPECT_THAT(k.body, HasSubstr("if (((by * 4 + 3) << 11) + bx * 4 + 3 < size_part()) {"));
    EXPECT_THAT(k.body, HasSubstr("int i = ((by * 4 + dy) << 11) + bx * 4 + dx;\n      s.sum += load_part(i);"));
    EXPECT_THAT(k.body, HasSubstr("int i = ((by * 4 + dy) << 11) + bx * 4 + dx;\n      if (i < size_part()) s.sum += load_part(i);"));
}

// Scenario: windows that are runs are the stage as it was
//   Given the windows of 1000 elements, which are runs, and a window of 64
//   When a stage is made over them
//   Then its body is the one of a stage that is told nothing of its windows
TEST(ReduceStage, AStageOverRunsIsTheStageOfTheIndex) {
    // Given
    const glcb::reduce::Windows runs = glcb::reduce::windows(1000, 64);
    // When
    const Kernel k = glcb::reduce::stage("sum", f32, {{"a", f32}}, "load_a(i)", 64, runs);
    // Then
    EXPECT_EQ(k.body, glcb::reduce::stage("sum", f32, {{"a", f32}}, "load_a(i)", 64).body);
}

#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST  // googletest has no death tests under node
// Scenario: a stage's blocks hold as many terms as its window
//   Given blocks of 8 by 8
//   When a stage with a window of 16 is asked for over them
//   Then the contract stops the program
TEST(ReduceStageDeathTest, TheBlocksOfAStageHoldItsWindow) {
    // Given
    const glcb::reduce::Windows blocks = glcb::reduce::windows(1u << 22, 64);
    // When / Then
    EXPECT_DEATH((void)glcb::reduce::stage("sum", f32, {{"a", f32}}, "load_a(i)", 16, blocks), "block");
}
#endif

// Scenario: the terms of a block are asked for row by row, block after block
//   Given 16 terms in a context whose textures are 4 a side: 4 rows of 4, and a window of 4
//   When they are folded
//   Then the terms are asked for as the four blocks of 2 by 2: 0 1 4 5, 2 3 6 7, 8 9 12 13, 10 11 14 15
//   And the result is their sum
TEST(ReduceFolded, TheTermsOfABlockAreAskedForRowByRow) {
    // Given
    std::vector<uint32_t> asked;
    const auto term = [&](uint32_t i) {
        asked.push_back(i);
        return float(i + 1);
    };
    // When
    const float sum = glcb::reduce::folded<float>(16, 4, term, 4);
    // Then
    EXPECT_THAT(asked, ElementsAre(0u, 1u, 4u, 5u, 2u, 3u, 6u, 7u, 8u, 9u, 12u, 13u, 10u, 11u, 14u, 15u));
    EXPECT_EQ(sum, 136.0f);
}

// Scenario: blocks add the same terms in another order than runs, and floats tell
//   Given the eight float terms 1e8, 1, 1, 1, -1e8, 1, 1, 1 and a window of 4
//   When they are folded in a context of 4 a side, where they are two rows and so two blocks of 2 by 2
//   And folded in a context of 8 a side, where they are one row and so two runs
//   Then the blocks give 5: 1e8 and -1e8 meet in the first block, and the second is 4
//   And the runs give 0: each run loses its ones to its 1e8
TEST(ReduceFolded, BlocksAddInAnotherOrderThanRuns) {
    // Given
    const float terms[8] = {1e8f, 1.0f, 1.0f, 1.0f, -1e8f, 1.0f, 1.0f, 1.0f};
    const auto term = [&](uint32_t i) { return terms[i]; };
    // When
    const float blocks = glcb::reduce::folded<float>(8, 4, term, 4);
    const float runs = glcb::reduce::folded<float>(8, 4, term, 8);
    // Then
    EXPECT_EQ(blocks, 5.0f);
    EXPECT_EQ(runs, 0.0f);
}

// Scenario: a block past the end of the terms adds nothing
//   Given 10 terms in a context of 4 a side: two rows of 4 and a row of 2, and a window of 4
//   When they are folded
//   Then the terms asked for are 0 1 4 5, 2 3 6 7, 8 9: the fourth block holds none
//   And the result is their sum
TEST(ReduceFolded, ABlockPastTheEndAddsNothing) {
    // Given
    std::vector<uint32_t> asked;
    const auto term = [&](uint32_t i) {
        asked.push_back(i);
        return float(i + 1);
    };
    // When
    const float sum = glcb::reduce::folded<float>(10, 4, term, 4);
    // Then
    EXPECT_THAT(asked, ElementsAre(0u, 1u, 4u, 5u, 2u, 3u, 6u, 7u, 8u, 9u));
    EXPECT_EQ(sum, 55.0f);
}

// Scenario: a sum that starts in blocks and ends in runs takes every term once
//   Given 9 rows of 4096 unsigned terms and 5 more, term i being i, and a window of 64
//   When they are folded
//   Then the result is the sum of the indices
TEST(ReduceFolded, ALargeSumTakesEveryTermOnce) {
    // Given
    const uint32_t count = 4096 * 9 + 5;
    const auto term = [](uint32_t i) { return i; };
    // When
    const uint32_t sum = glcb::reduce::folded<uint32_t>(count, 64, term);
    // Then
    EXPECT_THAT(glcb::reduce::stages(count, 64), ElementsAre(1024u, 16u, 1u));
    EXPECT_EQ(sum, uint32_t(uint64_t(count) * (count - 1) / 2));
}

// Scenario: the later stages follow the rows of the context too
//   Given 64 terms in a context of 8 a side, 8 rows of 8, and a window of 4: the first stage leaves 16 sums,
//     which are 2 rows of 8 there, so the second sums them in blocks of 2 by 2
//   And terms that leave the sums 1e8 and 1, six ones, -1e8 and 1, and six ones more
//   When they are folded
//   Then the result is 13: 1e8 and -1e8 meet in the second stage's first block, which is sums 0, 1, 8 and 9
//   And not the 4 that runs of four sums give, where each of the two loses its ones
TEST(ReduceFolded, TheLaterStagesFollowTheRowsOfTheContextToo) {
    // Given
    const float sums[16] = {1e8f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1e8f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    float terms[64] = {};
    for (uint32_t g = 0; g < 16; ++g) terms[g / 4 * 16 + g % 4 * 2] = sums[g];  // the first texel of block g
    const auto term = [&](uint32_t i) { return terms[i]; };
    // When
    const float sum = glcb::reduce::folded<float>(64, 4, term, 8);
    // Then
    EXPECT_THAT(glcb::reduce::staged<float>(glcb::reduce::windows(64, 4, 8), 64, 4,
                                            [&](float part, uint32_t i) { return part + terms[i]; }),
                ::testing::ElementsAreArray(sums));
    EXPECT_EQ(glcb::reduce::windows(16, 4, 8).side, 2u);
    EXPECT_EQ(sum, 13.0f);
    EXPECT_EQ(glcb::reduce::folded<float>(16, 4, [&](uint32_t i) { return sums[i]; }), 4.0f);
}

// Scenario: what one stage leaves is a sum for each of its windows
//   Given 16 terms, term i being i + 1, in a context of 4 a side, and the windows of a stage over them: four
//     blocks of 2 by 2
//   When the stage is taken on the CPU
//   Then it leaves 14, 22, 46 and 54: 1 2 5 6, then 3 4 7 8, then 9 10 13 14, then 11 12 15 16
TEST(ReduceFolded, WhatOneStageLeavesIsASumForEachOfItsWindows) {
    // Given
    const glcb::reduce::Windows blocks = glcb::reduce::windows(16, 4, 4);
    const auto add = [](float sum, uint32_t i) { return sum + float(i + 1); };
    // When
    const std::vector<float> sums = glcb::reduce::staged<float>(blocks, 16, 4, add);
    // Then
    EXPECT_THAT(sums, ElementsAre(14.0f, 22.0f, 46.0f, 54.0f));
}

// Scenario: the first stage adds a term as it is told to, the later ones sum
//   Given four terms, the digits 1 2 3 4, a window of 2, and an addition that shifts the sum a decimal place first
//   When they are folded by that addition
//   Then the first stage leaves 12 and 34, and the second adds them plainly: 46
TEST(ReduceFolded, TheFirstStageAddsATermAsItIsToldTo) {
    // Given
    const float digits[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const auto add = [&](float sum, uint32_t i) { return sum * 10.0f + digits[i]; };
    // When
    const float sum = glcb::reduce::foldedBy<float>(4, 2, glcb::kernel::kMaxRow, add);
    // Then
    EXPECT_EQ(sum, 46.0f);
}

}  // namespace
