// Unit: demo/race_problem.h, the problem the race demo solves, worked out on
// the CPU: the charges that are its right-hand side, and the residual
// b - A x a device's x is held against
#include "demo/race_problem.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

using race::charges;
using race::leftOver;

struct Count {
    size_t above = 0, below = 0, none = 0, other = 0;
};

Count counted(const std::vector<float>& b) {
    Count c;
    for (const float v : b) {
        if (v == 1.0f) ++c.above;
        else if (v == -1.0f) ++c.below;
        else if (v == 0.0f) ++c.none;
        else ++c.other;
    }
    return c;
}

// Scenario: the right-hand side is charges of one unit, above zero and below
//   Given grids of 32, 64 and 256 a side
//   When the charges are laid out
//   Then there is an element for every cell, each of them 1, -1 or 0
//   And both signs are there, and most of the grid carries none
TEST(RaceProblem, TheRightHandSideIsChargesOfOneUnit) {
    for (const uint32_t side : {32u, 64u, 256u}) {
        // Given / When
        const std::vector<float> b = charges(side);
        const Count c = counted(b);
        // Then
        EXPECT_EQ(b.size(), size_t(side) * side);
        EXPECT_EQ(c.other, 0u) << side;
        EXPECT_GT(c.above, 0u) << side;
        EXPECT_GT(c.below, 0u) << side;
        EXPECT_GT(c.none, b.size() * 9 / 10) << side;
    }
}

// Scenario: there is as much charge above zero as below
//   Given a grid of 256 a side
//   When the cells of each sign are counted
//   Then the two counts are within a twentieth of each other: the potential is of both colours
TEST(RaceProblem, ThereIsAsMuchChargeAboveZeroAsBelow) {
    // Given / When
    const Count c = counted(charges(256));
    // Then
    const double above = double(c.above), below = double(c.below);
    EXPECT_LT(std::fabs(above - below), 0.05 * (above + below) / 2.0) << above << " and " << below;
}

// Scenario: the charges are discs, and no disc covers another
//   Given the five discs and a grid of 256 a side
//   When the cells of each sign are counted
//   Then each sign has the area of its discs, to a fiftieth: no cell of one disc was taken by another
TEST(RaceProblem, TheChargesAreDiscsThatDoNotCoverEachOther) {
    // Given
    const double pi = 3.14159265358979323846, cells = 256.0 * 256.0;
    double above = 0.0, below = 0.0;
    for (const race::Charge& disc : race::discs())
        (disc.value > 0.0f ? above : below) += pi * double(disc.radius) * double(disc.radius) * cells;
    // When
    const Count c = counted(charges(256));
    // Then
    ASSERT_EQ(race::discs().size(), 5u);
    EXPECT_NEAR(double(c.above), above, above / 50.0);
    EXPECT_NEAR(double(c.below), below, below / 50.0);
}

// Scenario: a disc is where it says it is
//   Given the first disc, which no other is near, on a grid of 256 a side
//   When the middles of the cells it charges are averaged
//   Then the average is the disc's middle, to a quarter of a cell: a cell is charged by where its middle is
TEST(RaceProblem, ADiscIsWhereItSaysItIs) {
    // Given
    const uint32_t side = 256;
    const race::Charge disc = race::discs()[0];
    const std::vector<float> b = charges(side);
    // When
    double x = 0.0, y = 0.0, cells = 0.0;
    for (uint32_t row = 0; row < side; ++row)
        for (uint32_t col = 0; col < side; ++col) {
            const double cx = (col + 0.5) / side, cy = (row + 0.5) / side;
            if (b[size_t(row) * side + col] != disc.value || std::fabs(cx - disc.x) > 2.0 * disc.radius ||
                std::fabs(cy - disc.y) > 2.0 * disc.radius)
                continue;
            x += cx;
            y += cy;
            cells += 1.0;
        }
    // Then
    ASSERT_GT(cells, 100.0);
    EXPECT_NEAR(x / cells, double(disc.x), 0.25 / side);
    EXPECT_NEAR(y / cells, double(disc.y), 0.25 / side);
}

// Scenario: the charges keep their place and their share when the grid is finer
//   Given grids of 64 and of 256 a side
//   When the charges are laid out on both
//   Then a cell of the coarse grid that is charged has that charge at the middle of its 4 by 4 cells of the fine one
//   And the charged share of the grid is the same to a tenth
TEST(RaceProblem, TheChargesKeepTheirPlaceWhenTheGridIsFiner) {
    // Given / When
    const std::vector<float> coarse = charges(64), fine = charges(256);
    // Then
    size_t charged = 0, kept = 0;
    for (uint32_t row = 1; row + 1 < 64; ++row)
        for (uint32_t col = 1; col + 1 < 64; ++col) {
            // A cell whose neighbours all have its charge is well inside a disc.
            const float v = coarse[row * 64 + col];
            if (v == 0.0f || coarse[row * 64 + col - 1] != v || coarse[row * 64 + col + 1] != v ||
                coarse[(row - 1) * 64 + col] != v || coarse[(row + 1) * 64 + col] != v)
                continue;
            ++charged;
            if (fine[size_t(row * 4 + 2) * 256 + col * 4 + 2] == v) ++kept;
        }
    EXPECT_GT(charged, 20u);
    EXPECT_EQ(kept, charged);
    const Count c = counted(coarse), f = counted(fine);
    const double coarseShare = double(c.above + c.below) / 4096.0, fineShare = double(f.above + f.below) / 65536.0;
    EXPECT_NEAR(coarseShare, fineShare, fineShare / 10.0);
}

// Scenario: no charge touches the edge of the grid
//   Given a grid of 64 a side
//   When its outermost rows and columns are looked at
//   Then they carry no charge: the potential falls to the zero beyond the edge from inside
TEST(RaceProblem, NoChargeTouchesTheEdge) {
    // Given / When
    const uint32_t side = 64;
    const std::vector<float> b = charges(side);
    // Then
    for (uint32_t i = 0; i < side; ++i) {
        EXPECT_EQ(b[i], 0.0f) << i;
        EXPECT_EQ(b[size_t(side - 1) * side + i], 0.0f) << i;
        EXPECT_EQ(b[size_t(i) * side], 0.0f) << i;
        EXPECT_EQ(b[size_t(i) * side + side - 1], 0.0f) << i;
    }
}

// Scenario: with x at zero, what is left over is the right-hand side
//   Given the charges on a grid of 32 a side, and an x of zeros
//   When b - A x is worked out
//   Then it is b, element for element
//   And the residual is exactly 1: all of b is left
TEST(RaceProblem, WithXAtZeroTheRightHandSideIsLeftOver) {
    // Given
    const std::vector<float> b = charges(32), x(32 * 32, 0.0f);
    // When
    const std::vector<float> left = leftOver(b, x, 32);
    // Then
    EXPECT_EQ(left, b);
    EXPECT_EQ(race::residualOf(b, x, 32), 1.0);
}

// Scenario: A has 4 on its diagonal and -1 for each of the four neighbours
//   Given a grid of 8 a side with no right-hand side, and an x that is 1 in one cell inside it
//   When b - A x is worked out
//   Then it is -4 in that cell, 1 in the cells left, right, below and above it, and 0 in the 59 others
TEST(RaceProblem, AHasFourOnItsDiagonalAndMinusOneForEachNeighbour) {
    // Given
    const uint32_t side = 8, at = 3 * side + 4;
    const std::vector<float> b(side * side, 0.0f);
    std::vector<float> x(side * side, 0.0f);
    x[at] = 1.0f;
    // When
    const std::vector<float> left = leftOver(b, x, side);
    // Then
    size_t zeros = 0;
    for (const float v : left) zeros += v == 0.0f ? 1 : 0;
    EXPECT_EQ(left[at], -4.0f);
    EXPECT_EQ(left[at - 1], 1.0f);
    EXPECT_EQ(left[at + 1], 1.0f);
    EXPECT_EQ(left[at - side], 1.0f);
    EXPECT_EQ(left[at + side], 1.0f);
    EXPECT_EQ(zeros, 59u);
}

// Scenario: beyond the edge of the grid there is zero, and a row does not go on into the next
//   Given a grid of 8 a side with no right-hand side, and an x that is 1 in the last cell of the first row
//   When b - A x is worked out
//   Then the cell left of it and the one above it are 1, and the first cell of the next row is 0
//   And only three cells are not 0
TEST(RaceProblem, BeyondTheEdgeIsZeroAndARowDoesNotGoOnIntoTheNext) {
    // Given
    const uint32_t side = 8, at = side - 1;
    const std::vector<float> b(side * side, 0.0f);
    std::vector<float> x(side * side, 0.0f);
    x[at] = 1.0f;
    // When
    const std::vector<float> left = leftOver(b, x, side);
    // Then
    size_t others = 0;
    for (const float v : left) others += v != 0.0f ? 1 : 0;
    EXPECT_EQ(left[at], -4.0f);
    EXPECT_EQ(left[at - 1], 1.0f);
    EXPECT_EQ(left[at + side], 1.0f);
    EXPECT_EQ(left[at + 1], 0.0f);
    EXPECT_EQ(others, 3u);
}

// Scenario: what is left over is worked out in the order the kernel works it out
//   Given a grid of 4 a side whose x holds numbers of very different sizes round one cell
//   When b - A x is worked out
//   Then that cell is b - ((((4 x - left) - right) - below) - above), each step rounded to a float
//   And that is not what the same terms give in another order
TEST(RaceProblem, WhatIsLeftOverIsWorkedOutInTheKernelsOrder) {
    // Given
    const uint32_t side = 4, at = 1 * side + 1;
    std::vector<float> b(side * side, 0.0f), x(side * side, 0.0f);
    b[at] = 0.3f;
    x[at] = 0.1f;
    x[at - 1] = 16777216.0f;
    x[at + 1] = -16777216.0f;
    x[at - side] = 0.7f;
    x[at + side] = 1.3f;
    // When
    const std::vector<float> left = leftOver(b, x, side);
    // Then
    const float applied = (((4.0f * x[at] - x[at - 1]) - x[at + 1]) - x[at - side]) - x[at + side];
    const float another = 4.0f * x[at] - (x[at - 1] + x[at + 1]) - x[at - side] - x[at + side];
    EXPECT_EQ(left[at], b[at] - applied);
    EXPECT_NE(b[at] - applied, b[at] - another);
}

// Scenario: an x that solves the system leaves nothing
//   Given an x of small whole numbers on a grid of 16 a side, and the right-hand side A x of it
//   When the residual of that x is worked out
//   Then it is exactly 0, and that of an x with one cell moved by 1 is not
TEST(RaceProblem, AnXThatSolvesTheSystemLeavesNothing) {
    // Given
    const uint32_t side = 16;
    std::vector<float> x(side * side);
    for (uint32_t i = 0; i < side * side; ++i) x[i] = float(int((i * 7u) % 11u) - 5);
    const std::vector<float> none(side * side, 0.0f);
    std::vector<float> b = leftOver(none, x, side);  // -A x
    for (float& v : b) v = -v;
    // When
    const double solved = race::residualOf(b, x, side);
    x[37] += 1.0f;
    const double moved = race::residualOf(b, x, side);
    // Then
    EXPECT_EQ(solved, 0.0);
    EXPECT_GT(moved, 0.0);
}

// Scenario: the residual is the size of what is left over against the size of b
//   Given a right-hand side of four cells at 3 on a grid of 8 a side, and an x of zeros but for one cell at 1
//   When the residual is worked out
//   Then it is the root of the sum of the squares of b - A x over the root of the sum of the squares of b
TEST(RaceProblem, TheResidualIsWhatIsLeftOverAgainstTheSizeOfB) {
    // Given
    const uint32_t side = 8;
    std::vector<float> b(side * side, 0.0f), x(side * side, 0.0f);
    for (const uint32_t at : {9u, 20u, 43u, 54u}) b[at] = 3.0f;
    x[27] = 1.0f;
    // When
    const double residual = race::residualOf(b, x, side);
    // Then: what is left is b, and -4, 1, 1, 1, 1 round cell 27, none of them where b is
    EXPECT_EQ(race::normOf(b), 6.0);
    // The squares of b are added in doubles: three tenths, whose squares a float sum would round.
    const std::vector<float> tenths = {0.1f, 0.2f, 0.3f};
    EXPECT_EQ(race::normOf(tenths),
              std::sqrt(double(0.1f) * double(0.1f) + double(0.2f) * double(0.2f) + double(0.3f) * double(0.3f)));
    EXPECT_NE(race::normOf(tenths), std::sqrt(double(0.1f * 0.1f + 0.2f * 0.2f + 0.3f * 0.3f)));
    EXPECT_DOUBLE_EQ(residual, std::sqrt(36.0 + 16.0 + 4.0) / 6.0);
}

// Scenario: the sum of the squares is folded as the device folds it
//   Given 65536 numbers in no pattern, whose squares do not add up the same in every order
//   When the sum of their squares is taken as the device's reduction would leave it
//   Then it is the sum folded 64 at a time, three times over, every square rounded before it is added
//   And that is not the sum a single pass from the first to the last gives
TEST(RaceProblem, TheSumOfSquaresIsFoldedAsTheDeviceFoldsIt) {
    // Given
    std::vector<float> v(65536);
    for (uint32_t i = 0; i < 65536; ++i) v[i] = bench::rightHandSide(i);
    // When
    const float folded = race::foldedSquares(v);
    // Then
    std::vector<float> parts(1024, 0.0f);
    for (uint32_t i = 0; i < 65536; ++i) parts[i / 64] = bench::mulAdd(v[i], v[i], parts[i / 64]);
    while (parts.size() > 1) {
        std::vector<float> next((parts.size() + 63) / 64, 0.0f);
        for (size_t i = 0; i < parts.size(); ++i) next[i / 64] += parts[i];
        parts = next;
    }
    float straight = 0.0f;
    for (const float e : v) straight = bench::mulAdd(e, e, straight);
    EXPECT_EQ(folded, parts[0]);
    EXPECT_NE(folded, straight);
}

#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST
// Scenario: a right-hand side and an x of other sizes than the grid are a contract violation
//   Given a grid of 8 a side, and an x of 63 elements, or a right-hand side of 63
//   When what is left over is asked for
//   Then the program dies on the assertion
TEST(RaceProblem, ARightHandSideOrAnXOfAnotherSizeDies) {
    // Given
    const std::vector<float> whole(64, 0.0f), short1(63, 0.0f);
    // When / Then
    EXPECT_DEATH((void)leftOver(whole, short1, 8), "the right-hand side and x have an element for every cell");
    EXPECT_DEATH((void)leftOver(short1, whole, 8), "the right-hand side and x have an element for every cell");
}

// Scenario: a right-hand side of nothing has no residual
//   Given a right-hand side of zeros on a grid of 8 a side
//   When the residual of an x is asked for
//   Then the program dies on the assertion
TEST(RaceProblem, ARightHandSideOfNothingHasNoResidual) {
    // Given
    const std::vector<float> none(64, 0.0f);
    // When / Then
    EXPECT_DEATH((void)race::residualOf(none, none, 8), "a residual is measured against a right-hand side");
}
#endif

}  // namespace
