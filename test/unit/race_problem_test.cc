// Unit: demo/race_problem.h, the problem the race demo solves, worked out on
// the CPU: the charges that are its right-hand side, the medium round them
// and the A it makes, the residual b - A x a device's x is held against, and
// the solvers' x in the order the device takes them
#include "demo/race_problem.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

using race::charges;
using race::leftOver;
using race::Medium;
using race::Preconditioner;
using race::Stencil;

// a * b rounded to a float, whatever the build fuses into what follows.
float product(float a, float b) {
    const volatile float p = a * b;
    return p;
}

constexpr uint32_t kSide = 16384;  // texels a side of the textures of a context such as the Radeon's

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

// Scenario: a cell on the edge of a disc is charged as two roundings place it, whatever the build fuses
//   Given a grid of 365 a side, in which the middle of the cell in row 114, column 120 is inside the first disc
//     when both squares of its distance are rounded before they are added, and outside it when one is not
//   When the charges are laid out
//   Then that cell carries the disc's charge, in a build that fuses a multiply and an add as in one that does not
TEST(RaceProblem, ACellOnTheEdgeOfADiscIsChargedAsTwoRoundingsPlaceIt) {
    // Given
    const uint32_t side = 365, row = 114, col = 120;
    const race::Charge disc = race::discs()[0];
    const float dx = (float(col) + 0.5f) / float(side) - disc.x, dy = (float(row) + 0.5f) / float(side) - disc.y;
    const float reach = disc.radius * disc.radius;
    volatile float across = dx * dx, up = dy * dy;  // each rounded, as a volatile has to hold them
    ASSERT_LT(across + up, reach);
    ASSERT_GE(std::fma(dy, dy, across), reach);
    // When
    const std::vector<float> b = charges(side);
    // Then
    EXPECT_EQ(b[size_t(row) * side + col], disc.value);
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
    EXPECT_EQ(race::residualOf(b, x, 32, kSide), 1.0);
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
    const double solved = race::residualOf(b, x, side, kSide);
    x[37] += 1.0f;
    const double moved = race::residualOf(b, x, side, kSide);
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
    const double residual = race::residualOf(b, x, side, kSide);
    // Then: what is left is b, and -4, 1, 1, 1, 1 round cell 27, none of them where b is
    EXPECT_EQ(race::normOf(b), 6.0);
    // The squares of b are added in doubles: three tenths, whose squares a float sum would round.
    const std::vector<float> tenths = {0.1f, 0.2f, 0.3f};
    EXPECT_EQ(race::normOf(tenths),
              std::sqrt(double(0.1f) * double(0.1f) + double(0.2f) * double(0.2f) + double(0.3f) * double(0.3f)));
    EXPECT_NE(race::normOf(tenths), std::sqrt(double(0.1f * 0.1f + 0.2f * 0.2f + 0.3f * 0.3f)));
    EXPECT_DOUBLE_EQ(residual, std::sqrt(36.0 + 16.0 + 4.0) / 6.0);
}

// v[i] * v[i] + sum with two roundings, as the device's reduction adds a term.
float squareAdded(const std::vector<float>& v, uint64_t i, float sum) { return bench::mulAdd(v[i], v[i], sum); }

// Numbers in no pattern, scaled by 1, 2, 4 and so on up to 2^22 and round
// again: their squares do not come to the same float in every order, which
// numbers of one size can.
std::vector<float> unevenNumbers(uint32_t n) {
    std::vector<float> v(n);
    for (uint32_t i = 0; i < n; ++i) v[i] = bench::rightHandSide(i) * std::ldexp(1.0f, int(i % 23));
    return v;
}

// Numbers in no pattern, a thousand and a thousandth of their size in turn:
// a square that is not rounded before it is added gives another sum of them.
std::vector<float> numbersAMillionApart(uint32_t n) {
    std::vector<float> v(n);
    for (uint32_t i = 0; i < n; ++i) v[i] = bench::rightHandSide(i) * (i % 2 ? 1000.0f : 0.001f);
    return v;
}

// What is left after summing `parts` 64 at a time, in runs of the index,
// until one is left. Written apart from glcb/reduce.h on purpose: the cases
// below hold foldedSquares, which folds through it, to an order they state
// themselves, and should fail if the window or the order changes.
float foldedInRuns(std::vector<float> parts) {
    while (parts.size() > 1) {
        std::vector<float> next((parts.size() + 63) / 64, 0.0f);
        for (size_t i = 0; i < parts.size(); ++i) next[i / 64] += parts[i];
        parts = next;
    }
    return parts[0];
}

// Scenario: the squares of a grid that takes 8 rows of its texture or more are summed in blocks of 8 by 8
//   Given a grid of 256 a side, 16 rows of 4096 texels, whose b - A x is numbers of sizes from 1 to 2^22 in turn
//   When the sum of their squares is taken as the device's reduction would leave it
//   Then the first stage adds each block of 8 by 8 texels row by row, every square rounded before it is added
//   And the later stages sum the 1024 blocks 64 at a time
//   And that is not the sum that runs of 64 from the first stage on give
TEST(RaceProblem, TheSquaresOfALargeGridAreSummedInBlocks) {
    // Given
    const std::vector<float> v = unevenNumbers(65536);
    // When
    const float folded = race::foldedSquares(v, kSide);
    // Then
    std::vector<float> blocks(1024, 0.0f), runs(1024, 0.0f);
    for (uint32_t g = 0; g < 1024; ++g) {
        const uint32_t corner = g / 512 * 8 * 4096 + g % 512 * 8;
        for (uint32_t dy = 0; dy < 8; ++dy)
            for (uint32_t dx = 0; dx < 8; ++dx) blocks[g] = squareAdded(v, corner + dy * 4096 + dx, blocks[g]);
    }
    for (uint32_t i = 0; i < 65536; ++i) runs[i / 64] = squareAdded(v, i, runs[i / 64]);
    EXPECT_EQ(folded, foldedInRuns(blocks));
    EXPECT_NE(folded, foldedInRuns(runs));
}

// Scenario: the squares of a grid that takes fewer than 8 rows are summed in runs
//   Given a grid of 128 a side, 4 rows of 4096 texels, whose b - A x is numbers a million apart in turn
//   When the sum of their squares is taken as the device's reduction would leave it
//   Then it is the sum folded 64 at a time in the order of the index, every square rounded before it is added
//   And that is not the sum where each square is added before it is rounded
//   And not the sum a single pass from the first to the last gives
TEST(RaceProblem, TheSquaresOfASmallGridAreSummedInRuns) {
    // Given
    const std::vector<float> v = numbersAMillionApart(16384);
    // When
    const float folded = race::foldedSquares(v, kSide);
    // Then
    std::vector<float> runs(256, 0.0f), fused(256, 0.0f);
    for (uint32_t i = 0; i < 16384; ++i) {
        runs[i / 64] = squareAdded(v, i, runs[i / 64]);
        fused[i / 64] = std::fma(v[i], v[i], fused[i / 64]);
    }
    float straight = 0.0f;
    for (uint32_t i = 0; i < 16384; ++i) straight = squareAdded(v, i, straight);
    EXPECT_EQ(folded, foldedInRuns(runs));
    EXPECT_NE(folded, foldedInRuns(fused));
    EXPECT_NE(folded, straight);
}

// Scenario: the order of the sum follows the side of the device's textures
//   Given a grid of 64 a side whose b - A x is numbers of sizes from 1 to 2^22 in turn
//   When the sum of their squares is taken on a context whose textures are 64 a side, and on one of 16384
//   Then on the first the grid takes 64 rows of 64 texels, and its squares are added in blocks of 8 by 8
//   And on the second it takes one row of 4096, and they are added in runs of the index
//   And the two sums are not the same float
TEST(RaceProblem, TheOrderOfTheSumFollowsTheSideOfTheTextures) {
    // Given
    const std::vector<float> v = unevenNumbers(4096);
    // When
    const float small = race::foldedSquares(v, 64), large = race::foldedSquares(v, kSide);
    // Then
    std::vector<float> blocks(64, 0.0f), runs(64, 0.0f);
    for (uint32_t g = 0; g < 64; ++g) {
        const uint32_t corner = g / 8 * 8 * 64 + g % 8 * 8;
        for (uint32_t dy = 0; dy < 8; ++dy)
            for (uint32_t dx = 0; dx < 8; ++dx) blocks[g] = squareAdded(v, corner + dy * 64 + dx, blocks[g]);
    }
    for (uint32_t i = 0; i < 4096; ++i) runs[i / 64] = squareAdded(v, i, runs[i / 64]);
    EXPECT_EQ(small, foldedInRuns(blocks));
    EXPECT_EQ(large, foldedInRuns(runs));
    EXPECT_NE(small, large);
}

// Scenario: the residual sums its squares as the device it is held to does
//   Given a grid of 64 a side whose b is numbers of sizes from 1 to 2^22 in turn, and an x of zeros
//   When its residual is worked out for a context whose textures are 64 a side, and for one of 16384
//   Then what is left over is b, and its size on each is the root of its squares summed in that context's order
//   And the two residuals are not the same
TEST(RaceProblem, TheResidualSumsItsSquaresAsTheDeviceDoes) {
    // Given
    const uint32_t side = 64;
    const std::vector<float> b = unevenNumbers(side * side), x(side * side, 0.0f);
    // When
    const double small = race::residualOf(b, x, side, 64), large = race::residualOf(b, x, side, kSide);
    // Then
    EXPECT_EQ(small, std::sqrt(double(race::foldedSquares(b, 64))) / race::normOf(b));
    EXPECT_EQ(large, std::sqrt(double(race::foldedSquares(b, kSide))) / race::normOf(b));
    EXPECT_NE(small, large);
}

// Scenario: in vacuum every cell has a permittivity of 1
//   Given a grid of 64 a side
//   When the permittivity of vacuum is laid out
//   Then there is an element for every cell, and each is 1
TEST(RaceProblem, InVacuumEveryCellHasAPermittivityOfOne) {
    // Given
    const uint32_t side = 64;
    // When
    const std::vector<float> e = race::permittivity(side, Medium::Vacuum);
    // Then
    EXPECT_EQ(e, std::vector<float>(side * side, 1.0f));
}

// Scenario: a slab of water crosses the grid through its middle
//   Given a grid of 64 a side
//   When the permittivity of the slab is laid out
//   Then the 10 rows whose middles are between 0.42 and 0.58 of the side are water, 80, from edge to edge
//   And every other cell is 1
TEST(RaceProblem, ASlabOfWaterCrossesTheGridThroughItsMiddle) {
    // Given
    const uint32_t side = 64;
    // When
    const std::vector<float> e = race::permittivity(side, Medium::Slab);
    // Then
    ASSERT_EQ(e.size(), size_t(side) * side);
    EXPECT_EQ(race::kWater, 80.0f);
    for (uint32_t row = 0; row < side; ++row)
        for (uint32_t col = 0; col < side; ++col)
            EXPECT_EQ(e[size_t(row) * side + col], row >= 27 && row <= 36 ? 80.0f : 1.0f) << row << ", " << col;
}

// Scenario: the slab holds the middle charge and no other
//   Given a grid of 256 a side, its charges and the slab
//   When the charged cells inside the water are looked at
//   Then all of them are -1, the middle disc's, and there are as many as that disc has cells
TEST(RaceProblem, TheSlabHoldsTheMiddleChargeAndNoOther) {
    // Given
    const uint32_t side = 256;
    const std::vector<float> b = charges(side), e = race::permittivity(side, Medium::Slab);
    // When
    size_t inWater = 0, outside = 0;
    for (size_t i = 0; i < b.size(); ++i) {
        if (b[i] == 0.0f) continue;
        if (e[i] == race::kWater) {
            EXPECT_EQ(b[i], -1.0f) << i;
            ++inWater;
        } else {
            ++outside;
        }
    }
    // Then: the middle disc's radius is 0.026 of the side, about 6.7 cells: some 140 cells
    const double area = 3.14159265 * 0.026 * 0.026 * side * side;
    EXPECT_NEAR(double(inWater), area, area / 10.0);
    EXPECT_GT(outside, 4 * inWater);
}

// Scenario: a face between two cells is the harmonic mean of their permittivities, and beyond the edge the cell's own
//   Given a grid of 3 a side whose middle cell is water, the cell right of it 5 and every other cell 1
//   When A's stencil is made of it
//   Then the middle cell's faces to the left, below and above are 2 * 80 * 1 / 81 and to the right 2 * 80 * 5 / 85,
//     each worked out in doubles and rounded once
//   And a corner cell's faces are all 1: two to cells of 1, two beyond the edge, where its own is 1
//   And the faces are four a cell, to the left, right, below and above
TEST(RaceProblem, AFaceIsTheHarmonicMeanOfTheTwoCellsAndBeyondTheEdgeTheCellsOwn) {
    // Given
    const uint32_t side = 3;
    std::vector<float> e(9, 1.0f);
    e[4] = 80.0f;
    e[5] = 5.0f;
    // When
    const Stencil a = race::stencil(side, e);
    // Then
    ASSERT_EQ(a.side, side);
    ASSERT_EQ(a.faces.size(), 36u);
    const float toWater = float(2.0 * 80.0 / 81.0), toFive = float(2.0 * 80.0 * 5.0 / 85.0);
    EXPECT_EQ(race::face(80.0f, 1.0f), toWater);
    EXPECT_EQ(race::face(80.0f, 5.0f), toFive);
    EXPECT_EQ(a.faces[4 * 4 + 0], toWater);
    EXPECT_EQ(a.faces[4 * 4 + 1], toFive);
    EXPECT_EQ(a.faces[4 * 4 + 2], toWater);
    EXPECT_EQ(a.faces[4 * 4 + 3], toWater);
    for (int f = 0; f < 4; ++f) EXPECT_EQ(a.faces[f], 1.0f) << f;
    EXPECT_EQ(a.faces[4 * 3 + 1], toWater);  // the cell left of the water, to its right
    EXPECT_EQ(a.faces[4 * 5 + 0], toFive);   // the cell of 5, to its left
    EXPECT_EQ(a.faces[4 * 5 + 1], 5.0f);     // and beyond the edge
}

// Scenario: the diagonal is the four faces added in their order, and Jacobi's preconditioner is one over it
//   Given a grid of 3 a side whose middle cell and the one left of it are 3e7, and the three other neighbours 0.5,
//     so that the middle's faces are 3e7 to the left and 1 to the right, below and above
//   When A's stencil is made of it
//   Then the middle's diagonal is ((3e7 + 1) + 1) + 1, each sum rounded: 3e7, where 3e7 + (1 + 1 + 1) is 30000004
//   And its inverse is 1 over that, rounded once
TEST(RaceProblem, TheDiagonalIsTheFacesAddedInTheirOrderAndItsInverseIsJacobis) {
    // Given
    const uint32_t side = 3;
    std::vector<float> e(9, 1.0f);
    e[4] = e[3] = 3e7f;
    e[5] = e[1] = e[7] = 0.5f;
    // When
    const Stencil a = race::stencil(side, e);
    // Then
    ASSERT_EQ(a.faces[4 * 4 + 0], 3e7f);
    for (int f = 1; f < 4; ++f) ASSERT_EQ(a.faces[4 * 4 + f], 1.0f) << f;
    EXPECT_EQ(a.diagonal[4], 3e7f);
    EXPECT_EQ(3e7f + (1.0f + 1.0f + 1.0f), 30000004.0f);
    EXPECT_EQ(a.inverse[4], 1.0f / 3e7f);
    for (uint32_t i = 0; i < 9; ++i) {
        EXPECT_EQ(a.diagonal[i], ((a.faces[4 * i] + a.faces[4 * i + 1]) + a.faces[4 * i + 2]) + a.faces[4 * i + 3]) << i;
        EXPECT_EQ(a.inverse[i], 1.0f / a.diagonal[i]) << i;
    }
}

// Scenario: in vacuum A's stencil is the race's A, and so is what it leaves over
//   Given a grid of 64 a side in vacuum, its charges and an x of numbers of very different sizes
//   When A's stencil is made of it, and b - A x is worked out with it
//   Then every face is 1, the diagonal 4 and its inverse a quarter
//   And b - A x is what the race's A leaves, to the bit
TEST(RaceProblem, InVacuumTheStencilIsTheRacesA) {
    // Given
    const uint32_t side = 64;
    const std::vector<float> b = charges(side), x = unevenNumbers(side * side);
    // When
    const Stencil a = race::stencil(side, Medium::Vacuum);
    const std::vector<float> left = leftOver(b, x, a);
    // Then
    EXPECT_EQ(a.faces, std::vector<float>(4 * side * side, 1.0f));
    EXPECT_EQ(a.diagonal, std::vector<float>(side * side, 4.0f));
    EXPECT_EQ(a.inverse, std::vector<float>(side * side, 0.25f));
    EXPECT_EQ(left, leftOver(b, x, side));
}

// Scenario: in a medium what is left over rounds every product before it is taken away
//   Given a grid of 3 a side whose middle cell is water and the cell right of it 5, and an x of uneven numbers
//   When b - A x is worked out in the middle cell
//   Then it is b - ((((diagonal x - left x) - right x) - below x) - above x), each product rounded before it is taken away
//   And that is not what each product fused into its subtraction gives
TEST(RaceProblem, InAMediumWhatIsLeftOverRoundsEveryProductBeforeItIsTakenAway) {
    // Given
    const uint32_t side = 3;
    std::vector<float> e(9, 1.0f);
    e[4] = 80.0f;
    e[5] = 5.0f;
    const Stencil a = race::stencil(side, e);
    std::vector<float> b(9, 0.0f), x = {0.0f, 0.7f, 0.0f, 0.1f, 1.3f, 2.9f, 0.0f, 0.3f, 0.0f};
    b[4] = 0.6f;
    // When
    const std::vector<float> left = leftOver(b, x, a);
    // Then
    const float* k = &a.faces[16];
    float applied = product(a.diagonal[4], x[4]);
    applied = applied - product(k[0], x[3]);
    applied = applied - product(k[1], x[5]);
    applied = applied - product(k[2], x[1]);
    applied = applied - product(k[3], x[7]);
    const float fused =
        std::fma(-k[3], x[7], std::fma(-k[2], x[1], std::fma(-k[1], x[5], std::fma(-k[0], x[3], a.diagonal[4] * x[4]))));
    EXPECT_EQ(left[4], b[4] - applied);
    EXPECT_NE(b[4] - applied, b[4] - fused);
}

// Scenario: a Jacobi step in a medium adds b and the four neighbours' shares in order, and multiplies by the inverse
//   Given a grid of 3 a side whose middle cell is water and the cell right of it 5, and a right-hand side of uneven numbers
//   When Jacobi takes one step from zero, and then two
//   Then after one, x is b times the inverse of the diagonal
//   And after two, the middle is ((((b + left x) + right x) + below x) + above x) times its inverse, each product rounded
TEST(RaceProblem, AJacobiStepInAMediumAddsTheNeighboursSharesInOrder) {
    // Given
    const uint32_t side = 3;
    std::vector<float> e(9, 1.0f);
    e[4] = 80.0f;
    e[5] = 5.0f;
    const Stencil a = race::stencil(side, e);
    const std::vector<float> b = {0.3f, -0.7f, 0.1f, 1.1f, 0.6f, -1.9f, 0.2f, 0.5f, -0.4f};
    // When
    const std::vector<float> one = race::relaxed(b, a, 1), two = race::relaxed(b, a, 2);
    // Then
    for (uint32_t i = 0; i < 9; ++i) EXPECT_EQ(one[i], product(b[i], a.inverse[i])) << i;
    const float* k = &a.faces[16];
    float sum = b[4] + product(k[0], one[3]);
    sum = sum + product(k[1], one[5]);
    sum = sum + product(k[2], one[1]);
    sum = sum + product(k[3], one[7]);
    EXPECT_EQ(two[4], product(sum, a.inverse[4]));
}

// Scenario: in vacuum the race's Jacobi steps and conjugate gradients are the benchmark's
//   Given the benchmark's right-hand side on a grid of 64 a side, in vacuum
//   When Jacobi takes 9 steps and conjugate gradients 30 iterations by the race's reference
//   Then both x are the benchmark's reference's, to the bit
TEST(RaceProblem, InVacuumTheRacesSolversAreTheBenchmarks) {
    // Given
    const uint32_t side = 64, n = side * side;
    const std::vector<float> b = bench::detail::rightHandSides(n);
    const Stencil a = race::stencil(side, Medium::Vacuum);
    // When
    const std::vector<float> relaxed = race::relaxed(b, a, 9),
                             cg = race::conjugate(b, a, 30, Preconditioner::None, kSide);
    // Then
    EXPECT_EQ(relaxed, bench::relaxed(n, 9));
    EXPECT_EQ(cg, bench::conjugate(n, 30, bench::Leeway{}, kSide));
}

// Scenario: in vacuum Jacobi's preconditioner changes nothing
//   Given the charges on a grid of 64 a side, in vacuum, where every diagonal is 4
//   When conjugate gradients take 60 iterations with Jacobi's preconditioner and 60 without
//   Then the two x are the same to the bit: a quarter of r is r scaled by a power of two, which every rounding keeps
TEST(RaceProblem, InVacuumJacobisPreconditionerChangesNothing) {
    // Given
    const uint32_t side = 64;
    const std::vector<float> b = charges(side);
    const Stencil a = race::stencil(side, Medium::Vacuum);
    // When
    const std::vector<float> with = race::conjugate(b, a, 60, Preconditioner::Jacobi, kSide),
                             without = race::conjugate(b, a, 60, Preconditioner::None, kSide);
    // Then
    EXPECT_EQ(with, without);
    EXPECT_NE(with, race::conjugate(b, a, 59, Preconditioner::Jacobi, kSide));
}

// Scenario: across the slab Jacobi's preconditioner leaves conjugate gradients far behind
//   Given the charges on a grid of 64 a side, crossed by the slab of water
//   When conjugate gradients take 100 iterations with Jacobi's preconditioner and 100 without
//   Then with it they leave less than a hundredth of b, and without it more than a tenth
TEST(RaceProblem, AcrossTheSlabJacobisPreconditionerLeavesConjugateGradientsFarBehind) {
    // Given
    const uint32_t side = 64;
    const std::vector<float> b = charges(side);
    const Stencil a = race::stencil(side, Medium::Slab);
    // When
    const std::vector<float> with = race::conjugate(b, a, 100, Preconditioner::Jacobi, kSide),
                             without = race::conjugate(b, a, 100, Preconditioner::None, kSide);
    // Then
    EXPECT_LT(race::residualOf(b, with, a, kSide), 1e-2);
    EXPECT_GT(race::residualOf(b, without, a, kSide), 0.1);
}

#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST
// Scenario: a permittivity that is not above zero, or not one for every cell, is a contract violation
//   Given a grid of 4 a side, and permittivities of 15 cells, or of 16 with a 0 or a NaN among them
//   When A's stencil is made of them
//   Then the program dies on the assertion
TEST(RaceProblem, APermittivityNotAboveZeroOrNotForEveryCellDies) {
    // Given
    const std::vector<float> short1(15, 1.0f);
    std::vector<float> zero(16, 1.0f), nan(16, 1.0f);
    zero[5] = 0.0f;
    nan[5] = std::nanf("");
    // When / Then
    EXPECT_DEATH((void)race::stencil(4, short1), "a permittivity for every cell");
    EXPECT_DEATH((void)race::stencil(4, zero), "a permittivity is above zero");
    EXPECT_DEATH((void)race::stencil(4, nan), "a permittivity is above zero");
}

// Scenario: a right-hand side of another size than the stencil's grid is a contract violation
//   Given the stencil of a grid of 8 a side, and a right-hand side or an x of 63 elements
//   When what is left over, Jacobi's steps or conjugate gradients are asked for
//   Then the program dies on the assertion
TEST(RaceProblem, ARightHandSideOfAnotherSizeThanTheStencilsDies) {
    // Given
    const Stencil a = race::stencil(8, Medium::Vacuum);
    const std::vector<float> whole(64, 0.0f), short1(63, 0.0f);
    // When / Then
    EXPECT_DEATH((void)leftOver(whole, short1, a), "the right-hand side and x have an element for every cell");
    EXPECT_DEATH((void)leftOver(short1, whole, a), "the right-hand side and x have an element for every cell");
    EXPECT_DEATH((void)race::relaxed(short1, a, 2), "a right-hand side for every cell");
    EXPECT_DEATH((void)race::conjugate(short1, a, 2, Preconditioner::Jacobi, kSide), "a right-hand side for every cell");
}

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
    EXPECT_DEATH((void)race::residualOf(none, none, 8, kSide), "a residual is measured against a right-hand side");
}
#endif

}  // namespace
