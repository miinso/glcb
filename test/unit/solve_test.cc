// Unit: bench/solve.h, the solve stories: what Jacobi steps and conjugate
// gradient iterations leave of a Poisson problem, worked out on the CPU, and
// how a device's result is judged against it
#include "bench/solve.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace {

using bench::conjugate;
using bench::Drift;
using bench::judgeSolve;
using bench::kCgUlpsOfLargest;
using bench::kSolveSteps;
using bench::Leeway;
using bench::relaxed;
using bench::rightHandSide;
using bench::Solver;

// The largest |b - A x| over the grid of n elements, in doubles, and the largest |b|.
double residual(const std::vector<float>& x, uint32_t n) {
    const uint32_t side = bench::sideOf(n);
    double worst = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t col = i % side, row = i / side;
        double ax = 4.0 * double(x[i]);
        if (col > 0) ax -= double(x[i - 1]);
        if (col < side - 1) ax -= double(x[i + 1]);
        if (row > 0) ax -= double(x[i - side]);
        if (row < side - 1) ax -= double(x[i + side]);
        worst = std::max(worst, std::fabs(double(rightHandSide(i)) - ax));
    }
    return worst;
}

float after(float v, int ulps) {
    for (int i = 0; i < ulps; ++i) v = std::nextafter(v, std::numeric_limits<float>::infinity());
    return v;
}

// x after `steps` conjugate gradient iterations over n unknowns, written out
// here with every product rounded before it is added and the dot product
// handed in.
template <class Dot>
std::vector<float> iterated(uint32_t n, uint32_t steps, Dot dot) {
    const uint32_t side = bench::sideOf(n);
    std::vector<float> x(n, 0.0f), r(n), p(n), q(n);
    for (uint32_t i = 0; i < n; ++i) r[i] = p[i] = rightHandSide(i);
    float rr = dot(r, r);
    for (uint32_t k = 0; k < steps; ++k) {
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t col = i % side, row = i / side;
            q[i] = 4.0f * p[i] - (col > 0 ? p[i - 1] : 0.0f) - (col < side - 1 ? p[i + 1] : 0.0f) -
                   (row > 0 ? p[i - side] : 0.0f) - (row < side - 1 ? p[i + side] : 0.0f);
        }
        const float alpha = rr / dot(p, q);
        for (uint32_t i = 0; i < n; ++i) {
            x[i] = bench::mulAdd(alpha, p[i], x[i]);
            r[i] = bench::mulAdd(-alpha, q[i], r[i]);
        }
        const float next = dot(r, r), beta = next / rr;
        for (uint32_t i = 0; i < n; ++i) p[i] = bench::mulAdd(beta, p[i], r[i]);
        rr = next;
    }
    return x;
}

// Scenario: the right-hand side is in no pattern
//   Given the first 65536 elements of the right-hand side
//   When they are looked at
//   Then each is in [-0.5, 0.5), made from the number a counted story starts its element from
//   And hardly any two are the same, they are as often below zero as above, and no run of them rises or falls for long
TEST(Solve, TheRightHandSideIsInNoPattern) {
    // Given
    const uint32_t n = 65536;
    // When
    std::set<float> seen;
    double sum = 0;
    uint32_t longestRise = 0, rise = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const float b = rightHandSide(i);
        ASSERT_GE(b, -0.5f);
        ASSERT_LT(b, 0.5f);
        ASSERT_EQ(b, float(bench::countStart(i) >> 8) / 16777216.0f - 0.5f);
        seen.insert(b);
        sum += double(b);
        rise = i > 0 && b > rightHandSide(i - 1) ? rise + 1 : 0;
        longestRise = std::max(longestRise, rise);
    }
    // Then
    EXPECT_GT(seen.size(), size_t(65000));
    EXPECT_LT(std::fabs(sum / n), 0.01);
    EXPECT_LT(longestRise, 12u);
}

// Scenario: the unknowns are a square grid
//   Given 1, 1024 and 1048576 elements
//   When the side of their grid is asked for
//   Then it is 1, 32 and 1024
TEST(Solve, TheUnknownsAreASquareGrid) {
    // Given / When
    const uint32_t one = bench::sideOf(1), small = bench::sideOf(1024), large = bench::sideOf(1u << 20);
    // Then
    EXPECT_EQ(one, 1u);
    EXPECT_EQ(small, 32u);
    EXPECT_EQ(large, 1024u);
    EXPECT_EQ(bench::sideOf(1u << 22), 2048u);
}

// Scenario: no steps leave the start
//   Given a grid of 16 elements
//   When no step of either solver is taken
//   Then every element is zero
TEST(Solve, NoStepsLeaveTheStart) {
    // Given
    const uint32_t n = 16;
    // When
    const std::vector<float> jacobi = relaxed(n, 0), cg = conjugate(n, 0);
    // Then
    EXPECT_EQ(jacobi, std::vector<float>(n, 0.0f));
    EXPECT_EQ(cg, std::vector<float>(n, 0.0f));
}

// Scenario: one relaxation from zero is a quarter of the right-hand side
//   Given a grid of 16 elements, with x at zero
//   When one Jacobi step is taken
//   Then every element is a quarter of its right-hand side
TEST(Solve, OneRelaxationFromZeroIsAQuarterOfTheRightHandSide) {
    // Given
    const uint32_t n = 16;
    // When
    const std::vector<float> x = relaxed(n, 1);
    // Then
    ASSERT_EQ(x.size(), size_t(n));
    for (uint32_t i = 0; i < n; ++i) EXPECT_EQ(x[i], rightHandSide(i) * 0.25f) << i;
}

// Scenario: a relaxation adds an element's neighbours to its right-hand side
//   Given a grid of 2 by 2, whose elements each have one neighbour beside them and one above or below
//   When two Jacobi steps are taken
//   Then each element is a quarter of: its right-hand side, plus the neighbour to its left, to its right,
//     below and above, in that order, as they were after the first step, with zero where the grid ends
TEST(Solve, ARelaxationAddsAnElementsNeighbours) {
    // Given
    const uint32_t n = 4;
    const float b0 = rightHandSide(0), b1 = rightHandSide(1), b2 = rightHandSide(2), b3 = rightHandSide(3);
    const float first[4] = {b0 * 0.25f, b1 * 0.25f, b2 * 0.25f, b3 * 0.25f};
    // When
    const std::vector<float> x = relaxed(n, 2);
    // Then
    //   2 3      the grid, by element
    //   0 1
    EXPECT_EQ(x[0], ((((b0 + 0.0f) + first[1]) + 0.0f) + first[2]) * 0.25f);
    EXPECT_EQ(x[1], ((((b1 + first[0]) + 0.0f) + 0.0f) + first[3]) * 0.25f);
    EXPECT_EQ(x[2], ((((b2 + 0.0f) + first[3]) + first[0]) + 0.0f) * 0.25f);
    EXPECT_EQ(x[3], ((((b3 + first[2]) + 0.0f) + first[1]) + 0.0f) * 0.25f);
}

// Scenario: the first conjugate gradient iteration goes along the right-hand side
//   Given a grid of 16 elements: from zero the residual and the first direction are the right-hand side b
//   When one iteration is taken
//   Then x is alpha b, where alpha is b.b over b.Ab, each product rounded to a float before it is added
TEST(Solve, TheFirstConjugateGradientIterationGoesAlongTheRightHandSide) {
    // Given
    const uint32_t n = 16, side = 4;
    std::vector<float> b(n), ab(n);
    for (uint32_t i = 0; i < n; ++i) b[i] = rightHandSide(i);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t col = i % side, row = i / side;
        ab[i] = 4.0f * b[i] - (col > 0 ? b[i - 1] : 0.0f) - (col < side - 1 ? b[i + 1] : 0.0f) -
                (row > 0 ? b[i - side] : 0.0f) - (row < side - 1 ? b[i + side] : 0.0f);
    }
    float bb = 0.0f, bab = 0.0f;  // 16 terms: one window, added in order
    for (uint32_t i = 0; i < n; ++i) {
        bb = bench::mulAdd(b[i], b[i], bb);
        bab = bench::mulAdd(b[i], ab[i], bab);
    }
    const float alpha = bb / bab;
    // When
    const std::vector<float> x = conjugate(n, 1);
    // Then
    ASSERT_EQ(x.size(), size_t(n));
    for (uint32_t i = 0; i < n; ++i) EXPECT_EQ(x[i], bench::mulAdd(alpha, b[i], 0.0f)) << i;
    EXPECT_GT(alpha, 0.0f);
}

// Scenario: conjugate gradients solve a small system, and Jacobi gets there slowly
//   Given a grid of 8 by 8
//   When 40 iterations of conjugate gradients are taken, and 40 Jacobi steps
//   Then what conjugate gradients leave of b - A x is below a hundred-thousandth
//   And Jacobi leaves a thousand times as much, though less than it started with
TEST(Solve, ConjugateGradientsSolveASmallSystem) {
    // Given
    const uint32_t n = 64, steps = 40;
    // When
    const double cg = residual(conjugate(n, steps), n), jacobi = residual(relaxed(n, steps), n);
    // Then
    EXPECT_LT(cg, 1e-5);
    EXPECT_GT(jacobi, 1000 * cg);
    EXPECT_LT(jacobi, residual(std::vector<float>(n, 0.0f), n));
}

// Scenario: a solve has more than one window of terms in its dot products
//   Given a grid of 32 by 32: 1024 terms, 16 windows of 64, folded again into one
//   When 16 iterations are taken
//   Then x is, to the bit, what the iterations give with each dot product folded 64 terms at a time
//   And not what a dot product added in one run gives, though that is within what is allowed:
//     the fold is part of the reference
TEST(Solve, TheDotProductsAreFoldedAsTheDeviceFoldsThem) {
    // Given
    const uint32_t n = 1024;
    const auto rounded = [](float a, float b) { return bench::mulAdd(a, b, 0.0f); };
    const auto inWindows = [&](const std::vector<float>& a, const std::vector<float>& b) {
        return glcb::reduce::folded<float>(n, 64, [&](uint32_t i) { return rounded(a[i], b[i]); });
    };
    const auto inOneRun = [&](const std::vector<float>& a, const std::vector<float>& b) {
        float sum = 0.0f;
        for (uint32_t i = 0; i < n; ++i) sum += rounded(a[i], b[i]);
        return sum;
    };
    // When
    const std::vector<float> x = conjugate(n, kSolveSteps);
    // Then
    EXPECT_EQ(x, iterated(n, kSolveSteps, inWindows));
    const std::vector<float> oneRun = iterated(n, kSolveSteps, inOneRun);
    EXPECT_NE(x, oneRun);
    EXPECT_EQ(bench::judgeToLargest("x", oneRun, x, kCgUlpsOfLargest).wrong, "");
}

// Scenario: the dot products of a grid that takes rows of a texture are folded in blocks
//   Given a grid of 256 by 256: 65536 terms, which lie in a texture as 16 rows of 4096
//   When 16 iterations are taken
//   Then x is, to the bit, what the iterations give with each dot product folded as glcb::reduce folds 65536
//     terms: 8 by 8 blocks of those rows first
//   And not what runs of 64 along the index give, which is how a grid of one row is folded
TEST(Solve, TheDotProductsOfALargeGridAreFoldedInBlocks) {
    // Given
    const uint32_t n = 65536;
    const auto rounded = [](float a, float b) { return bench::mulAdd(a, b, 0.0f); };
    const auto inBlocks = [&](const std::vector<float>& a, const std::vector<float>& b) {
        return glcb::reduce::folded<float>(n, 64, [&](uint32_t i) { return rounded(a[i], b[i]); });
    };
    const auto inRuns = [&](const std::vector<float>& a, const std::vector<float>& b) {
        std::vector<float> runs(n / 64, 0.0f);
        for (uint32_t i = 0; i < n; ++i) runs[i / 64] += rounded(a[i], b[i]);
        return glcb::reduce::folded<float>(n / 64, 64, [&](uint32_t i) { return runs[i]; });
    };
    ASSERT_EQ(glcb::reduce::windows(n, 64).side, 8u);
    // When
    const std::vector<float> x = conjugate(n, kSolveSteps);
    // Then
    EXPECT_EQ(x, iterated(n, kSolveSteps, inBlocks));
    EXPECT_NE(x, iterated(n, kSolveSteps, inRuns));
}

// Scenario: the dot products follow the rows of the context the solve ran in
//   Given a grid of 256 by 256, and a context whose textures are 1024 a side: 65536 terms in 64 rows of 1024
//   When 16 iterations are taken as that context folds them
//   Then x is, to the bit, what the iterations give with each dot product folded as glcb::reduce folds 65536
//     terms for textures of 1024 a side
//   And not the x of a context with rows of 4096, which is the one taken when no side is given
//   And the reference of a solver says the same of both
TEST(Solve, TheDotProductsFollowTheRowsOfTheContext) {
    // Given
    const uint32_t n = 65536, side = 1024;
    const auto rounded = [](float a, float b) { return bench::mulAdd(a, b, 0.0f); };
    const auto inRowsOf1024 = [&](const std::vector<float>& a, const std::vector<float>& b) {
        return glcb::reduce::folded<float>(n, 64, [&](uint32_t i) { return rounded(a[i], b[i]); }, side);
    };
    ASSERT_EQ(glcb::reduce::windows(n, 64, side).row, 1024u);
    // When
    const std::vector<float> x = conjugate(n, kSolveSteps, Leeway{}, side);
    // Then
    EXPECT_EQ(x, iterated(n, kSolveSteps, inRowsOf1024));
    EXPECT_NE(x, conjugate(n, kSolveSteps));
    EXPECT_EQ(conjugate(n, kSolveSteps), conjugate(n, kSolveSteps, Leeway{}, glcb::kernel::kMaxRow));
    EXPECT_EQ(bench::solved(Solver::Cg, n, kSolveSteps, side), x);
    EXPECT_EQ(judgeSolve(Solver::Cg, n, x, 0, side).worst, 0u);
    EXPECT_NE(judgeSolve(Solver::Cg, n, x, 0).worst, 0u);
    EXPECT_EQ(bench::solved(Solver::Relax, n, kSolveSteps, side), relaxed(n, kSolveSteps));
}

// Scenario: a relaxation adds in the order the kernel does
//   Given a grid of 32 by 32 after one Jacobi step
//   When a second is taken
//   Then every element away from the edge is b, then its left, right, lower and upper neighbour added in that
//     order, times a quarter
//   And for some of them another order would have rounded otherwise
TEST(Solve, ARelaxationAddsInTheOrderTheKernelDoes) {
    // Given
    const uint32_t n = 1024, side = 32;
    const std::vector<float> first = relaxed(n, 1);
    // When
    const std::vector<float> second = relaxed(n, 2);
    // Then
    uint32_t orderMatters = 0;
    for (uint32_t row = 1; row < side - 1; ++row) {
        for (uint32_t col = 1; col < side - 1; ++col) {
            const uint32_t i = row * side + col;
            const float b = rightHandSide(i), l = first[i - 1], r = first[i + 1], d = first[i - side], u = first[i + side];
            EXPECT_EQ(second[i], ((((b + l) + r) + d) + u) * 0.25f) << i;
            if (((((b + l) + r) + d) + u) != ((((l + r) + d) + u) + b)) ++orderMatters;
        }
    }
    EXPECT_GT(orderMatters, 0u);
}

// Scenario: a driver's division lands above and below the rounded quotient in turn
//   Given a division two floats off, and one that is not off
//   When 1 is divided by 3 three times by the first, and once by the second
//   Then the quotients are two floats above a third, two below, and two above again
//   And the second gives the rounded quotient
TEST(Solve, ADivisionLandsAboveAndBelowInTurn) {
    // Given
    bench::Division off{2}, exact{};
    const float third = 1.0f / 3.0f;
    const float above = after(third, 2);
    const float below = std::nextafter(std::nextafter(third, 0.0f), 0.0f);
    // When
    const float a = off(1.0f, 3.0f), b = off(1.0f, 3.0f), c = off(1.0f, 3.0f);
    // Then
    EXPECT_EQ(a, above);
    EXPECT_EQ(b, below);
    EXPECT_EQ(c, above);
    EXPECT_EQ(exact(1.0f, 3.0f), third);
    EXPECT_LT(below, third);
    EXPECT_GT(above, third);
}

// Scenario: each thing a driver may do differently changes the bits
//   Given 16 iterations on a grid of 32 by 32
//   When the dot products fuse each product into its addition, when the updates of x, r and p do,
//     and when every division lands one float beside the rounded quotient
//   Then each gives another x than the reference: the leeway is something to be measured
TEST(Solve, EachThingADriverMayDoDifferentlyChangesTheBits) {
    // Given
    const uint32_t n = 1024;
    const std::vector<float> reference = conjugate(n, kSolveSteps);
    // When
    Leeway dots, updates, divisions;
    dots.fuseDots = true;
    updates.fuseUpdates = true;
    divisions.divisionUlps = 1;
    // Then
    EXPECT_NE(conjugate(n, kSolveSteps, dots), reference);
    EXPECT_NE(conjugate(n, kSolveSteps, updates), reference);
    EXPECT_NE(conjugate(n, kSolveSteps, divisions), reference);
    EXPECT_EQ(conjugate(n, kSolveSteps, Leeway{}), reference);
}

// Scenario: the first iteration tells the two fusings apart
//   Given one iteration on a grid of 32 by 32, where x starts from zero
//   When the updates fuse their products, and when the dot products do
//   Then fused updates leave x as the reference has it: a product added to zero is rounded once either way
//   And fused dot products give another alpha, and so another x
TEST(Solve, TheFirstIterationTellsTheTwoFusingsApart) {
    // Given
    const uint32_t n = 1024;
    const std::vector<float> reference = conjugate(n, 1);
    // When
    Leeway dots, updates;
    dots.fuseDots = true;
    updates.fuseUpdates = true;
    // Then
    EXPECT_EQ(conjugate(n, 1, updates), reference);
    EXPECT_NE(conjugate(n, 1, dots), reference);
}

// Scenario: what a driver may do differently stays far inside what is allowed
//   Given a solve of 16 iterations on grids of 32 by 32 and of 256 by 256
//   When it is worked out with every product fused into its addition and every division 8 floats off,
//     more than any driver is allowed
//   Then x is off, but by no more than 64 ulps of its largest element: a quarter of what is allowed
//   And it is judged right
TEST(Solve, WhatADriverMayDoDifferentlyStaysFarInsideWhatIsAllowed) {
    for (const uint32_t n : {1024u, 65536u}) {
        // Given
        Leeway all;
        all.fuseDots = all.fuseUpdates = true;
        all.divisionUlps = 8;
        // When
        const Drift drift = judgeSolve(Solver::Cg, n, conjugate(n, kSolveSteps, all), 0);
        // Then
        EXPECT_EQ(drift.wrong, "") << n;
        EXPECT_GT(drift.off, n / 2) << n;
        EXPECT_GT(drift.worst, 0u) << n;
        EXPECT_LE(drift.worst, kCgUlpsOfLargest / 4) << n;
    }
}

// Scenario: a division by the reciprocal is a leeway of its own
//   Given a pair of numbers whose quotient by the reciprocal is not the rounded one
//   When a division that goes by the reciprocal divides them, and 16 iterations on 32 by 32 divide so
//   Then the quotient is the product with the rounded reciprocal
//   And x is another than the reference's, though judged right
TEST(Solve, ADivisionByTheReciprocalIsALeewayOfItsOwn) {
    // Given
    float a = 1.0f;
    const float b = 3.0f;
    while (bench::quotientByReciprocal(a, b) == a / b) a += 1.0f;
    bench::Division byReciprocal{0, false, true};
    Leeway reciprocal;
    reciprocal.reciprocal = true;
    // When
    const float quotient = byReciprocal(a, b);
    const std::vector<float> x = conjugate(1024, kSolveSteps, reciprocal);
    // Then
    EXPECT_EQ(quotient, bench::quotientByReciprocal(a, b));
    EXPECT_NE(quotient, a / b);
    EXPECT_NE(x, conjugate(1024, kSolveSteps));
    EXPECT_EQ(judgeSolve(Solver::Cg, 1024, x, 0).wrong, "");
}

// Scenario: the ways a CPU might round an iteration are every combination of three choices
//   Given the roundings a device's solve is held against
//   When they are listed, and each solves a grid of 32 by 32
//   Then there are eight, the first the reference's own
//   And each has a name and an x of its own
TEST(Solve, TheRoundingsAreEveryCombinationOfThreeChoices) {
    // Given / When
    const std::vector<bench::Rounding> roundings = bench::roundings();
    std::set<std::string> names;
    std::set<std::vector<float>> solutions;
    for (const bench::Rounding& rounding : roundings) {
        names.insert(rounding.name);
        solutions.insert(conjugate(1024, kSolveSteps, rounding.leeway));
    }
    // Then
    ASSERT_EQ(roundings.size(), 8u);
    EXPECT_EQ(roundings[0].name, "every operation rounded");
    EXPECT_EQ(conjugate(1024, kSolveSteps, roundings[0].leeway), conjugate(1024, kSolveSteps));
    EXPECT_EQ(roundings[1].name, "quotients by the reciprocal");
    EXPECT_EQ(roundings[2].name, "fused updates");
    EXPECT_EQ(roundings[4].name, "fused dot products");
    EXPECT_EQ(roundings[7].name, "quotients by the reciprocal, fused updates, fused dot products");
    EXPECT_TRUE(roundings[7].leeway.reciprocal && roundings[7].leeway.fuseUpdates && roundings[7].leeway.fuseDots);
    EXPECT_EQ(roundings[7].leeway.divisionUlps, 0u);
    EXPECT_EQ(names.size(), 8u);
    EXPECT_EQ(solutions.size(), 8u);
}

// Scenario: a solve is no distance from the rounding it took, and some from every other
//   Given a solve of 16 iterations on 32 by 32 worked out with each of the roundings in turn
//   When its distance from every rounding is taken, in ulps of the largest element
//   Then it is 0 from its own and more from each of the others: the distances tell which it took
TEST(Solve, ASolveIsNoDistanceFromTheRoundingItTook) {
    const std::vector<bench::Rounding> roundings = bench::roundings();
    for (size_t took = 0; took < roundings.size(); ++took) {
        // Given
        const std::vector<float> x = conjugate(1024, kSolveSteps, roundings[took].leeway);
        // When
        const std::vector<bench::Distance> distances = bench::ulpsFromEach(1024, x, kSolveSteps);
        // Then
        ASSERT_EQ(distances.size(), roundings.size());
        for (size_t other = 0; other < distances.size(); ++other) {
            EXPECT_EQ(distances[other].from, roundings[other].name);
            if (other == took) EXPECT_EQ(distances[other].ulps, 0u) << roundings[took].name;
            else EXPECT_GT(distances[other].ulps, 0u) << roundings[took].name << " from " << roundings[other].name;
        }
    }
}

// Scenario: the distances are those of the iterations the solve took
//   Given the reference's solve of 15 iterations on 32 by 32
//   When its distances are taken from solves of 15 iterations, and from solves of 16
//   Then the first of them is 0 for 15 and far more than a rounding makes for 16
TEST(Solve, TheDistancesAreThoseOfTheIterationsTheSolveTook) {
    // Given
    const std::vector<float> x = conjugate(1024, kSolveSteps - 1);
    // When
    const std::vector<bench::Distance> same = bench::ulpsFromEach(1024, x, kSolveSteps - 1);
    const std::vector<bench::Distance> another = bench::ulpsFromEach(1024, x, kSolveSteps);
    // Then
    EXPECT_EQ(same[0].ulps, 0u);
    EXPECT_GT(another[0].ulps, 1000u);
}

// Scenario: the distances are said a line a rounding
//   Given the distances of a solve over 1024 elements from two roundings: 0 and 3
//   When they are said
//   Then the first line names the solve and each of the others a rounding and its distance
TEST(Solve, TheDistancesAreSaidALineARounding) {
    // Given
    const std::vector<bench::Distance> distances = {{"every operation rounded", 0}, {"fused updates", 3}};
    // When
    const std::string said = bench::saidOfEach(1024, kSolveSteps, distances);
    // Then
    EXPECT_EQ(said,
              "cg over 1024 after 16 iterations, in ulps of the largest element from a CPU's with\n"
              "  every operation rounded: 0\n"
              "  fused updates: 3");
}

// Scenario: an iteration too many or too few is far outside what is allowed
//   Given solves on grids of 32 by 32 and of 256 by 256
//   When a solve of 15 or of 17 iterations is judged as one of 16, by either solver
//   Then it is wrong: conjugate gradients by more than a thousand times what is allowed
//   And so is the right solve judged by a reference told to take one step more
TEST(Solve, AnIterationTooManyOrTooFewIsFarOutside) {
    for (const uint32_t n : {1024u, 65536u}) {
        // Given / When
        const Drift more = judgeSolve(Solver::Cg, n, conjugate(n, kSolveSteps + 1), 0);
        const Drift fewer = judgeSolve(Solver::Cg, n, conjugate(n, kSolveSteps - 1), 0);
        const Drift told = judgeSolve(Solver::Cg, n, conjugate(n, kSolveSteps), 1);
        const Drift relaxedMore = judgeSolve(Solver::Relax, n, relaxed(n, kSolveSteps + 1), 0);
        const Drift relaxedFewer = judgeSolve(Solver::Relax, n, relaxed(n, kSolveSteps - 1), 0);
        const Drift relaxedTold = judgeSolve(Solver::Relax, n, relaxed(n, kSolveSteps), 1);
        // Then
        EXPECT_NE(more.wrong, "") << n;
        EXPECT_NE(fewer.wrong, "") << n;
        EXPECT_NE(told.wrong, "") << n;
        EXPECT_GT(more.worst, 1000 * kCgUlpsOfLargest) << n;
        EXPECT_GT(fewer.worst, 1000 * kCgUlpsOfLargest) << n;
        EXPECT_NE(relaxedMore.wrong, "") << n;
        EXPECT_NE(relaxedFewer.wrong, "") << n;
        EXPECT_NE(relaxedTold.wrong, "") << n;
    }
}

// Scenario: the solve the stories take is judged right
//   Given the reference's own solve of 16 steps on a grid of 32 by 32, by each solver
//   When it is judged
//   Then nothing is wrong and no element is off
TEST(Solve, TheSolveTheStoriesTakeIsJudgedRight) {
    // Given
    const uint32_t n = 1024;
    // When
    const Drift jacobi = judgeSolve(Solver::Relax, n, bench::solved(Solver::Relax, n, kSolveSteps), 0);
    const Drift cg = judgeSolve(Solver::Cg, n, bench::solved(Solver::Cg, n, kSolveSteps), 0);
    // Then
    EXPECT_EQ(jacobi.wrong, "");
    EXPECT_EQ(jacobi.off, 0u);
    EXPECT_EQ(cg.wrong, "");
    EXPECT_EQ(cg.off, 0u);
    EXPECT_EQ(bench::solved(Solver::Relax, n, kSolveSteps), relaxed(n, kSolveSteps));
    EXPECT_EQ(bench::solved(Solver::Cg, n, kSolveSteps), conjugate(n, kSolveSteps));
}

// Scenario: Jacobi is judged to the bit
//   Given the reference's 16 Jacobi steps on a grid of 32 by 32, with element 7 moved to the next float
//   When it is judged
//   Then it is wrong: nothing in a Jacobi step is left to the driver, so one ulp is an error, and the element is named
TEST(Solve, JacobiIsJudgedToTheBit) {
    // Given
    const uint32_t n = 1024;
    std::vector<float> x = relaxed(n, kSolveSteps);
    const float was = x[7];
    x[7] = after(x[7], 1);
    // When
    const Drift drift = judgeSolve(Solver::Relax, n, x, 0);
    // Then
    EXPECT_EQ(drift.off, 1u);
    EXPECT_EQ(drift.worst, 1u);
    EXPECT_NE(drift.wrong.find("1 of 1024 elements of x are more than 0 ulp from the CPU's, the worst 1 ulps at 7"),
              std::string::npos)
        << drift.wrong << " (was " << was << ")";
}

// Scenario: a solve by conjugate gradients is allowed 256 ulps of its largest element and no more
//   Given the reference's solve on 32 by 32, and its largest element moved towards zero by 256 ulps of
//     itself, or by 257
//   When each is judged
//   Then 256 is right and 257 is wrong
TEST(Solve, ASolveByConjugateGradientsIsAllowed256UlpsOfItsLargestAndNoMore) {
    // Given
    const uint32_t n = 1024;
    const std::vector<float> reference = bench::solved(Solver::Cg, n, kSolveSteps);
    size_t at = 0;
    for (size_t i = 0; i < reference.size(); ++i)
        if (std::fabs(reference[i]) > std::fabs(reference[at])) at = i;
    const float largest = std::fabs(reference[at]);
    const float ulp = std::nextafter(largest, std::numeric_limits<float>::infinity()) - largest;
    std::vector<float> within = reference, beyond = reference;
    within[at] = std::copysign(largest - 256 * ulp, reference[at]);
    beyond[at] = std::copysign(largest - 257 * ulp, reference[at]);
    // When
    const Drift allowed = judgeSolve(Solver::Cg, n, within, 0);
    const Drift tooFar = judgeSolve(Solver::Cg, n, beyond, 0);
    // Then
    EXPECT_EQ(allowed.wrong, "");
    EXPECT_EQ(allowed.worst, 256u);
    EXPECT_NE(tooFar.wrong, "");
    EXPECT_EQ(tooFar.worst, 257u);
}

// Scenario: conjugate gradients are judged in ulps of the largest element
//   Given floats 2, 0 and 1, an ulp of whose largest is 2^-22, and results that leave the first two
//     and are 100 such ulps above the third, or 300
//   When each is judged with 256 allowed
//   Then 100 is right, with one element off by 100
//   And 300 is wrong, and what is said has how many, what is allowed, the worst and where, and both values
TEST(Solve, ConjugateGradientsAreJudgedInUlpsOfTheLargestElement) {
    // Given
    const float ulp = std::ldexp(1.0f, -22);
    const std::vector<float> want = {2.0f, 0.0f, 1.0f};
    const std::vector<float> near = {2.0f, 0.0f, 1.0f + 100 * ulp}, far = {2.0f, 0.0f, 1.0f + 300 * ulp};
    // When
    const Drift within = bench::judgeToLargest("x", near, want, 256);
    const Drift beyond = bench::judgeToLargest("x", far, want, 256);
    // Then
    EXPECT_EQ(within.wrong, "");
    EXPECT_EQ(within.off, 1u);
    EXPECT_EQ(within.worst, 100u);
    EXPECT_EQ(beyond.worst, 300u);
    EXPECT_EQ(beyond.wrong, "1 of 3 elements of x are more than 256 ulps of the largest element from the CPU's, "
                            "the worst 300 at 2: 1.00007153, not 1");
}

// Scenario: a solution of the wrong size is said to be one
//   Given 1023 floats where a grid of 1024 was solved
//   When they are judged, by either solver
//   Then what is said has both sizes
TEST(Solve, ASolutionOfTheWrongSizeIsSaidToBeOne) {
    // Given
    const std::vector<float> x(1023, 0.0f);
    // When
    const Drift jacobi = judgeSolve(Solver::Relax, 1024, x, 0), cg = judgeSolve(Solver::Cg, 1024, x, 0);
    // Then
    EXPECT_EQ(jacobi.wrong, "x holds 1023 elements, not 1024");
    EXPECT_EQ(cg.wrong, "x holds 1023 elements, not 1024");
}

// Scenario: a solution that is not a number is wrong
//   Given each solver's reference solve with one element that is not a number
//   When it is judged
//   Then it is wrong, as far off as a distance goes
TEST(Solve, ASolutionThatIsNotANumberIsWrong) {
    // Given
    const uint32_t n = 1024;
    std::vector<float> jacobi = relaxed(n, kSolveSteps), cg = conjugate(n, kSolveSteps);
    jacobi[100] = cg[100] = std::numeric_limits<float>::quiet_NaN();
    // When
    const Drift a = judgeSolve(Solver::Relax, n, jacobi, 0), b = judgeSolve(Solver::Cg, n, cg, 0);
    // Then
    EXPECT_NE(a.wrong, "");
    EXPECT_NE(b.wrong, "");
    EXPECT_EQ(a.worst, std::numeric_limits<uint32_t>::max());
    EXPECT_EQ(b.worst, std::numeric_limits<uint32_t>::max());
}

// Scenario: the stories are named after their solver
//   Given the two solvers
//   When their names are asked for
//   Then they are relax and cg, both over textures
TEST(Solve, TheStoriesAreNamedAfterTheirSolver) {
    // Given / When
    const std::string jacobi = bench::name(Solver::Relax), cg = bench::name(Solver::Cg);
    // Then
    EXPECT_EQ(jacobi, "relax/grid");
    EXPECT_EQ(cg, "cg/grid");
}

// Scenario: a solve copies nothing, and is held to that
//   Given either solver after 32 steps: every array of a solve lives in a texture
//   When a device reports no copy, and when it reports three, and when one more than none is expected
//   Then no copy is right, and the other two are named with the steps and both counts
TEST(Solve, ASolveCopiesNothingAndIsHeldToThat) {
    for (const Solver solver : {Solver::Relax, Solver::Cg}) {
        // Given / When
        const std::string none = bench::miscopied(solver, 32, 0, 0);
        const std::string three = bench::miscopied(solver, 32, 3, 0);
        const std::string oneMore = bench::miscopied(solver, 32, 0, 1);
        // Then
        EXPECT_EQ(bench::copies(solver, 32), 0u);
        EXPECT_EQ(none, "");
        EXPECT_EQ(three, "over 32 steps the device copied a gathered array into its texture 3 times, not 0");
        EXPECT_EQ(oneMore, "over 32 steps the device copied a gathered array into its texture 0 times, not 1");
    }
}

// Scenario: a run is held to the solves its steps make
//   Given a tally of four elements that each restart of a solve adds 1 to, standing at 3 everywhere
//   When it is judged for 48 steps, which are 3 solves of 16, and for 64
//   Then 48 is right, and for 64 the first element is named with both counts and the steps
TEST(Solve, ARunIsHeldToTheSolvesItsStepsMake) {
    // Given
    const std::vector<uint32_t> tally = {3, 3, 3, 3};
    // When
    const std::string ran = bench::mistallied(tally, 4, 48, 0);
    const std::string claimed = bench::mistallied(tally, 4, 64, 0);
    // Then
    EXPECT_EQ(ran, "");
    EXPECT_EQ(claimed, "over 64 steps element 0 of the tally counts 3 solves, not 4");
}

// Scenario: one element of the tally that missed a restart is found
//   Given a tally at 3 but for its last element, which stands at 2, and one at 4 everywhere
//   When the first is judged for 48 steps, and judged for 48 expecting a solve more, and the second for 48
//   Then the last element is named, and expecting one more names the first
//   And a tally that counts more solves than the steps make is as wrong as one that counts fewer
TEST(Solve, OneElementOfTheTallyThatMissedARestartIsFound) {
    // Given
    const std::vector<uint32_t> tally = {3, 3, 3, 2};
    // When
    const std::string missed = bench::mistallied(tally, 4, 48, 0);
    const std::string oneMore = bench::mistallied(tally, 4, 48, 1);
    const std::string tooMany = bench::mistallied({4, 4, 4, 4}, 4, 48, 0);
    // Then
    EXPECT_EQ(tooMany, "over 48 steps element 0 of the tally counts 4 solves, not 3");
    EXPECT_EQ(missed, "over 48 steps element 3 of the tally counts 2 solves, not 3");
    EXPECT_EQ(oneMore, "over 48 steps element 0 of the tally counts 3 solves, not 4");
}

// Scenario: steps that are no whole number of solves are not a run
//   Given a tally at 3
//   When it is judged for 40 steps, which a time would be divided by though only solves of 16 are ever run
//   Then that is said, whatever the tally holds
//   And a tally of another size than the grid is said to be one
TEST(Solve, StepsThatAreNoWholeSolvesAreNotARun) {
    // Given
    const std::vector<uint32_t> tally = {3, 3, 3, 3};
    // When
    const std::string ragged = bench::mistallied(tally, 4, 40, 0);
    const std::string resized = bench::mistallied(tally, 9, 48, 0);
    // Then
    EXPECT_EQ(ragged, "40 steps are no whole number of solves of 16");
    EXPECT_EQ(resized, "the tally holds 4 elements, not 9");
}

// Scenario: a step of Jacobi is one dispatch, an iteration of conjugate gradients seven to eleven
//   Given grids of 32, 256, 1024 and 2048 a side, whose dot products fold 64 at a time in 2, 3, 4 and 4 stages
//   When the dispatches of one solve of 16 steps are counted, its restart included
//   Then Jacobi takes 17: the restart and a step each
//   And conjugate gradients take the restart and its r.r, and for each iteration three kernels and two dot products
TEST(Solve, AStepOfJacobiIsOneDispatchAnIterationOfConjugateGradientsSevenToEleven) {
    // Given
    const uint32_t n[4] = {1u << 10, 1u << 16, 1u << 20, 1u << 22};
    const uint64_t stages[4] = {2, 3, 4, 4};
    for (int i = 0; i < 4; ++i) {
        // When
        const uint64_t relax = bench::draws(Solver::Relax, n[i], kSolveSteps);
        const uint64_t cg = bench::draws(Solver::Cg, n[i], kSolveSteps);
        // Then
        EXPECT_EQ(relax, 17u) << n[i];
        EXPECT_EQ(cg, (1 + stages[i]) + kSolveSteps * (3 + 2 * stages[i])) << n[i];
    }
    EXPECT_EQ(bench::draws(Solver::Cg, 1u << 10, kSolveSteps), 3u + 16u * 7u);
    EXPECT_EQ(bench::draws(Solver::Cg, 1u << 22, kSolveSteps), 5u + 16u * 11u);
    EXPECT_EQ(bench::draws(Solver::Cg, 1u << 22, 3 * kSolveSteps), 3u * (5u + 16u * 11u));
}

// Scenario: the parts of an iteration are five, in the order they are taken, each with its dispatches
//   Given a grid of 256 a side, whose dot products take three stages
//   When the parts are named and their dispatches counted
//   Then they are apply, pq, advance, rr and direct
//   And a kernel is one dispatch and a dot product three
TEST(Solve, ThePartsOfAnIterationAreFiveInTheOrderTheyAreTaken) {
    // Given
    const uint32_t n = 1u << 16;
    // When
    std::vector<std::string> names;
    std::vector<uint32_t> each;
    for (const bench::Part part : bench::kParts) {
        names.emplace_back(bench::name(part));
        each.push_back(bench::draws(part, n));
    }
    // Then
    EXPECT_EQ(names, (std::vector<std::string>{"apply", "pq", "advance", "rr", "direct"}));
    EXPECT_EQ(each, (std::vector<uint32_t>{1, 3, 1, 3, 1}));
}

// Scenario: a part taken again adds its own dispatches to every iteration, and none to Jacobi
//   Given a solve of 16 iterations over 4194304 unknowns, whose dot products take four stages
//   When the dispatches are counted with the advance taken twice more, and with p.q taken three times more
//   Then they are the plain solve's and 32 more, and the plain solve's and 192 more
//   And a solve by Jacobi, which has no such parts, is as it was
TEST(Solve, APartTakenAgainAddsItsOwnDispatchesToEveryIteration) {
    // Given
    const uint32_t n = 1u << 22;
    const uint64_t plain = bench::draws(Solver::Cg, n, kSolveSteps);
    // When
    const uint64_t advanced = bench::draws(Solver::Cg, n, kSolveSteps, bench::Again{bench::Part::Advance, 2});
    const uint64_t dotted = bench::draws(Solver::Cg, n, kSolveSteps, bench::Again{bench::Part::Pq, 3});
    const uint64_t relaxed = bench::draws(Solver::Relax, n, kSolveSteps, bench::Again{bench::Part::Pq, 3});
    // Then
    EXPECT_EQ(advanced, plain + 16u * 2u);
    EXPECT_EQ(dotted, plain + 16u * 3u * 4u);
    EXPECT_EQ(relaxed, bench::draws(Solver::Relax, n, kSolveSteps));
}

// Scenario: a run is held to the dispatches its steps call for
//   Given two solves by conjugate gradients over 1024 unknowns: 32 steps, 230 dispatches
//   When a device that drew 230 is judged, one that drew 229, and the first again expecting one more
//   Then nothing is said of the first
//   And the others are told both counts
TEST(Solve, ARunIsHeldToTheDispatchesItsStepsCallFor) {
    // Given
    const uint32_t n = 1024;
    const uint64_t steps = 2 * kSolveSteps;
    // When
    const std::string right = bench::misdrawn(Solver::Cg, n, steps, 230, bench::Again{}, 0);
    const std::string short1 = bench::misdrawn(Solver::Cg, n, steps, 229, bench::Again{}, 0);
    const std::string oneMore = bench::misdrawn(Solver::Cg, n, steps, 230, bench::Again{}, 1);
    const std::string again = bench::misdrawn(Solver::Cg, n, steps, 230 + 32, bench::Again{bench::Part::Direct, 1}, 0);
    // Then
    EXPECT_EQ(right, "");
    EXPECT_EQ(short1, "over 32 steps the device drew 229 dispatches, not 230");
    EXPECT_EQ(oneMore, "over 32 steps the device drew 230 dispatches, not 231");
    EXPECT_EQ(again, "");
}

// Scenario: what a part takes is the time it adds, a time more
//   Given a plain iteration of 10 ms, and one of 16 ms with a part taken three times more
//   When the part's time is worked out
//   Then it is 2 ms
TEST(Solve, WhatAPartTakesIsTheTimeItAddsATimeMore) {
    // Given
    const double plain = 0.010, again = 0.016;
    // When
    const double part = bench::spent(plain, again, 3);
    // Then
    EXPECT_DOUBLE_EQ(part, 0.002);
}

#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST
// Scenario: a number of unknowns that is no square is a contract violation
//   Given 1000 elements, which no square grid has
//   When their side is asked for, or a solve of them
//   Then the program dies on the assertion
TEST(Solve, UnknownsThatAreNoSquareDie) {
    // Given
    const uint32_t n = 1000;
    // When / Then
    EXPECT_DEATH((void)bench::sideOf(n), "the unknowns of a solve are a square grid");
    EXPECT_DEATH((void)relaxed(n, 1), "the unknowns of a solve are a square grid");
    EXPECT_DEATH((void)conjugate(n, 1), "the unknowns of a solve are a square grid");
}

// Scenario: a solution of another size has no distance from the roundings
//   Given 1023 numbers offered as the solution of 1024 unknowns
//   When their distances from the roundings are asked for
//   Then the program dies on the assertion
TEST(Solve, ASolutionOfAnotherSizeHasNoDistanceFromTheRoundings) {
    // Given
    const std::vector<float> x(1023, 0.0f);
    // When / Then
    EXPECT_DEATH((void)bench::ulpsFromEach(1024, x, 1), "a solution has an element for every unknown");
}
#endif

}  // namespace
