// Unit: bench/eigen_solve.h, the solve stories' problem taken through Jacobi
// steps and conjugate gradient iterations by Eigen on the CPU: the matrix,
// the solves, and how they are held to the reference of bench/solve.h
#include "bench/eigen_solve.h"

#include "bench/solve.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

using bench::kSolveSteps;
using bench::Solver;
using bench::eigen::allowed;
using bench::eigen::Matrix;
using bench::eigen::Vector;

std::vector<float> floats(const Vector& v) { return std::vector<float>(v.data(), v.data() + v.size()); }

// A solve that is not Eigen's: the x it is given, and what it says it is allowed.
struct Stated {
    std::vector<float> x;
    uint32_t ulps;
    Solver solver() const { return Solver::Relax; }
    uint32_t n() const { return uint32_t(x.size()); }
    std::vector<float> values() const { return x; }
    uint32_t allowed() const { return ulps; }
};

}  // namespace

// Scenario: a row of the matrix is the kernels' stencil
//   Given the matrix over a grid of 5 by 5 and an x of small whole numbers, which a float adds exactly
//   When the matrix is multiplied by x
//   Then every element is 4 of its own minus its neighbours to the left and right, below and above
//   And an element at an edge has no neighbour beyond it, nor one in the next row
TEST(EigenSolve, ARowOfTheMatrixIsTheKernelsStencil) {
    // Given
    const uint32_t side = 5, n = side * side;
    const Matrix a = bench::eigen::laplacian(n);
    std::vector<float> x(n);
    for (uint32_t i = 0; i < n; ++i) x[i] = float((i * 7u + 3u) % 11u) - 5.0f;
    // When
    const Vector ax = a * Eigen::Map<const Vector>(x.data(), n);
    // Then
    for (uint32_t i = 0; i < n; ++i) {
        const bench::detail::Neighbours around = bench::detail::neighbours(x, side, i);
        EXPECT_EQ(ax[i], 4.0f * x[i] - around.l - around.r - around.d - around.u) << i;
    }
}

// Scenario: the matrix is the one conjugate gradients may be given
//   Given the matrix over a grid of 32 by 32
//   When it is compared with its transpose and its entries are counted
//   Then it is symmetric
//   And it has 5 entries a row less one for every element at an edge: 5 n - 4 side
TEST(EigenSolve, TheMatrixIsSymmetricWithFiveEntriesARowInside) {
    // Given
    const uint32_t side = 32, n = side * side;
    // When
    const Matrix a = bench::eigen::laplacian(n);
    const Matrix difference = a - Matrix(a.transpose());
    // Then
    EXPECT_EQ(difference.norm(), 0.0f);
    EXPECT_EQ(a.nonZeros(), Eigen::Index(5 * n - 4 * side));
    EXPECT_TRUE(a.isCompressed());
}

// Scenario: Jacobi's matrix is A without its diagonal
//   Given A over a grid of 32 by 32, and the matrix a Jacobi step multiplies by
//   When the second is taken from the first
//   Then what is left is 4 on the diagonal and nothing else
TEST(EigenSolve, JacobisMatrixIsAWithoutItsDiagonal) {
    // Given
    const uint32_t side = 32, n = side * side;
    const Matrix a = bench::eigen::laplacian(n), off = bench::eigen::offDiagonal(n);
    // When
    Matrix left = a - off;
    left.prune(0.0f);
    // Then
    EXPECT_EQ(off.nonZeros(), Eigen::Index(4 * n - 4 * side));
    ASSERT_EQ(left.nonZeros(), Eigen::Index(n));
    for (uint32_t i = 0; i < n; ++i) EXPECT_EQ(left.coeff(i, i), 4.0f) << i;
    EXPECT_TRUE(off.isCompressed());
}

// Scenario: the right-hand side is the stories'
//   Given 1024 unknowns
//   When Eigen's right-hand side is made
//   Then element i is the solve stories' rightHandSide(i)
TEST(EigenSolve, TheRightHandSideIsTheStories) {
    // Given
    const uint32_t n = 1024;
    // When
    const Vector b = bench::eigen::rightHandSides(n);
    // Then
    ASSERT_EQ(b.size(), Eigen::Index(n));
    for (uint32_t i = 0; i < n; ++i) EXPECT_EQ(b[i], bench::rightHandSide(i)) << i;
}

// Scenario: Eigen's Jacobi steps are the reference's, but for the order it adds in
//   Given the problem over 1024 and over 65536 unknowns
//   When Eigen takes a solve of 16 Jacobi steps
//   Then x is within the ulps allowed of the reference's after 16 steps
//   And it is not the reference's after 15 or after 17
TEST(EigenSolve, JacobiStepsAreTheReferencesButForTheOrderOfTheSums) {
    for (const uint32_t n : {1024u, 65536u}) {
        // Given
        bench::eigen::Solve solve(Solver::Relax, n);
        // When
        solve.run();
        // Then
        const std::vector<float> x = floats(solve.x());
        const uint32_t ulps = allowed(Solver::Relax);
        EXPECT_EQ(bench::judgeToLargest("x", x, bench::relaxed(n, kSolveSteps), ulps).wrong, "") << n;
        EXPECT_NE(bench::judgeToLargest("x", x, bench::relaxed(n, kSolveSteps - 1), ulps).wrong, "") << n;
        EXPECT_NE(bench::judgeToLargest("x", x, bench::relaxed(n, kSolveSteps + 1), ulps).wrong, "") << n;
    }
}

// Scenario: Eigen's conjugate gradients are the reference's, but for the order it adds in
//   Given the problem over 1024 and over 65536 unknowns
//   When Eigen's solver takes a solve of 16 iterations with no preconditioner
//   Then x is within the ulps allowed of the reference's after 16 iterations
//   And it is not the reference's after 15 or after 17
TEST(EigenSolve, ConjugateGradientsAreTheReferencesButForTheOrderOfTheSums) {
    for (const uint32_t n : {1024u, 65536u}) {
        // Given
        bench::eigen::Solve solve(Solver::Cg, n);
        // When
        solve.run();
        // Then
        const std::vector<float> x = floats(solve.x());
        const uint32_t ulps = allowed(Solver::Cg);
        EXPECT_EQ(bench::judgeToLargest("x", x, bench::conjugate(n, kSolveSteps), ulps).wrong, "") << n;
        EXPECT_NE(bench::judgeToLargest("x", x, bench::conjugate(n, kSolveSteps - 1), ulps).wrong, "") << n;
        EXPECT_NE(bench::judgeToLargest("x", x, bench::conjugate(n, kSolveSteps + 1), ulps).wrong, "") << n;
    }
}

// Scenario: a solve starts from zero again, and its steps are counted
//   Given either solver over 4096 unknowns, which has taken no step
//   When it takes a solve, and then two more
//   Then it has counted 16 steps after the first and 48 after the third
//   And x after the third is x after the first, to the bit
TEST(EigenSolve, ASolveStartsFromZeroAgainAndItsStepsAreCounted) {
    for (const Solver solver : {Solver::Relax, Solver::Cg}) {
        // Given
        bench::eigen::Solve solve(solver, 4096);
        EXPECT_EQ(solve.steps(), 0u);
        // When
        solve.run();
        const std::vector<float> first = floats(solve.x());
        const uint64_t afterOne = solve.steps();
        solve.run();
        solve.run();
        // Then
        EXPECT_EQ(afterOne, uint64_t(kSolveSteps));
        EXPECT_EQ(solve.steps(), uint64_t(3 * kSolveSteps));
        EXPECT_EQ(floats(solve.x()), first);
    }
}

// Scenario: a solve that has not run is no solve
//   Given either solver over 1024 unknowns, which has taken no step
//   When its x is judged
//   Then it is not the reference's: x is zero
TEST(EigenSolve, ASolveThatHasNotRunIsNotTheReferences) {
    for (const Solver solver : {Solver::Relax, Solver::Cg}) {
        // Given
        const bench::eigen::Solve solve(solver, 1024);
        // When
        const bench::Drift drift = bench::eigen::judge(solve, 0);
        // Then
        EXPECT_NE(drift.wrong, "");
        EXPECT_EQ(floats(solve.x()), std::vector<float>(1024, 0.0f));
    }
}

// Scenario: a solve is judged against the reference of its own solver
//   Given either solver over 1024 unknowns after a solve
//   When it is judged, and judged against a reference that takes one step more
//   Then the first finds nothing wrong and says how far the worst element is
//   And the second says how many elements are too far
TEST(EigenSolve, ASolveIsJudgedAgainstTheReferenceOfItsOwnSolver) {
    for (const Solver solver : {Solver::Relax, Solver::Cg}) {
        // Given
        bench::eigen::Solve solve(solver, 1024);
        solve.run();
        // When
        const bench::Drift right = bench::eigen::judge(solve, 0), wrong = bench::eigen::judge(solve, 1);
        // Then
        EXPECT_EQ(right.wrong, "");
        EXPECT_LE(right.worst, allowed(solver));
        EXPECT_NE(wrong.wrong.find("elements of x are more than"), std::string::npos) << wrong.wrong;
        EXPECT_GT(wrong.worst, allowed(solver));
    }
}

// Scenario: the steps a time is divided by are the steps that were taken
//   Given a run timed over 64 steps
//   When Eigen counted 64 steps, or 48, or the run expects one solve more than it took
//   Then the first is as it should be
//   And the others say both numbers
TEST(EigenSolve, TheStepsATimeIsDividedByAreTheStepsTaken) {
    // Given
    const uint64_t steps = 64;
    // When
    const std::string right = bench::eigen::miscounted(64, steps, 0);
    const std::string fewer = bench::eigen::miscounted(48, steps, 0);
    const std::string extra = bench::eigen::miscounted(64, steps, 1);
    // Then
    EXPECT_EQ(right, "");
    EXPECT_EQ(fewer, "Eigen took 48 steps, not 64");
    EXPECT_EQ(extra, "Eigen took 64 steps, not 80");
}

// Scenario: a solve says how Eigen takes it
//   Given either solver over 1024 unknowns
//   When it is asked for its method
//   Then Jacobi's names the product with the sparse matrix, and conjugate gradients' name Eigen's solver
//   And the two are not the same words
TEST(EigenSolve, ASolveSaysHowEigenTakesIt) {
    // Given
    const bench::eigen::Solve jacobi(Solver::Relax, 1024), cg(Solver::Cg, 1024);
    // When
    const std::string ofJacobi = jacobi.method(), ofCg = cg.method();
    // Then
    EXPECT_EQ(ofJacobi, "Eigen: x = (b - R x) / 4, R sparse");
    EXPECT_EQ(ofCg, "Eigen::ConjugateGradient, no preconditioner");
}

// Scenario: Jacobi is held closely, conjugate gradients loosely, and both far inside a step
//   Given what Eigen is allowed for each solver, in ulps of the largest element
//   When the two are compared with what a driver's conjugate gradients are allowed
//   Then Jacobi, which differs only in the order of four additions, is allowed less than a driver
//   And conjugate gradients, whose dot products are running sums, are allowed more than a driver
//   And either is less than a tenth of the 400000 ulps that the nearest solve of a step more or less is away
TEST(EigenSolve, JacobiIsHeldCloselyAndConjugateGradientsLoosely) {
    // Given / When / Then
    EXPECT_LT(allowed(Solver::Relax), bench::kCgUlpsOfLargest);
    EXPECT_GT(allowed(Solver::Cg), bench::kCgUlpsOfLargest);
    EXPECT_LT(allowed(Solver::Relax), 40000u);
    EXPECT_LT(allowed(Solver::Cg), 40000u);
}

// Scenario: Jacobi written on the grid itself is the reference's to the bit
//   Given the problem over 1024 and over 65536 unknowns, with no matrix: Eigen arrays and the stencil a row at a time
//   When a solve of 16 Jacobi steps is taken
//   Then every element of x has the bits of the reference's: b and the four neighbours are added in its order
//   And it is allowed no ulp at all
TEST(EigenSolve, JacobiOnTheGridItselfIsTheReferencesToTheBit) {
    for (const uint32_t n : {1024u, 65536u}) {
        // Given
        bench::eigen::StencilSolve solve(Solver::Relax, n);
        // When
        solve.run();
        // Then
        EXPECT_EQ(solve.values(), bench::relaxed(n, kSolveSteps)) << n;
        EXPECT_EQ(solve.allowed(), 0u);
    }
}

// Scenario: conjugate gradients on the grid itself are the reference's, but for the order of their dot products
//   Given the problem over 1024 and over 65536 unknowns, with no matrix
//   When a solve of 16 iterations is taken
//   Then x is within the ulps allowed of the reference's after 16 iterations
//   And it is not the reference's after 15 or after 17
//   And what it is allowed is what a driver's conjugate gradients are: a row's sum is a short one
TEST(EigenSolve, ConjugateGradientsOnTheGridItselfAreTheReferencesButForTheDotProducts) {
    for (const uint32_t n : {1024u, 65536u}) {
        // Given
        bench::eigen::StencilSolve solve(Solver::Cg, n);
        // When
        solve.run();
        // Then
        const std::vector<float> x = solve.values();
        const uint32_t ulps = solve.allowed();
        EXPECT_EQ(ulps, bench::kCgUlpsOfLargest);
        EXPECT_EQ(bench::judgeToLargest("x", x, bench::conjugate(n, kSolveSteps), ulps).wrong, "") << n;
        EXPECT_NE(bench::judgeToLargest("x", x, bench::conjugate(n, kSolveSteps - 1), ulps).wrong, "") << n;
        EXPECT_NE(bench::judgeToLargest("x", x, bench::conjugate(n, kSolveSteps + 1), ulps).wrong, "") << n;
    }
}

// Scenario: a solve on the grid starts from zero again, and its steps are counted
//   Given either solver over 4096 unknowns with no matrix, which has taken no step and whose x is zero
//   When it takes a solve, and then two more
//   Then it has counted 16 steps after the first and 48 after the third
//   And x after the third is x after the first, to the bit
TEST(EigenSolve, ASolveOnTheGridStartsFromZeroAgainAndItsStepsAreCounted) {
    for (const Solver solver : {Solver::Relax, Solver::Cg}) {
        // Given
        bench::eigen::StencilSolve solve(solver, 4096);
        EXPECT_EQ(solve.steps(), 0u);
        EXPECT_EQ(solve.values(), std::vector<float>(4096, 0.0f));
        // When
        solve.run();
        const std::vector<float> first = solve.values();
        const uint64_t afterOne = solve.steps();
        solve.run();
        solve.run();
        // Then
        EXPECT_EQ(afterOne, uint64_t(kSolveSteps));
        EXPECT_EQ(solve.steps(), uint64_t(3 * kSolveSteps));
        EXPECT_EQ(solve.values(), first);
        EXPECT_NE(first, std::vector<float>(4096, 0.0f));
    }
}

// Scenario: a solve on the grid is judged like one with a matrix, and says what it is
//   Given either solver over 1024 unknowns with no matrix, after a solve
//   When it is judged, judged against a reference that takes one step more, and asked for its method
//   Then the first finds nothing wrong and the second says how many elements are too far
//   And the method names Eigen's arrays and the solver, in other words than a solve with a matrix does
TEST(EigenSolve, ASolveOnTheGridIsJudgedLikeOneWithAMatrixAndSaysWhatItIs) {
    for (const Solver solver : {Solver::Relax, Solver::Cg}) {
        // Given
        bench::eigen::StencilSolve solve(solver, 1024);
        const bench::eigen::Solve sparse(solver, 1024);
        solve.run();
        // When
        const bench::Drift right = bench::eigen::judge(solve, 0), wrong = bench::eigen::judge(solve, 1);
        const std::string method = solve.method();
        // Then
        EXPECT_EQ(right.wrong, "");
        EXPECT_NE(wrong.wrong.find("elements of x are more than"), std::string::npos) << wrong.wrong;
        EXPECT_EQ(method, solver == Solver::Relax ? "Eigen arrays: x = (b + l + r + d + u) / 4, a row at a time"
                                                  : "Eigen arrays: conjugate gradients, the stencil a row at a time");
        EXPECT_NE(method, sparse.method());
        EXPECT_EQ(solve.solver(), solver);
        EXPECT_EQ(solve.n(), 1024u);
    }
}

// Scenario: a solve with a matrix hands its x over as plain floats too
//   Given a Jacobi solve with a matrix over 1024 unknowns, after a solve
//   When its values are taken
//   Then they are the elements of its x, and it is allowed what Jacobi with a matrix is allowed
TEST(EigenSolve, ASolveWithAMatrixHandsItsXOverAsPlainFloats) {
    // Given
    bench::eigen::Solve solve(Solver::Relax, 1024);
    solve.run();
    // When
    const std::vector<float> values = solve.values();
    // Then
    EXPECT_EQ(values, floats(solve.x()));
    EXPECT_EQ(solve.allowed(), allowed(Solver::Relax));
}

// Scenario: a solve is held to what it says it is allowed, and to no more
//   Given the reference's x over 1024 unknowns with its largest element one float further
//   When a solve holding that x is judged, once allowed nothing and once allowed one ulp of the largest
//   Then the first is found one ulp off in one element, and the second is found right, one ulp off
TEST(EigenSolve, ASolveIsHeldToWhatItSaysItIsAllowed) {
    // Given
    std::vector<float> x = bench::solved(Solver::Relax, 1024, kSolveSteps);
    const auto largest =
        std::max_element(x.begin(), x.end(), [](float a, float b) { return std::fabs(a) < std::fabs(b); });
    *largest = std::nextafter(*largest, 2.0f * *largest);
    // When
    const bench::Drift strict = bench::eigen::judge(Stated{x, 0}, 0);
    const bench::Drift loose = bench::eigen::judge(Stated{x, 1}, 0);
    // Then
    EXPECT_NE(strict.wrong.find("1 of 1024 elements of x are more than 0 ulps"), std::string::npos) << strict.wrong;
    EXPECT_EQ(strict.worst, 1u);
    EXPECT_EQ(loose.wrong, "");
    EXPECT_EQ(loose.worst, 1u);
}
