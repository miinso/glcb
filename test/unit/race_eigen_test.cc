// Unit: demo/race_eigen.h, the race's problem as someone with Eigen would
// write it down: A of a medium as a sparse matrix, and Eigen's own conjugate
// gradients on it, with its default preconditioner (Jacobi's) or with none
#include "demo/race_eigen.h"

#include "bench/solve.h"
#include "demo/race_problem.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace {

using race::Medium;
using race::Preconditioner;

constexpr uint32_t kSide = 16384;  // texels a side of the textures of a context such as the Radeon's

// Scenario: Eigen's matrix of a medium holds the stencil's entries and no other
//   Given the stencil of a grid of 16 a side crossed by the slab of water
//   When Eigen's matrix is made of it
//   Then every diagonal entry is the stencil's diagonal, and the entry to each neighbour inside the grid is minus that face
//   And there are no other entries: five a cell, less one for each face that lies on the edge
TEST(RaceEigen, TheMatrixOfAMediumHoldsTheStencilsEntriesAndNoOther) {
    // Given
    const uint32_t side = 16, n = side * side;
    const race::Stencil a = race::stencil(side, Medium::Slab);
    // When
    const race::eigen::Matrix m = race::eigen::matrix(a);
    // Then
    ASSERT_EQ(m.rows(), Eigen::Index(n));
    ASSERT_EQ(m.cols(), Eigen::Index(n));
    EXPECT_EQ(m.nonZeros(), Eigen::Index(5 * n - 4 * side));
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t col = i % side, row = i / side;
        EXPECT_EQ(m.coeff(i, i), a.diagonal[i]) << i;
        if (col > 0) {
            EXPECT_EQ(m.coeff(i, i - 1), -a.faces[4 * i + 0]) << i;
        }
        if (col < side - 1) {
            EXPECT_EQ(m.coeff(i, i + 1), -a.faces[4 * i + 1]) << i;
        }
        if (row > 0) {
            EXPECT_EQ(m.coeff(i, i - side), -a.faces[4 * i + 2]) << i;
        }
        if (row < side - 1) {
            EXPECT_EQ(m.coeff(i, i + side), -a.faces[4 * i + 3]) << i;
        }
    }
}

// Scenario: the matrix is symmetric, as conjugate gradients need it
//   Given the stencil of a grid of 32 a side crossed by the slab of water
//   When Eigen's matrix is made of it
//   Then it is its own transpose, entry for entry
TEST(RaceEigen, TheMatrixIsSymmetric) {
    // Given
    const race::Stencil a = race::stencil(32, Medium::Slab);
    // When
    const race::eigen::Matrix m = race::eigen::matrix(a);
    // Then
    const race::eigen::Matrix t = m.transpose();
    EXPECT_EQ((m - t).norm(), 0.0f);
}

// Scenario: Eigen's conjugate gradients are the race's, but for the order of their sums
//   Given the charges on a grid of 32 a side crossed by the slab of water
//   When Eigen's solver takes 40 iterations with its default preconditioner, and 40 with none
//   Then each x is within the ulps allowed of the race's with the same preconditioner after 40 iterations
//   And it is not the race's after 39 or 41, nor the race's with the other preconditioner
TEST(RaceEigen, ConjugateGradientsAreTheRacesButForTheOrderOfTheirSums) {
    // Given
    const uint32_t side = 32;
    const std::vector<float> b = race::charges(side);
    const race::Stencil a = race::stencil(side, Medium::Slab);
    for (const Preconditioner m : {Preconditioner::Jacobi, Preconditioner::None}) {
        const Preconditioner other = m == Preconditioner::Jacobi ? Preconditioner::None : Preconditioner::Jacobi;
        // When
        const std::vector<float> x = race::eigen::conjugate(b, a, 40, m);
        // Then
        const uint32_t ulps = race::eigen::kAllowed;
        const auto judged = [&](uint32_t iterations, Preconditioner which) {
            return bench::judgeToLargest("x", x, race::conjugate(b, a, iterations, which, kSide), ulps).wrong;
        };
        EXPECT_EQ(judged(40, m), "") << int(m);
        EXPECT_NE(judged(39, m), "") << int(m);
        EXPECT_NE(judged(41, m), "") << int(m);
        EXPECT_NE(judged(40, other), "") << int(m);
    }
}

#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST
// Scenario: a right-hand side that is not one for every cell is a contract violation
//   Given the slab's stencil on a grid of 4 a side, and a right-hand side of 15 cells
//   When Eigen's conjugate gradients are asked for its x
//   Then the program dies on the assertion
TEST(RaceEigen, ARightHandSideNotForEveryCellDies) {
    // Given
    const race::Stencil a = race::stencil(4, Medium::Slab);
    const std::vector<float> b(15, 1.0f);
    // When / Then
    EXPECT_DEATH((void)race::eigen::conjugate(b, a, 1, Preconditioner::Jacobi), "a right-hand side for every cell");
}
#endif

}  // namespace
