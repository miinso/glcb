// The race's problem as someone with Eigen would write it down: A of a
// medium as a sparse matrix, and Eigen's own conjugate gradients on it
// (Eigen::ConjugateGradient), with its default preconditioner, which is
// Jacobi's (Eigen::DiagonalPreconditioner), or with none. What the race's
// own reference (race::conjugate, race_problem.h) is held to: that it is the
// textbook's method, and not only the device's order of it.
//
// Eigen adds a row's entries in the order of their columns and a dot product
// in the order its packets take, so x is not the race's to the bit: it is
// held to kAllowed. GL-free: its suite is test/unit/race_eigen_test.cc.
#pragma once

#include "demo/race_problem.h"

#include <Eigen/IterativeLinearSolvers>
#include <Eigen/SparseCore>

#include <cassert>
#include <cstdint>
#include <vector>

namespace race {
namespace eigen {

using Matrix = Eigen::SparseMatrix<float, Eigen::RowMajor>;
using Vector = Eigen::VectorXf;

// How far Eigen's x may be from the race's on the suite's grid, 32 a side
// across the slab, after 40 iterations, in ulps of the largest element of x
// (bench::compareToLargest): it is 4 ulps away with Jacobi's preconditioner
// and 159 with none, where an iteration more or fewer is 11498 or more. It
// holds there only. On grids of 16 to 256 a side, after 16 to 100
// iterations, Jacobi-preconditioned x stays within 65 ulps; with no
// preconditioner, across the slab, A is worse conditioned and the order of
// the sums tells more: 4152 ulps at 64 a side after 100 iterations.
constexpr uint32_t kAllowed = 1024;

// A of a stencil: the diagonal, and minus the face to each neighbour inside
// the grid. A face on the edge leads to the zero beyond it: no entry.
inline Matrix matrix(const Stencil& a) {
    const uint32_t side = a.side, n = uint32_t(a.diagonal.size());
    Matrix m(n, n);
    m.reserve(Eigen::VectorXi::Constant(n, 5));
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t col = i % side, row = i / side;
        if (row > 0) m.insert(i, i - side) = -a.faces[4 * size_t(i) + 2];
        if (col > 0) m.insert(i, i - 1) = -a.faces[4 * size_t(i) + 0];
        m.insert(i, i) = a.diagonal[i];
        if (col < side - 1) m.insert(i, i + 1) = -a.faces[4 * size_t(i) + 1];
        if (row < side - 1) m.insert(i, i + side) = -a.faces[4 * size_t(i) + 3];
    }
    m.makeCompressed();
    return m;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

namespace detail {

// `iterations` iterations of Eigen's solver from zero: no residual is small
// enough to stop it sooner.
template <class Solver>
std::vector<float> solved(const Matrix& m, const std::vector<float>& b, uint32_t iterations) {
    Solver cg;
    cg.setMaxIterations(Eigen::Index(iterations));
    cg.setTolerance(0.0f);
    cg.compute(m);
    const Vector x = cg.solve(Eigen::Map<const Vector>(b.data(), Eigen::Index(b.size())));
    return std::vector<float>(x.data(), x.data() + x.size());
}

}  // namespace detail

// x after `iterations` iterations of Eigen's conjugate gradients from zero.
inline std::vector<float> conjugate(const std::vector<float>& b, const Stencil& a, uint32_t iterations,
                                    Preconditioner preconditioner) {
    assert(b.size() == a.diagonal.size() && "a right-hand side for every cell");
    const Matrix m = matrix(a);
    if (preconditioner == Preconditioner::Jacobi)
        return detail::solved<Eigen::ConjugateGradient<Matrix, Eigen::Lower | Eigen::Upper>>(m, b, iterations);
    return detail::solved<Eigen::ConjugateGradient<Matrix, Eigen::Lower | Eigen::Upper, Eigen::IdentityPreconditioner>>(
        m, b, iterations);
}

}  // namespace eigen
}  // namespace race
