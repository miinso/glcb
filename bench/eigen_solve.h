// The solve stories' problem (solve.h) on the CPU, by Eigen: what a device's
// time for a Jacobi step or a conjugate gradient iteration is compared with.
// No GL here: the suite is //test/unit:eigen_solve_test.
//
// It is the problem as someone with Eigen would write it down. A is a sparse
// matrix, in rows. A Jacobi step is x = (b - R x) / 4, R being A without its
// diagonal: one product of a sparse matrix and a vector. Conjugate gradients
// are Eigen's own solver (Eigen::ConjugateGradient) with no preconditioner,
// which is the iteration of solve.h, stopped after kSolveSteps iterations.
//
// Eigen adds a row's neighbours in the order of their columns and a dot
// product in the order its packets take, so x is not the reference's to the
// bit: it is held to allowed().
#pragma once

#include "bench/solve.h"

#include <Eigen/IterativeLinearSolvers>
#include <Eigen/SparseCore>

#include <cstdint>
#include <string>
#include <vector>

namespace bench {
namespace eigen {

using Matrix = Eigen::SparseMatrix<float, Eigen::RowMajor>;
using Vector = Eigen::VectorXf;

namespace detail {

// -1 for each of an element's four neighbours on the grid of n unknowns,
// nothing beyond its edge, and `diagonal` on the diagonal if it is not zero.
inline Matrix stencil(uint32_t n, float diagonal) {
    const uint32_t side = sideOf(n);
    Matrix m(n, n);
    m.reserve(Eigen::VectorXi::Constant(n, 5));
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t col = i % side, row = i / side;
        if (row > 0) m.insert(i, i - side) = -1.0f;
        if (col > 0) m.insert(i, i - 1) = -1.0f;
        if (diagonal != 0.0f) m.insert(i, i) = diagonal;
        if (col < side - 1) m.insert(i, i + 1) = -1.0f;
        if (row < side - 1) m.insert(i, i + side) = -1.0f;
    }
    m.makeCompressed();
    return m;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

}  // namespace detail

// A over n unknowns: 4 on the diagonal, -1 for each of an element's four
// neighbours on the grid, nothing beyond its edge.
inline Matrix laplacian(uint32_t n) { return detail::stencil(n, 4.0f); }

// A without its diagonal: what a Jacobi step multiplies x by.
inline Matrix offDiagonal(uint32_t n) { return detail::stencil(n, 0.0f); }

// b: element i is rightHandSide(i).
inline Vector rightHandSides(uint32_t n) {
    Vector b(n);
    for (uint32_t i = 0; i < n; ++i) b[i] = rightHandSide(i);
    return b;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

// How far Eigen's x may be from the reference after a solve, in ulps of the
// largest element of x (compareToLargest(), accuracy.h).
//
// Jacobi differs only in the order a row's four neighbours are added: 3 ulps
// at most on grids of 32 to 2048 a side. Conjugate gradients differ in their
// dot products, which Eigen adds up in a few running sums where the
// reference folds 64 at a time (glcb/reduce.h), and a running sum of floats
// loses more the longer it is: 3 to 6 ulps up to 256 a side, 83 at 512, 561
// at 1024 and 5126 at 2048 (with SSE2; 1898 with AVX). So Eigen's conjugate
// gradients are allowed far more than a driver's (kCgUlpsOfLargest), and
// still a thirtieth of the half a million ulps that a step too many or too
// few is at any of those sizes.
constexpr uint32_t allowed(Solver solver) { return solver == Solver::Relax ? 16 : 16384; }

// One solver on the problem over n unknowns. A solve is kSolveSteps steps
// from x = 0.
class Solve {
public:
    Solve(Solver solver, uint32_t n)
        : solver_(solver),
          n_(n),
          m_(solver == Solver::Relax ? offDiagonal(n) : laplacian(n)),
          b_(rightHandSides(n)),
          x_(Vector::Zero(n)),
          next_(n) {
        cg_.setMaxIterations(int(kSolveSteps));
        cg_.setTolerance(0.0f);  // no residual is small enough to stop at
        if (solver == Solver::Cg) cg_.compute(m_);
    }
    Solve(const Solve&) = delete;
    Solve& operator=(const Solve&) = delete;

    // One solve.
    void run() {
        if (solver_ == Solver::Relax) {
            x_.setZero();
            for (uint32_t step = 0; step < kSolveSteps; ++step) {
                next_ = b_;
                next_.noalias() -= m_ * x_;
                x_ = 0.25f * next_;
            }
            steps_ += kSolveSteps;
        } else {
            x_ = cg_.solve(b_);
            steps_ += uint64_t(cg_.iterations());  // the iterations the solver says it took
        }
    }

    [[nodiscard]] Solver solver() const { return solver_; }
    // How run() takes a solve, for a benchmark's row to say.
    [[nodiscard]] const char* method() const {
        return solver_ == Solver::Relax ? "Eigen: x = (b - R x) / 4, R sparse" : "Eigen::ConjugateGradient, no preconditioner";
    }
    [[nodiscard]] uint32_t n() const { return n_; }
    [[nodiscard]] const Vector& x() const { return x_; }
    // Steps taken over every solve so far.
    [[nodiscard]] uint64_t steps() const { return steps_; }

private:
    Solver solver_;
    uint32_t n_;
    Matrix m_;  // Jacobi: A without its diagonal; conjugate gradients: A
    Vector b_, x_, next_;
    Eigen::ConjugateGradient<Matrix, Eigen::Lower | Eigen::Upper, Eigen::IdentityPreconditioner> cg_;
    uint64_t steps_ = 0;
};

// x after the last solve against the reference's, to within allowed().
// `extraSteps` makes the reference take that many more, for the run that has
// to fail.
inline Drift judge(const Solve& solve, uint32_t extraSteps) {
    const std::vector<float> x(solve.x().data(), solve.x().data() + solve.x().size());
    return judgeToLargest("x", x, solved(solve.solver(), solve.n(), kSolveSteps + extraSteps),
                          allowed(solve.solver()));
}

// Empty if the steps Eigen says it took are the `steps` a time is divided
// by; else both numbers. `extraSolves` makes the run expect that many solves
// more, for the run that has to fail.
inline std::string miscounted(uint64_t taken, uint64_t steps, uint64_t extraSolves) {
    const uint64_t want = steps + extraSolves * kSolveSteps;
    if (taken == want) return std::string();
    return "Eigen took " + std::to_string(taken) + " steps, not " + std::to_string(want);
}

}  // namespace eigen
}  // namespace bench
