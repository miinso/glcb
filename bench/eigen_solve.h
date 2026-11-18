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
    // x as plain floats, and what it is allowed: what judge() takes of any solve.
    [[nodiscard]] std::vector<float> values() const { return std::vector<float>(x_.data(), x_.data() + x_.size()); }
    [[nodiscard]] uint32_t allowed() const { return eigen::allowed(solver_); }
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

// The same solves with no matrix: the grid is an Eigen array with a border
// of zeros around it, and the stencil is written out a row at a time, each
// row one expression over five segments. That is what the kernels do, and
// about the best one thread does on a grid; with OpenMP on (_OPENMP) the rows
// of a grid of 256 a side or more are shared out among the threads.
//
// Jacobi adds b and the four neighbours in the reference's order, so its x
// is the reference's to the bit and is allowed nothing. Conjugate gradients
// add each dot product up a row at a time and then the rows in their order,
// which is not the reference's order but is one order whatever the threads
// do, so a solve is the same every time. And a row is a short sum: on grids of 32 to 2048 a side x stays within 27 ulps of the
// largest element (SSE2, AVX2 with fused multiply-adds, one thread or four),
// where the solver with a matrix is 5126 away. So they are allowed what a
// driver's are (kCgUlpsOfLargest).
class StencilSolve {
public:
    // The side from which the rows are shared out among threads: on a smaller
    // grid waking them costs more than the rows do.
    static constexpr Eigen::Index kSideWorthThreads = 256;

    StencilSolve(Solver solver, uint32_t n)
        : solver_(solver), n_(n), side_(Eigen::Index(sideOf(n))), b_(zeros()), x_(zeros()), next_(zeros()) {
        for (Eigen::Index row = 0; row < side_; ++row)
            for (Eigen::Index col = 0; col < side_; ++col)
                b_(row + 1, col + 1) = rightHandSide(uint32_t(row * side_ + col));
        if (solver == Solver::Cg) r_ = p_ = q_ = zeros();
        ofRow_.assign(size_t(side_) + 1, 0.0f);
    }

    // One solve.
    void run() {
        if (solver_ == Solver::Relax) relax();
        else conjugate();
        steps_ += kSolveSteps;
    }

    [[nodiscard]] Solver solver() const { return solver_; }
    [[nodiscard]] const char* method() const {
        return solver_ == Solver::Relax ? "Eigen arrays: x = (b + l + r + d + u) / 4, a row at a time"
                                        : "Eigen arrays: conjugate gradients, the stencil a row at a time";
    }
    [[nodiscard]] uint32_t n() const { return n_; }
    // x without its border, counted along its rows.
    [[nodiscard]] std::vector<float> values() const {
        std::vector<float> x(n_);
        for (Eigen::Index row = 0; row < side_; ++row)
            for (Eigen::Index col = 0; col < side_; ++col) x[size_t(row * side_ + col)] = x_(row + 1, col + 1);
        return x;
    }
    [[nodiscard]] uint32_t allowed() const { return solver_ == Solver::Relax ? 0 : kCgUlpsOfLargest; }
    [[nodiscard]] uint64_t steps() const { return steps_; }

private:
    using Grid = Eigen::Array<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    [[nodiscard]] Grid zeros() const { return Grid::Zero(side_ + 2, side_ + 2); }

    // A dot product from its rows' shares, added in the order of the rows:
    // whichever thread worked a row out, the sum is the same.
    [[nodiscard]] float ofRows() const {
        float sum = 0.0f;
        for (Eigen::Index row = 1; row <= side_; ++row) sum += ofRow_[size_t(row)];
        return sum;
    }

    void relax() {
        const Eigen::Index s = side_;
        x_.setZero();
        for (uint32_t step = 0; step < kSolveSteps; ++step) {
#ifdef _OPENMP
#pragma omp parallel for if (s >= kSideWorthThreads)
#endif
            for (Eigen::Index row = 1; row <= s; ++row)
                next_.row(row).segment(1, s) = (b_.row(row).segment(1, s) + x_.row(row).segment(0, s) +
                                                x_.row(row).segment(2, s) + x_.row(row - 1).segment(1, s) +
                                                x_.row(row + 1).segment(1, s)) *
                                               0.25f;
            x_.swap(next_);
        }
    }

    void conjugate() {
        const Eigen::Index s = side_;
        x_.setZero();
        r_ = b_;
        p_ = b_;
#ifdef _OPENMP
#pragma omp parallel for if (s >= kSideWorthThreads)
#endif
        for (Eigen::Index row = 1; row <= s; ++row) ofRow_[size_t(row)] = r_.row(row).segment(1, s).square().sum();
        float rr = ofRows();
        for (uint32_t k = 0; k < kSolveSteps; ++k) {
#ifdef _OPENMP
#pragma omp parallel for if (s >= kSideWorthThreads)
#endif
            for (Eigen::Index row = 1; row <= s; ++row) {
                q_.row(row).segment(1, s) = 4.0f * p_.row(row).segment(1, s) - p_.row(row).segment(0, s) -
                                            p_.row(row).segment(2, s) - p_.row(row - 1).segment(1, s) -
                                            p_.row(row + 1).segment(1, s);
                ofRow_[size_t(row)] = (p_.row(row).segment(1, s) * q_.row(row).segment(1, s)).sum();
            }
            const float alpha = rr / ofRows();
#ifdef _OPENMP
#pragma omp parallel for if (s >= kSideWorthThreads)
#endif
            for (Eigen::Index row = 1; row <= s; ++row) {
                x_.row(row).segment(1, s) += alpha * p_.row(row).segment(1, s);
                r_.row(row).segment(1, s) -= alpha * q_.row(row).segment(1, s);
                ofRow_[size_t(row)] = r_.row(row).segment(1, s).square().sum();
            }
            const float next = ofRows();
            const float beta = next / rr;
#ifdef _OPENMP
#pragma omp parallel for if (s >= kSideWorthThreads)
#endif
            for (Eigen::Index row = 1; row <= s; ++row)
                p_.row(row).segment(1, s) = r_.row(row).segment(1, s) + beta * p_.row(row).segment(1, s);
            rr = next;
        }
    }

    Solver solver_;
    uint32_t n_;
    Eigen::Index side_;
    Grid b_, x_, next_, r_, p_, q_;  // each with its border of zeros, which nothing writes
    std::vector<float> ofRow_;       // a row's share of a dot product, by its number in the grid
    uint64_t steps_ = 0;
};

// x after a solve's last solve against the reference's, to within what the
// solve is allowed. `extraSteps` makes the reference take that many more,
// for the run that has to fail.
template <class AnySolve>
Drift judge(const AnySolve& solve, uint32_t extraSteps) {
    return judgeToLargest("x", solve.values(), solved(solve.solver(), solve.n(), kSolveSteps + extraSteps),
                          solve.allowed());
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
