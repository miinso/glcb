// The problem the race demo solves, worked out on the CPU: the charges that
// are its right-hand side, the medium round them and the A it makes, the
// residual b - A x that a device's x is held against, and the solvers' x as
// the device takes their steps. In vacuum A is the benchmark's
// (bench/solve.h): 4 on the diagonal, -1 for each of a cell's four
// neighbours, zero beyond the edge of a square grid. GL-free: its suite is
// test/unit/race_problem_test.cc.
#pragma once

#include "bench/solve.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace race {

// A disc of charge: its middle and its radius as fractions of the grid's
// side, and what every cell in it holds.
struct Charge {
    float x, y, radius, value;
};

// As much charge above zero as below, so the potential is of both colours;
// none of them near another or near the edge.
inline const std::array<Charge, 5>& discs() {
    static const std::array<Charge, 5> all = {{{0.30f, 0.34f, 0.040f, 1.0f},
                                               {0.70f, 0.28f, 0.035f, -1.0f},
                                               {0.60f, 0.72f, 0.035f, 1.0f},
                                               {0.24f, 0.76f, 0.030f, -1.0f},
                                               {0.50f, 0.50f, 0.026f, -1.0f}}};
    return all;
}

// v * v, rounded to a float before anything is added to it: through a
// volatile, so that no build fuses the multiply into the addition after it.
// bench::mulAdd keeps only its own product apart; a product passed to it as
// the addend is fused with its addition once it is inlined.
inline float squared(float v) {
    const volatile float square = v * v;
    return square;
}

// a * b, rounded to a float before anything is added to it or taken from it,
// as squared() rounds a square.
inline float product(float a, float b) {
    const volatile float p = a * b;
    return p;
}

// The right-hand side on a grid of `side` by `side`: a disc's value in the
// cells whose middle is inside it, zero in the others. Both squares of the
// distance are rounded before they are added, whatever the build fuses: on a
// grid of 365 a side a cell is inside the first disc that way and outside it
// where the square of its height is fused into the addition.
inline std::vector<float> charges(uint32_t side) {
    std::vector<float> b(size_t(side) * side, 0.0f);
    for (uint32_t row = 0; row < side; ++row)
        for (uint32_t col = 0; col < side; ++col)
            for (const Charge& c : discs()) {
                const float dx = (float(col) + 0.5f) / float(side) - c.x, dy = (float(row) + 0.5f) / float(side) - c.y;
                if (squared(dx) + squared(dy) < c.radius * c.radius) b[size_t(row) * side + col] = c.value;
            }
    return b;
}

// What fills the grid round the charges.
enum class Medium {
    Vacuum,  // a permittivity of 1 everywhere
    Slab,    // a slab of water across the middle, from edge to edge
};

constexpr float kWater = 80.0f;                          // water's permittivity, of vacuum's
constexpr float kSlabBelow = 0.42f, kSlabAbove = 0.58f;  // the slab's faces, as fractions of the side from the bottom

// The permittivity of every cell of a grid of `side` by `side`: water in the
// cells whose middle is between the slab's faces, where there is a slab, and
// 1 in the others. The slab holds the middle charge.
inline std::vector<float> permittivity(uint32_t side, Medium medium) {
    std::vector<float> e(size_t(side) * side, 1.0f);
    if (medium == Medium::Vacuum) return e;
    for (uint32_t row = 0; row < side; ++row) {
        const float middle = (float(row) + 0.5f) / float(side);
        if (middle <= kSlabBelow || middle >= kSlabAbove) continue;
        std::fill_n(e.begin() + std::ptrdiff_t(row) * side, side, kWater);
    }
    return e;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

// A as each row's five entries: a cell takes its four neighbours' potential
// through the faces between them.
struct Stencil {
    uint32_t side = 0;
    std::vector<float> faces;     // four a cell, to the left, right, below and above: a texel's x, y, z and w
    std::vector<float> diagonal;  // ((left + right) + below) + above, each sum rounded
    std::vector<float> inverse;   // 1 / diagonal, rounded once: Jacobi's preconditioner
};

// The face between two cells of permittivities a and b: their harmonic mean,
// 2 a b / (a + b), the two halves of the way from middle to middle in
// series. Worked out in doubles and rounded once: the same both ways round.
inline float face(float a, float b) { return float(2.0 * double(a) * double(b) / (double(a) + double(b))); }

// A of the permittivities e of a grid of `side` by `side`: -face to each
// neighbour and the faces' sum on the diagonal. Beyond the edge the potential
// is zero and the face is the cell's own permittivity, so that in vacuum A
// is the benchmark's: 4 on the diagonal and -1 for each neighbour.
inline Stencil stencil(uint32_t side, const std::vector<float>& e) {
    assert(e.size() == size_t(side) * side && "a permittivity for every cell");
    assert(std::all_of(e.begin(), e.end(), [](float v) { return v > 0.0f; }) && "a permittivity is above zero");
    Stencil a;
    a.side = side;
    a.faces.resize(4 * e.size());
    a.diagonal.resize(e.size());
    a.inverse.resize(e.size());
    for (uint32_t row = 0; row < side; ++row)
        for (uint32_t col = 0; col < side; ++col) {
            const size_t i = size_t(row) * side + col;
            float* k = &a.faces[4 * i];
            k[0] = col > 0 ? face(e[i], e[i - 1]) : e[i];
            k[1] = col < side - 1 ? face(e[i], e[i + 1]) : e[i];
            k[2] = row > 0 ? face(e[i], e[i - side]) : e[i];
            k[3] = row < side - 1 ? face(e[i], e[i + side]) : e[i];
            a.diagonal[i] = ((k[0] + k[1]) + k[2]) + k[3];
            a.inverse[i] = 1.0f / a.diagonal[i];
        }
    return a;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

inline Stencil stencil(uint32_t side, Medium medium) { return stencil(side, permittivity(side, medium)); }

namespace detail {

// (A v) of cell i as the device's kernel works it out:
// (((diagonal v - left v) - right v) - below v) - above v, every product
// rounded before it is taken away.
inline float applied(const Stencil& a, const std::vector<float>& v, uint32_t i) {
    const bench::detail::Neighbours around = bench::detail::neighbours(v, a.side, i);
    const float* k = &a.faces[4 * size_t(i)];
    float sum = product(a.diagonal[i], v[i]);
    sum = sum - product(k[0], around.l);
    sum = sum - product(k[1], around.r);
    sum = sum - product(k[2], around.d);
    return sum - product(k[3], around.u);
}

}  // namespace detail

// b - A x of every cell, A worked out as detail::applied() does.
inline std::vector<float> leftOver(const std::vector<float>& b, const std::vector<float>& x, const Stencil& a) {
    assert(b.size() == a.diagonal.size() && x.size() == b.size() &&
           "the right-hand side and x have an element for every cell");
    std::vector<float> left(b.size());
    for (uint32_t i = 0; i < left.size(); ++i) left[i] = b[i] - detail::applied(a, x, i);
    return left;
}

// b - A x in vacuum, each cell as the demo's kernel works it out:
// b - ((((4 x - left) - right) - below) - above). The bits of the stencil of
// vacuum, with no stencil made: a product by 4 or by 1 is exact.
inline std::vector<float> leftOver(const std::vector<float>& b, const std::vector<float>& x, uint32_t side) {
    assert(b.size() == size_t(side) * side && x.size() == b.size() &&
           "the right-hand side and x have an element for every cell");
    std::vector<float> left(b.size());
    for (uint32_t i = 0; i < left.size(); ++i) {
        const bench::detail::Neighbours around = bench::detail::neighbours(x, side, i);
        left[i] = b[i] - (4.0f * x[i] - around.l - around.r - around.d - around.u);
    }
    return left;
}

// The sum of the squares of v as the device's reduction leaves it on a
// context whose textures are `maxSide` a side: folded 64 at a time, in
// blocks of the texture or in runs of the index as glcb/reduce.h folds them,
// every square rounded before it is added.
inline float foldedSquares(const std::vector<float>& v, uint32_t maxSide) {
    return bench::detail::dot(v, v, false, maxSide);
}

// The size of a right-hand side: the root of the sum of its squares, in doubles.
inline double normOf(const std::vector<float>& b) {
    double sum = 0.0;
    for (const float v : b) sum += double(v) * double(v);
    return std::sqrt(sum);
}

namespace detail {

// |left| / |b|, the first as the device sums it.
inline double residualOf(const std::vector<float>& b, const std::vector<float>& left, uint32_t maxSide) {
    const double size = normOf(b);
    assert(size > 0.0 && "a residual is measured against a right-hand side");
    return std::sqrt(double(foldedSquares(left, maxSide))) / size;
}

}  // namespace detail

// How much of b is left: |b - A x| / |b|, the first as the device sums it.
inline double residualOf(const std::vector<float>& b, const std::vector<float>& x, const Stencil& a, uint32_t maxSide) {
    return detail::residualOf(b, leftOver(b, x, a), maxSide);
}

// The same in vacuum, with no stencil made.
inline double residualOf(const std::vector<float>& b, const std::vector<float>& x, uint32_t side, uint32_t maxSide) {
    return detail::residualOf(b, leftOver(b, x, side), maxSide);
}

// x after `steps` Jacobi steps from zero, as the device's kernel takes a
// step: ((((b + left x) + right x) + below x) + above x) times the inverse of
// the diagonal, every product rounded before it is added. In vacuum that is
// (b + the four neighbours) / 4, the benchmark's step.
inline std::vector<float> relaxed(const std::vector<float>& b, const Stencil& a, uint32_t steps) {
    assert(b.size() == a.diagonal.size() && "a right-hand side for every cell");
    std::vector<float> x(b.size(), 0.0f), next(b.size());
    for (uint32_t step = 0; step < steps; ++step) {
        for (uint32_t i = 0; i < x.size(); ++i) {
            const bench::detail::Neighbours around = bench::detail::neighbours(x, a.side, i);
            const float* k = &a.faces[4 * size_t(i)];
            float sum = b[i] + product(k[0], around.l);
            sum = sum + product(k[1], around.r);
            sum = sum + product(k[2], around.d);
            sum = sum + product(k[3], around.u);
            next[i] = product(sum, a.inverse[i]);
        }
        x.swap(next);
    }
    return x;
}

// What conjugate gradients take z = M^-1 r to be: r itself, or r times the
// inverse of the diagonal (Jacobi's, Eigen's default and Ginkgo's scalar one).
enum class Preconditioner { None, Jacobi };

// x after `iterations` iterations of conjugate gradients from zero, as the
// device takes them:
//
//   z = M^-1 r,  p = z,  rz = r.z                       the start
//   q = A p                                             detail::applied()
//   alpha = rz / p.q
//   x = x + alpha p,  r = r - alpha q
//   z = M^-1 r,  beta = the new r.z / the old,  p = z + beta p
//
// Every product is rounded before it is added, every quotient is the rounded
// one, and the dot products are folded as a device whose textures are
// `maxSide` a side folds them. With no preconditioner, in vacuum, that is the
// benchmark's reference (bench::conjugate); with Jacobi's it is the same x
// there, since z is a quarter of r.
inline std::vector<float> conjugate(const std::vector<float>& b, const Stencil& a, uint32_t iterations,
                                    Preconditioner m, uint32_t maxSide) {
    assert(b.size() == a.diagonal.size() && "a right-hand side for every cell");
    const size_t n = b.size();
    std::vector<float> x(n, 0.0f), r = b, z(n), q(n);
    const auto precondition = [&] {
        for (size_t i = 0; i < n; ++i) z[i] = m == Preconditioner::Jacobi ? product(a.inverse[i], r[i]) : r[i];
    };
    const auto dot = [&](const std::vector<float>& u, const std::vector<float>& v) {
        return bench::detail::dot(u, v, false, maxSide);
    };
    precondition();
    std::vector<float> p = z;
    float rz = dot(r, z);
    for (uint32_t k = 0; k < iterations; ++k) {
        for (uint32_t i = 0; i < n; ++i) q[i] = detail::applied(a, p, i);
        const float alpha = rz / dot(p, q);
        for (size_t i = 0; i < n; ++i) {
            x[i] = x[i] + product(alpha, p[i]);
            r[i] = r[i] + product(-alpha, q[i]);
        }
        precondition();
        const float next = dot(r, z);
        const float beta = next / rz;
        for (size_t i = 0; i < n; ++i) p[i] = z[i] + product(beta, p[i]);
        rz = next;
    }
    return x;
}

}  // namespace race
