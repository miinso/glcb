// The problem the race demo solves, worked out on the CPU: the charges that
// are its right-hand side, and the residual b - A x that a device's x is
// held against. A is the benchmark's (bench/solve.h): 4 on the diagonal, -1
// for each of a cell's four neighbours, zero beyond the edge of a square
// grid. GL-free: its suite is test/unit/race_problem_test.cc.
#pragma once

#include "bench/solve.h"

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

// b - A x, each cell as the demo's kernel works it out:
// b - ((((4 x - left) - right) - below) - above).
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

// How much of b is left: |b - A x| / |b|, the first as the device sums it.
inline double residualOf(const std::vector<float>& b, const std::vector<float>& x, uint32_t side, uint32_t maxSide) {
    const double size = normOf(b);
    assert(size > 0.0 && "a residual is measured against a right-hand side");
    return std::sqrt(double(foldedSquares(leftOver(b, x, side), maxSide))) / size;
}

}  // namespace race
