// The solve stories: a Poisson problem on a square grid taken through Jacobi
// steps or conjugate gradient iterations, worked out on the CPU, and how what
// a device computed is judged against that. No GL here: the suite is
// //test/unit:solve_test. The kernels and the device side are in solvers.h.
//
// The system is A x = b over n unknowns, a grid of side by side counted along
// its rows: A has 4 on the diagonal and -1 for each of an element's four
// neighbours, and nothing beyond the edge of the grid. b is in no pattern
// (rightHandSide()). A solve starts from x = 0 and takes kSolveSteps steps:
// too few to converge at any size the benchmarks run, so the numbers a step
// moves stay arbitrary and a step too many or too few is far from the result.
#pragma once

#include "bench/accuracy.h"
#include "bench/rounding.h"
#include "bench/story.h"
#include "glcb/reduce.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace bench {

// relax: a Jacobi step is one kernel, x = (b + the four neighbours of x) / 4.
// cg: a conjugate gradient iteration is three kernels and two dot products,
// whose scalars stay on the device.
enum class Solver { Relax, Cg };

// Every array of a solve lives in a texture.
inline std::string name(Solver solver) { return solver == Solver::Relax ? "relax/grid" : "cg/grid"; }

constexpr uint32_t kSolveSteps = 16;   // steps a solve takes from its start
constexpr uint32_t kSolveWindow = 64;  // terms a stage of a dot product folds into one

// The side of the grid of n unknowns.
inline uint32_t sideOf(uint32_t n) {
    const uint32_t side = uint32_t(std::lround(std::sqrt(double(n))));
    assert(side * side == n && "the unknowns of a solve are a square grid");
    return side;
}

// Element i of b: in [-0.5, 0.5), from the number a counted story starts its
// element from (countStart(), story.h, which says why not a ramp).
inline float rightHandSide(uint32_t i) { return float(countStart(i) >> 8) / 16777216.0f - 0.5f; }

namespace detail {

inline std::vector<float> rightHandSides(uint32_t n) {
    std::vector<float> b(n);
    for (uint32_t i = 0; i < n; ++i) b[i] = rightHandSide(i);
    return b;
}

// The neighbours of element i of v to its left and right, below and above.
struct Neighbours {
    float l, r, d, u;
};
inline Neighbours neighbours(const std::vector<float>& v, uint32_t side, uint32_t i) {
    const uint32_t col = i % side, row = i / side;
    return {col > 0 ? v[i - 1] : 0.0f, col < side - 1 ? v[i + 1] : 0.0f, row > 0 ? v[i - side] : 0.0f,
            row < side - 1 ? v[i + side] : 0.0f};
}

}  // namespace detail

// x after `steps` Jacobi steps from zero. The kernel adds b and the four
// neighbours in this order and multiplies by a quarter: additions in a fixed
// order and a product by a power of two, which no driver computes otherwise.
inline std::vector<float> relaxed(uint32_t n, uint32_t steps) {
    const uint32_t side = sideOf(n);
    const std::vector<float> b = detail::rightHandSides(n);
    std::vector<float> x(n, 0.0f), next(n);
    for (uint32_t step = 0; step < steps; ++step) {
        for (uint32_t i = 0; i < n; ++i) {
            const detail::Neighbours around = detail::neighbours(x, side, i);
            next[i] = (b[i] + around.l + around.r + around.d + around.u) * 0.25f;
        }
        x.swap(next);
    }
    return x;
}

// What a driver may do differently in a conjugate gradient iteration. GLSL
// ES 3.0 has no way to forbid fusing a product into the addition that
// follows it, which is one rounding where the reference has two, and a
// division is allowed a few ulps by the conformance suites. The reference
// does none of it; conjugate() takes a Leeway so that the suite can measure
// how far all of it together moves a solve (kCgUlpsOfLargest).
struct Leeway {
    bool fuseDots = false;      // the first stage of a dot product: sum = fma(a, b, sum)
    bool fuseUpdates = false;   // x + alpha p, r - alpha q and r + beta p
    uint32_t divisionUlps = 0;  // every quotient lands this many floats off (Division)
    bool reciprocal = false;    // every quotient is a product with the reciprocal: two roundings
};

// A driver's division: the quotient, `ulps` floats from where it rounds to,
// above it the first time, below it the next, and so on in turn. The
// quotient is the rounded one, or the product with the rounded reciprocal.
struct Division {
    uint32_t ulps = 0;
    bool up = false;
    bool reciprocal = false;
    float operator()(float a, float b) {
        float quotient = reciprocal ? quotientByReciprocal(a, b) : a / b;
        up = !up;
        const float towards = up ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0; i < ulps; ++i) quotient = std::nextafter(quotient, towards);
        return quotient;
    }
};

namespace detail {

// x * a + b with two roundings, or with one.
inline float madd(float x, float a, float b, bool fused) { return fused ? std::fma(x, a, b) : mulAdd(x, a, b); }

// a . b folded as a device folds it (glcb/reduce.h) whose textures are
// `maxSide` a side: the first stage adds kSolveWindow products into each of
// its elements, the later ones sum. The windows are blocks of the texture for
// a grid that takes rows of it, runs for a smaller one.
inline float dot(const std::vector<float>& a, const std::vector<float>& b, bool fused, uint32_t maxSide) {
    return glcb::reduce::foldedBy<float>(uint32_t(a.size()), kSolveWindow, maxSide,
                                         [&](float sum, uint32_t i) { return madd(a[i], b[i], sum, fused); });
}

}  // namespace detail

// x after `iterations` conjugate gradient iterations from zero, where the
// residual r and the first direction p are b:
//
//   q = A p                      4 p - l - r - d - u: a product by a power of two
//   alpha = r.r / p.q            the dot products folded as the device folds them
//   x = x + alpha p,  r = r - alpha q
//   beta = the new r.r / the old
//   p = r + beta p
//
// Every product is rounded to a float before it is added, and every quotient
// is the rounded one, unless `leeway` says otherwise.
// `maxSide` is the side of the textures of the context the solve is held
// against (caps().textureSize): the dot products are added in the order its
// rows give. Told nothing, the rows are kernel::kMaxRow long, as they are in
// any context that allows it for a grid that fits in them.
inline std::vector<float> conjugate(uint32_t n, uint32_t iterations, Leeway leeway = {},
                                    uint32_t maxSide = glcb::kernel::kMaxRow) {
    const uint32_t side = sideOf(n);
    std::vector<float> x(n, 0.0f), r = detail::rightHandSides(n), p = r, q(n);
    Division divide{leeway.divisionUlps, false, leeway.reciprocal};
    const auto dot = [&](const std::vector<float>& a, const std::vector<float>& b) {
        return detail::dot(a, b, leeway.fuseDots, maxSide);
    };
    const auto madd = [&](float a, float v, float to) { return detail::madd(a, v, to, leeway.fuseUpdates); };
    float rr = dot(r, r);
    for (uint32_t k = 0; k < iterations; ++k) {
        for (uint32_t i = 0; i < n; ++i) {
            const detail::Neighbours around = detail::neighbours(p, side, i);
            q[i] = 4.0f * p[i] - around.l - around.r - around.d - around.u;
        }
        const float alpha = divide(rr, dot(p, q));
        for (uint32_t i = 0; i < n; ++i) {
            x[i] = madd(alpha, p[i], x[i]);
            r[i] = madd(-alpha, q[i], r[i]);
        }
        const float next = dot(r, r);
        const float beta = divide(next, rr);
        for (uint32_t i = 0; i < n; ++i) p[i] = madd(beta, p[i], r[i]);
        rr = next;
    }
    return x;
}

// A way a CPU might round an iteration, and what to call it.
struct Rounding {
    std::string name;
    Leeway leeway;
};

// The roundings a device's solve is held against to tell which it took:
// every combination of quotients by the reciprocal, fused updates and fused
// dot products. The first is the reference's, which does none of them.
inline std::vector<Rounding> roundings() {
    std::vector<Rounding> all;
    for (uint32_t choice = 0; choice < 8; ++choice) {
        Rounding rounding;
        rounding.leeway.reciprocal = (choice & 1u) != 0;
        rounding.leeway.fuseUpdates = (choice & 2u) != 0;
        rounding.leeway.fuseDots = (choice & 4u) != 0;
        const auto named = [&](bool taken, const char* what) {
            if (taken) rounding.name += (rounding.name.empty() ? "" : ", ") + std::string(what);
        };
        named(rounding.leeway.reciprocal, "quotients by the reciprocal");
        named(rounding.leeway.fuseUpdates, "fused updates");
        named(rounding.leeway.fuseDots, "fused dot products");
        if (choice == 0) rounding.name = "every operation rounded";
        all.push_back(rounding);
    }
    return all;
}

// How far a solve is from the CPU's with one of the roundings, in ulps of
// the largest element.
struct Distance {
    std::string from;
    uint32_t ulps = 0;
};

// How far x, a solve of `iterations` iterations over n unknowns, is from the
// CPU's with each of the roundings: 0 from the one it took.
inline std::vector<Distance> ulpsFromEach(uint32_t n, const std::vector<float>& x, uint32_t iterations,
                                          uint32_t maxSide = glcb::kernel::kMaxRow) {
    assert(x.size() == n && "a solution has an element for every unknown");
    std::vector<Distance> distances;
    for (const Rounding& rounding : roundings()) {
        const std::vector<float> want = conjugate(n, iterations, rounding.leeway, maxSide);
        const uint32_t ulps = compareToLargest(x.data(), want.data(), n, std::numeric_limits<uint32_t>::max()).worst;
        distances.push_back({rounding.name, ulps});
    }
    return distances;
}

// Those distances, a line a rounding.
inline std::string saidOfEach(uint32_t n, uint32_t iterations, const std::vector<Distance>& distances) {
    std::string said = "cg over " + std::to_string(n) + " after " + std::to_string(iterations) +
                       " iterations, in ulps of the largest element from a CPU's with";
    for (const Distance& distance : distances) said += "\n  " + distance.from + ": " + std::to_string(distance.ulps);
    return said;
}

// x after `steps` steps of the solver from zero, by the reference.
inline std::vector<float> solved(Solver solver, uint32_t n, uint32_t steps, uint32_t maxSide = glcb::kernel::kMaxRow) {
    return solver == Solver::Relax ? relaxed(n, steps) : conjugate(n, steps, Leeway{}, maxSide);
}

// How far a device's conjugate gradients may be from the reference after a
// solve, in ulps of the largest element of x (compareToLargest(),
// accuracy.h). Worked out on the CPU with every product fused and every
// quotient 8 floats off, which is more than a driver is allowed, a solve
// stays within 33 on grids of 32 to 2048 a side. An iteration too many or too
// few is about a million. Jacobi is allowed nothing: see relaxed().
constexpr uint32_t kCgUlpsOfLargest = 256;

// Floats judged by the largest of those expected: `wrong` is empty if every
// element is within `allowed` ulps of it.
inline Drift judgeToLargest(const char* which, const std::vector<float>& got, const std::vector<float>& want,
                            uint32_t allowed) {
    if (got.size() != want.size())
        return Drift{std::string(which) + " holds " + std::to_string(got.size()) + " elements, not " +
                         std::to_string(want.size()),
                     0, 0};
    const Accuracy found = compareToLargest(got.data(), want.data(), want.size(), allowed);
    if (found.ok()) return Drift{std::string(), found.worst, found.off};
    char values[64];
    std::snprintf(values, sizeof values, "%.9g, not %.9g", double(got[found.at]), double(want[found.at]));
    return Drift{std::to_string(found.wrong) + " of " + std::to_string(want.size()) + " elements of " + which +
                     " are more than " + std::to_string(allowed) +
                     " ulps of the largest element from the CPU's, the worst " + std::to_string(found.worst) + " at " +
                     std::to_string(found.at) + ": " + values,
                 found.worst, found.off};
}

// The x a device read back after a solve of kSolveSteps steps over n
// unknowns, against the reference's: Jacobi to the bit, conjugate gradients
// to within kCgUlpsOfLargest. `extraSteps` makes the reference take that
// many more, for the run that has to fail.
inline Drift judgeSolve(Solver solver, uint32_t n, const std::vector<float>& x, uint32_t extraSteps,
                        uint32_t maxSide = glcb::kernel::kMaxRow) {
    const std::vector<float> want = solved(solver, n, kSolveSteps + extraSteps, maxSide);
    return solver == Solver::Relax ? judge("x", x, want, 0) : judgeToLargest("x", x, want, kCgUlpsOfLargest);
}

// A run is held to its solves. Every solve starts again from zero, so x says
// nothing of how many there were: the restart of a solve therefore adds 1 to
// every element of a tally, which is read after the run. Empty if `steps`
// steps are whole solves of kSolveSteps and every element of the tally counts
// that many; else what is not so. `extraSolves` makes the run expect that
// many more, for the run that has to fail.
inline std::string mistallied(const std::vector<uint32_t>& tally, size_t n, uint64_t steps, uint64_t extraSolves) {
    if (steps % kSolveSteps != 0)
        return std::to_string(steps) + " steps are no whole number of solves of " + std::to_string(kSolveSteps);
    if (tally.size() != n)
        return "the tally holds " + std::to_string(tally.size()) + " elements, not " + std::to_string(n);
    const uint64_t want = steps / kSolveSteps + extraSolves;
    for (size_t i = 0; i < n; ++i)
        if (tally[i] != want)
            return "over " + std::to_string(steps) + " steps element " + std::to_string(i) + " of the tally counts " +
                   std::to_string(tally[i]) + " solves, not " + std::to_string(want);
    return std::string();
}

// A solve gathers arrays that live in textures only: the device copies none.
inline uint64_t copies(Solver, uint64_t) { return 0; }

// Empty if the device made no copy over `steps` steps of a solve; else both
// numbers. `extra` makes the story expect that many, for the run that has to fail.
inline std::string miscopied(Solver solver, uint64_t steps, uint64_t made, uint64_t extra) {
    return miscopied(steps, made, copies(solver, steps) + extra);
}

// The parts of an iteration of conjugate gradients, in the order they are
// taken: q = A p, the dot product p.q, x and r moved along p and q, the dot
// product r.r, and the next direction.
enum class Part { Apply, Pq, Advance, Rr, Direct };
constexpr Part kParts[] = {Part::Apply, Part::Pq, Part::Advance, Part::Rr, Part::Direct};

inline const char* name(Part part) {
    switch (part) {
        case Part::Apply: return "apply";
        case Part::Pq: return "pq";
        case Part::Advance: return "advance";
        case Part::Rr: return "rr";
        default: return "direct";
    }
}

// A part taken again, `extra` times more in every iteration. Each part
// writes arrays it does not read, so taking it again leaves the solve as it
// was: what it adds is its own time, which is how a part is timed.
struct Again {
    Part part = Part::Apply;
    uint32_t extra = 0;
};

// The dispatches a part is: a kernel is one, a dot product one a stage of its reduction.
inline uint32_t draws(Part part, uint32_t n) {
    return part == Part::Pq || part == Part::Rr ? uint32_t(glcb::reduce::stages(n, kSolveWindow).size()) : 1;
}

// The dispatches the device draws (Device::dispatches) over `steps` steps of
// whole solves. Jacobi's solve is its restart and a dispatch a step. A solve
// by conjugate gradients is its restart with the first r.r, and the five
// parts an iteration, with the part that is taken again that many more.
inline uint64_t draws(Solver solver, uint32_t n, uint64_t steps, Again again = Again{}) {
    const uint64_t solves = steps / kSolveSteps;
    if (solver == Solver::Relax) return solves + steps;
    uint64_t iteration = uint64_t(again.extra) * draws(again.part, n);
    for (const Part part : kParts) iteration += draws(part, n);
    return solves * (1 + draws(Part::Rr, n)) + steps * iteration;
}

// Empty if the device drew what the steps call for; else both counts.
// `extra` makes the run expect that many more, for the run that has to fail.
inline std::string misdrawn(Solver solver, uint32_t n, uint64_t steps, uint64_t made, Again again, uint64_t extra) {
    const uint64_t want = draws(solver, n, steps, again) + extra;
    if (made == want) return std::string();
    return "over " + std::to_string(steps) + " steps the device drew " + std::to_string(made) + " dispatches, not " +
           std::to_string(want);
}

// What a part takes: the time a step has more when the part is taken `extra`
// times more, a time more.
inline double spent(double plain, double again, uint32_t extra) { return (again - plain) / double(extra); }

}  // namespace bench
