// The solve stories on a device, for the program on a native driver
// (dispatch_bench.cc) and for the page in a browser (dispatch_page.cc): the
// Poisson problem of solve.h taken through Jacobi steps or conjugate
// gradient iterations, every array in a texture.
//
//   relax    a step is one draw: x = (b + the four neighbours of x) / 4,
//            between two arrays, the steps of a solve one repeat command
//   cg       an iteration is three kernels and two dot products. The vectors
//            and the scalars stay on the device: a dot product is a
//            reduction (Device::createReduction), and the kernel that needs
//            alpha or beta gathers the one element each reduction ends in.
//            On a grid of 128 by 128 that is 9 draws an iteration.
//
// A solve is a restart, one draw that puts x at zero (and r and p at b), and
// kSolveSteps steps. A run is some solves one after another: each ends where
// the last did, so the numbers stay arbitrary however long the run, and the
// CPU's reference is one solve whatever was timed. The time of a step
// therefore has a sixteenth of a restart in it. x cannot say how many solves
// a run took, so the restart also adds 1 to every element of a tally, and a
// run is held to that (mistallied()).
#pragma once

#include "bench/rounding.h"
#include "bench/solve.h"
#include "bench/stories.h"
#include "glcb/glcb.h"
#include "glcb/kernel.h"
#include "glcb/reduce.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace bench {

// The side of the grid, as the kernels that look at neighbours take it.
struct Side {
    int32_t side, pad[3];
};

namespace detail {

// The GLSL the kernels that look at neighbours start with: the element's four
// neighbours in the gathered array `from`, zero beyond the edge of the grid.
inline std::string neighboursOf(const std::string& from) {
    return "int col = gid % P.side, row = gid / P.side;\n"
           "float l = col > 0 ? load_" + from + "(gid - 1) : 0.0;\n"
           "float r = col < P.side - 1 ? load_" + from + "(gid + 1) : 0.0;\n"
           "float d = row > 0 ? load_" + from + "(gid - P.side) : 0.0;\n"
           "float u = row < P.side - 1 ? load_" + from + "(gid + P.side) : 0.0;\n";
}

// A Jacobi step: x = (b + the four neighbours of the x it gathers) / 4.
inline glcb::kernel::Kernel relaxKernel() {
    const glcb::kernel::Type f32{glcb::kernel::Scalar::F32, 1}, i32{glcb::kernel::Scalar::I32, 1};
    glcb::kernel::Kernel k;
    k.name = "relax";
    k.in = {{"b", f32}};
    k.gather = {{"x", f32}};
    k.out = {{"x", f32}};
    k.params = {{"side", i32}};
    k.body = neighboursOf("x") + "s.x = (s.b + l + r + d + u) * 0.25;";
    return k;
}

// The three kernels of a conjugate gradient iteration.
// q = A p
inline glcb::kernel::Kernel applyKernel() {
    const glcb::kernel::Type f32{glcb::kernel::Scalar::F32, 1}, i32{glcb::kernel::Scalar::I32, 1};
    glcb::kernel::Kernel k;
    k.name = "apply";
    k.gather = {{"p", f32}};
    k.out = {{"q", f32}};
    k.params = {{"side", i32}};
    k.body = neighboursOf("p") + "s.q = 4.0 * load_p(gid) - l - r - d - u;";
    return k;
}
// x += alpha p, r -= alpha q, with alpha = r.r / p.q
inline glcb::kernel::Kernel advanceKernel() {
    const glcb::kernel::Type f32{glcb::kernel::Scalar::F32, 1};
    glcb::kernel::Kernel k;
    k.name = "advance";
    k.in = {{"x", f32}, {"r", f32}, {"p", f32}, {"q", f32}};
    k.gather = {{"rr", f32}, {"pq", f32}};
    k.out = {{"x", f32}, {"r", f32}};
    k.body = "float alpha = load_rr(0) / load_pq(0);\ns.x = s.x + alpha * s.p;\ns.r = s.r - alpha * s.q;";
    return k;
}
// p = r + beta p, with beta = the new r.r / the old
inline glcb::kernel::Kernel directKernel() {
    const glcb::kernel::Type f32{glcb::kernel::Scalar::F32, 1};
    glcb::kernel::Kernel k;
    k.name = "direct";
    k.in = {{"r", f32}, {"p", f32}};
    k.gather = {{"next", f32}, {"last", f32}};
    k.out = {{"p", f32}};
    k.body = "float beta = load_next(0) / load_last(0);\ns.p = s.r + beta * s.p;";
    return k;
}

// The two dot products of an iteration, as terms of a reduction.
constexpr const char* kTermOfRr = "load_r(i) * load_r(i)";
constexpr const char* kTermOfPq = "load_p(i) * load_q(i)";

}  // namespace detail

// What a solve story runs on. x, and for conjugate gradients r and p, each
// go back and forth between two arrays: phase f of a step reads the arrays
// [f] and writes the others, so an even number of steps ends in [0]. The
// tally goes back and forth too: the restart of the stage's solve k reads
// tally[k % 2] and writes the other.
struct SolveStage {
    Solver solver{};
    uint32_t n = 0;
    int32_t side = 0;
    glcb::ArrayId b = 0, q = 0, x[2] = {}, r[2] = {}, p[2] = {}, tally[2] = {};
    glcb::ComputePipelineId restart = 0, relax = 0, apply = 0, advance = 0, direct = 0;
    glcb::BindGroupId restarts[2] = {}, relaxes[2] = {}, applies[2] = {}, advances[2] = {}, directs[2] = {};
    // r.r over r[f], which is the old one of phase f and the new one of the other, and p.q over p[f].
    glcb::Reduction rr[2], pq[2];
    std::string why;  // why there is none, when ok() is false

    [[nodiscard]] bool ok() const { return why.empty(); }
};

inline SolveStage solveStage(glcb::Device& dev, Solver solver, uint32_t n) {
    using glcb::Bind;
    using glcb::kernel::Home;
    using glcb::kernel::Kernel;
    using glcb::kernel::Layout;
    using glcb::kernel::Program;
    const glcb::kernel::Type f32{glcb::kernel::Scalar::F32, 1}, u32{glcb::kernel::Scalar::U32, 1};

    SolveStage s;
    s.solver = solver;
    s.n = n;
    s.side = int32_t(sideOf(n));
    // The first thing that could not be made is why there is no stage: what
    // follows it fails for want of it.
    std::string why;
    const auto made = [&](uint32_t id) {
        if (id == 0 && s.why.empty()) s.why = "no solve stage: " + why;
        return id;
    };
    const auto pipeline = [&](const Kernel& kernel) {
        Layout textures;
        textures.in.assign(kernel.in.size(), Home::Texture);
        textures.out.assign(kernel.out.size(), Home::Texture);
        return made(dev.createComputePipeline(Program{{&kernel}}, textures, &why));
    };
    const auto array = [&](const float* data) { return made(dev.createArray(f32, n, data, Home::Texture, &why)); };
    const auto group = [&](glcb::ComputePipelineId of, const std::vector<Bind>& in, const std::vector<Bind>& out,
                           const std::vector<Bind>& gather) {
        return s.ok() ? made(dev.createBindGroup(of, in, out, gather, &why)) : 0;
    };

    // An array that cannot be made says so before a right-hand side of that size is worked out.
    for (glcb::ArrayId& id : s.x) id = array(nullptr);
    if (!s.ok()) return s;
    std::vector<float> rhs(n);
    for (uint32_t i = 0; i < n; ++i) rhs[i] = rightHandSide(i);
    s.b = array(rhs.data());
    const std::vector<uint32_t> none(n, 0u);
    for (int f = 0; f < 2; ++f) s.tally[f] = made(dev.createArray(u32, n, none.data(), Home::Texture, &why));

    if (solver == Solver::Relax) {
        Kernel clear;  // x = 0, and one more solve
        clear.name = "clear";
        clear.in = {{"tally", u32}};
        clear.out = {{"x", f32}, {"tally", u32}};
        clear.body = "s.x = 0.0;\ns.tally = s.tally + 1u;";
        s.restart = pipeline(clear);
        s.relax = pipeline(detail::relaxKernel());
        for (int f = 0; f < 2; ++f) {
            s.restarts[f] = group(s.restart, {{"tally", s.tally[f]}}, {{"x", s.x[0]}, {"tally", s.tally[1 - f]}}, {});
            s.relaxes[f] = group(s.relax, {{"b", s.b}}, {{"x", s.x[1 - f]}}, {{"x", s.x[f]}});
        }
        return s;
    }

    Kernel start;  // from x = 0 the residual and the first direction are b; and one more solve
    start.name = "start";
    start.in = {{"b", f32}, {"tally", u32}};
    start.out = {{"x", f32}, {"r", f32}, {"p", f32}, {"tally", u32}};
    start.body = "s.x = 0.0;\ns.r = s.b;\ns.p = s.b;\ns.tally = s.tally + 1u;";
    s.restart = pipeline(start);
    s.apply = pipeline(detail::applyKernel());
    s.advance = pipeline(detail::advanceKernel());
    s.direct = pipeline(detail::directKernel());
    for (int f = 0; f < 2; ++f) {
        s.r[f] = array(nullptr);
        s.p[f] = array(nullptr);
    }
    s.q = array(nullptr);
    for (int f = 0; f < 2 && s.ok(); ++f) {
        s.rr[f] = dev.createReduction(f32, kSolveWindow, {{"r", f32}}, detail::kTermOfRr, {{"r", s.r[f]}}, &why);
        made(s.rr[f].result);
        s.pq[f] = dev.createReduction(f32, kSolveWindow, {{"p", f32}, {"q", f32}}, detail::kTermOfPq,
                                      {{"p", s.p[f]}, {"q", s.q}}, &why);
        made(s.pq[f].result);
    }
    for (int f = 0; f < 2; ++f) {
        s.restarts[f] = group(s.restart, {{"b", s.b}, {"tally", s.tally[f]}},
                              {{"x", s.x[0]}, {"r", s.r[0]}, {"p", s.p[0]}, {"tally", s.tally[1 - f]}}, {});
        s.applies[f] = group(s.apply, {}, {{"q", s.q}}, {{"p", s.p[f]}});
        s.advances[f] = group(s.advance, {{"x", s.x[f]}, {"r", s.r[f]}, {"p", s.p[f]}, {"q", s.q}},
                              {{"x", s.x[1 - f]}, {"r", s.r[1 - f]}}, {{"rr", s.rr[f].result}, {"pq", s.pq[f].result}});
        s.directs[f] = group(s.direct, {{"r", s.r[1 - f]}, {"p", s.p[f]}}, {{"p", s.p[1 - f]}},
                             {{"next", s.rr[1 - f].result}, {"last", s.rr[f].result}});
    }
    return s;
}

// The start of a solve: x at zero in x[0], and for conjugate gradients r and
// p at b and the residual's dot product with itself. `done` is how many
// solves the stage has started before this one: it says where the tally is.
inline void recordRestart(glcb::CommandBuffer& cb, const SolveStage& s, uint64_t done) {
    cb.setComputePipeline(s.restart);
    cb.setBindGroup(s.restarts[done % 2]);
    cb.dispatch(s.n, 1);
    if (s.solver == Solver::Cg) cb.reduce(s.rr[0]);
}

// One part of an iteration of conjugate gradients in phase f: a kernel's
// dispatch, or a dot product's reduction.
inline void recordPart(glcb::CommandBuffer& cb, const SolveStage& s, Part part, int f) {
    switch (part) {
        case Part::Apply:
            cb.setComputePipeline(s.apply);
            cb.setBindGroup(s.applies[f]);
            cb.dispatch(s.n, 1, Side{s.side, {}});
            break;
        case Part::Pq: cb.reduce(s.pq[f]); break;
        case Part::Advance:
            cb.setComputePipeline(s.advance);
            cb.setBindGroup(s.advances[f]);
            cb.dispatch(s.n, 1);
            break;
        case Part::Rr: cb.reduce(s.rr[1 - f]); break;
        default:
            cb.setComputePipeline(s.direct);
            cb.setBindGroup(s.directs[f]);
            cb.dispatch(s.n, 1);
            break;
    }
}

// An even number of steps from where the arrays [0] are, which is where they
// end: Jacobi's as one repeat command, an iteration of conjugate gradients
// as its parts in turn, the one that is taken again that many times more.
inline void recordSteps(glcb::CommandBuffer& cb, const SolveStage& s, uint32_t steps, Again again = Again{}) {
    assert(steps % 2 == 0 && "an odd number of steps ends in the other arrays");
    if (s.solver == Solver::Relax) {
        cb.setComputePipeline(s.relax);
        cb.repeat(steps, {s.relaxes[0], s.relaxes[1]}, s.n, 1, Side{s.side, {}});
        return;
    }
    for (uint32_t k = 0; k < steps; ++k)
        for (const Part part : kParts)
            for (uint32_t take = 0; take <= (part == again.part ? again.extra : 0); ++take)
                recordPart(cb, s, part, int(k % 2));
}

// `solves` solves, each a restart and kSolveSteps steps, after the `done`
// solves the stage has run before.
inline void record(glcb::CommandBuffer& cb, const SolveStage& s, uint64_t done, uint32_t solves, Again again = Again{}) {
    for (uint32_t solve = 0; solve < solves; ++solve) {
        recordRestart(cb, s, done + solve);
        recordSteps(cb, s, kSolveSteps, again);
    }
}

// x, read back from where an even number of steps leaves it. The call comes
// back when the GPU has computed it. Leaves the framebuffer unbound.
inline std::vector<float> solution(const glcb::Device& dev, const SolveStage& s) {
    return all<float>(dev, s.x[0], s.n);
}

// The x a solve left on the device against the CPU's (solve.h's
// judgeSolve()): Jacobi to the bit, conjugate gradients within what a driver
// is allowed. `extraSteps` makes the CPU take that many more.
inline Drift judgeSolve(glcb::Device& dev, const SolveStage& s, uint32_t extraSteps) {
    const Drift drift = judgeSolve(s.solver, s.n, solution(dev, s), extraSteps, dev.caps().textureSize);
    dev.invalidate();  // the read bound things of its own
    return drift;
}

// Empty if `steps` steps are whole solves and the tally counts that many, all
// the solves the stage has run on its device; else what solve.h's
// mistallied() says. `extraSolves` makes the run expect that many more. The
// count of an element is the larger of the two arrays': the one the last
// restart wrote, whichever that was.
inline std::string mistallied(glcb::Device& dev, const SolveStage& s, uint64_t steps, uint64_t extraSolves) {
    std::vector<uint32_t> tally = all<uint32_t>(dev, s.tally[0], s.n);
    const std::vector<uint32_t> other = all<uint32_t>(dev, s.tally[1], s.n);
    for (size_t i = 0; i < tally.size(); ++i)
        if (other[i] > tally[i]) tally[i] = other[i];
    dev.invalidate();  // the reads bound things of their own
    return mistallied(tally, s.n, steps, extraSolves);
}

// Empty if the device has copied no gathered array over `steps` steps of the
// solves the stage has run on it; else what solve.h's miscopied() says.
inline std::string miscopied(const glcb::Device& dev, const SolveStage& s, uint64_t steps, uint64_t extraCopies) {
    return miscopied(s.solver, steps, dev.gatherCopies(), extraCopies);
}

// An iteration of conjugate gradients taken apart: each of its operations run
// once by the kernels of the solve, over n elements in no pattern, and held
// against the CPU's. Where a device's solve is not the CPU's to the bit
// (judgeSolve() says how far), this says which operation it rounds otherwise.
//
//   A p            exact on the CPU, so an element is the CPU's or it is not
//   p.q, r.r       the first stage of each reduction, which is where the
//                  products are: a sum of 64 an element, of rounded products
//                  or of fused ones
//   a / b          a kernel of its own, a division an element: the rounded
//                  quotient, or a times the rounded 1 / b
//   the updates    by `advance` and `direct` themselves, with an alpha and a
//                  beta that are a number over 1, a quotient any division
//                  gets right: the product rounded and then added, or fused
struct Probe {
    uint32_t n = 0;
    Choice apply;         // A p, which has one candidate: `neither` of its `count` are not the CPU's
    Choice pq, rr;        // the windows of the two dot products: rounded or fused
    Choice quotient;      // rounded or by the reciprocal
    Choice xUpdate, rUpdate, pUpdate;  // x + alpha p, r - alpha q, r + beta p: rounded or fused
    std::string why;      // why there is none, when ok() is false

    [[nodiscard]] bool ok() const { return why.empty(); }
};

inline Probe probe(glcb::Device& dev, uint32_t n) {
    using glcb::Bind;
    using glcb::kernel::Home;
    using glcb::kernel::Kernel;
    using glcb::kernel::Layout;
    using glcb::kernel::Program;
    const glcb::kernel::Type f32{glcb::kernel::Scalar::F32, 1};

    Probe found;
    found.n = n;
    const Side side{int32_t(sideOf(n)), {}};
    std::string why;
    const auto made = [&](uint32_t id) {
        if (id == 0 && found.why.empty()) found.why = "no probe: " + why;
        return id;
    };
    const auto pipeline = [&](const Kernel& kernel) {
        Layout textures;
        textures.in.assign(kernel.in.size(), Home::Texture);
        textures.out.assign(kernel.out.size(), Home::Texture);
        return made(dev.createComputePipeline(Program{{&kernel}}, textures, &why));
    };
    const auto array = [&](uint32_t count, const float* data) {
        return made(dev.createArray(f32, count, data, Home::Texture, &why));
    };

    // What the operations write. Arrays that cannot be made say so before
    // the numbers are worked out.
    const glcb::reduce::Windows over = glcb::reduce::windows(n, kSolveWindow, dev.caps().textureSize);
    const uint32_t windows = over.count;
    const glcb::ArrayId applied = array(n, nullptr), quotients = array(n, nullptr), xNext = array(n, nullptr),
                        rNext = array(n, nullptr), pNext = array(n, nullptr), pqSums = array(windows, nullptr),
                        rrSums = array(windows, nullptr);
    if (!found.ok()) return found;

    // Numbers in no pattern, each array from another stretch of the
    // right-hand side's; the divisors are between a half and one and a half.
    const auto numbers = [n](uint32_t stretch, float plus) {
        std::vector<float> v(n);
        for (uint32_t i = 0; i < n; ++i) v[i] = rightHandSide(stretch * n + i) + plus;
        return v;
    };
    const std::vector<float> x = numbers(1, 0.0f), r = numbers(2, 0.0f), p = numbers(3, 0.0f), q = numbers(4, 0.0f),
                             divisors = numbers(5, 1.0f);
    const float alpha = rightHandSide(6 * n) + 1.0f, beta = rightHandSide(6 * n + 1) + 1.0f, one = 1.0f;
    const glcb::ArrayId ax = array(n, x.data()), ar = array(n, r.data()), ap = array(n, p.data()),
                        aq = array(n, q.data()), ad = array(n, divisors.data()), aAlpha = array(1, &alpha),
                        aBeta = array(1, &beta), aOne = array(1, &one);

    Kernel divide;
    divide.name = "divide";
    divide.in = {{"a", f32}, {"b", f32}};
    divide.out = {{"q", f32}};
    divide.body = "s.q = s.a / s.b;";
    const glcb::ComputePipelineId pApply = pipeline(detail::applyKernel()), pAdvance = pipeline(detail::advanceKernel()),
                                  pDirect = pipeline(detail::directKernel()), pDivide = pipeline(divide);
    // The first stage of each reduction, as Device::createReduction makes it.
    const glcb::ComputePipelineId pPq = pipeline(
        glcb::reduce::stage("terms", f32, {{"p", f32}, {"q", f32}}, detail::kTermOfPq, kSolveWindow, over));
    const glcb::ComputePipelineId pRr =
        pipeline(glcb::reduce::stage("terms", f32, {{"r", f32}}, detail::kTermOfRr, kSolveWindow, over));
    if (!found.ok()) return found;
    const glcb::BindGroupId gPq =
        made(dev.createBindGroup(pPq, {}, {{"sum", pqSums}}, {{"p", ap}, {"q", aq}}, &why));
    const glcb::BindGroupId gRr = made(dev.createBindGroup(pRr, {}, {{"sum", rrSums}}, {{"r", ar}}, &why));
    const glcb::BindGroupId gApply = made(dev.createBindGroup(pApply, {}, {{"q", applied}}, {{"p", ap}}, &why));
    const glcb::BindGroupId gDivide =
        made(dev.createBindGroup(pDivide, {{"a", ax}, {"b", ad}}, {{"q", quotients}}, {}, &why));
    const glcb::BindGroupId gAdvance =
        made(dev.createBindGroup(pAdvance, {{"x", ax}, {"r", ar}, {"p", ap}, {"q", aq}}, {{"x", xNext}, {"r", rNext}},
                                 {{"rr", aAlpha}, {"pq", aOne}}, &why));
    const glcb::BindGroupId gDirect = made(dev.createBindGroup(pDirect, {{"r", ar}, {"p", ap}}, {{"p", pNext}},
                                                               {{"next", aBeta}, {"last", aOne}}, &why));
    if (!found.ok()) return found;

    glcb::PassDesc pass;
    pass.raster = false;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pApply);
    cb.setBindGroup(gApply);
    cb.dispatch(n, 1, side);
    cb.setComputePipeline(pPq);
    cb.setBindGroup(gPq);
    cb.dispatch(windows, 1);
    cb.setComputePipeline(pRr);
    cb.setBindGroup(gRr);
    cb.dispatch(windows, 1);
    cb.setComputePipeline(pDivide);
    cb.setBindGroup(gDivide);
    cb.dispatch(n, 1);
    cb.setComputePipeline(pAdvance);
    cb.setBindGroup(gAdvance);
    cb.dispatch(n, 1);
    cb.setComputePipeline(pDirect);
    cb.setBindGroup(gDirect);
    cb.dispatch(n, 1);
    dev.submit(pass, cb);

    // The CPU's candidates, an operation at a time.
    std::vector<float> first(n), second(n);
    const auto chosen = [&](glcb::ArrayId from) {
        const std::vector<float> got = all<float>(dev, from, n);
        return choose(got.data(), first.data(), second.data(), n);
    };
    for (uint32_t i = 0; i < n; ++i) {
        const detail::Neighbours around = detail::neighbours(p, uint32_t(side.side), i);
        first[i] = 4.0f * p[i] - around.l - around.r - around.d - around.u;
    }
    second = first;
    found.apply = chosen(applied);
    const auto windowsChosen = [&](glcb::ArrayId sums, const std::vector<float>& a, const std::vector<float>& b) {
        const auto summed = [&](bool fuse) {
            return glcb::reduce::staged<float>(over, n, kSolveWindow,
                                               [&](float sum, uint32_t i) { return detail::madd(a[i], b[i], sum, fuse); });
        };
        const std::vector<float> rounded = summed(false), fused = summed(true);
        const std::vector<float> got = all<float>(dev, sums, windows);
        return choose(got.data(), rounded.data(), fused.data(), windows);
    };
    found.pq = windowsChosen(pqSums, p, q);
    found.rr = windowsChosen(rrSums, r, r);
    for (uint32_t i = 0; i < n; ++i) {
        first[i] = x[i] / divisors[i];
        second[i] = quotientByReciprocal(x[i], divisors[i]);
    }
    found.quotient = chosen(quotients);
    const auto updated = [&](float scale, const std::vector<float>& v, const std::vector<float>& to, glcb::ArrayId from) {
        for (uint32_t i = 0; i < n; ++i) {
            first[i] = mulAdd(scale, v[i], to[i]);
            second[i] = std::fma(scale, v[i], to[i]);
        }
        return chosen(from);
    };
    found.xUpdate = updated(alpha, p, x, xNext);
    found.rUpdate = updated(-alpha, q, r, rNext);
    found.pUpdate = updated(beta, p, r, pNext);
    dev.invalidate();  // the reads bound things of their own
    return found;
}

// What a probe found, a line an operation.
inline std::string said(const Probe& found) {
    return "A p: " + std::to_string(found.apply.neither) + " of " + std::to_string(found.apply.count) +
           " elements are not the CPU's\n" + said("p.q by 64", found.pq, "rounded", "fused") + "\n" +
           said("r.r by 64", found.rr, "rounded", "fused") + "\n" +
           said("a / b", found.quotient, "rounded", "by the reciprocal") + "\n" +
           said("x + alpha p", found.xUpdate, "rounded", "fused") + "\n" +
           said("r - alpha q", found.rUpdate, "rounded", "fused") + "\n" +
           said("r + beta p", found.pUpdate, "rounded", "fused");
}

// Which rounding a device's solve took: one solve by conjugate gradients
// from zero, and how far it lands from the CPU's with each of solve.h's
// roundings. The probe says what one operation does; this says whether that
// accounts for the whole solve, which it does where a distance is 0.
struct Taken {
    uint32_t n = 0;
    std::vector<Distance> from;  // a distance a rounding, in ulps of the largest element
    std::string why;             // why there is none, when ok() is false

    [[nodiscard]] bool ok() const { return why.empty(); }
};

inline Taken taken(glcb::Device& dev, uint32_t n) {
    Taken found;
    found.n = n;
    const SolveStage stage = solveStage(dev, Solver::Cg, n);
    if (!stage.ok()) {
        found.why = "no solve: " + stage.why;
        return found;
    }
    glcb::PassDesc pass;
    pass.raster = false;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    record(cb, stage, 0, 1);
    dev.submit(pass, cb);
    found.from = ulpsFromEach(n, solution(dev, stage), kSolveSteps, dev.caps().textureSize);
    dev.invalidate();  // the read bound things of its own
    return found;
}

// What was found, a line a rounding; or why there is nothing.
inline std::string said(const Taken& found) {
    return found.ok() ? saidOfEach(found.n, kSolveSteps, found.from) : found.why;
}

}  // namespace bench
