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

#include "bench/solve.h"
#include "bench/stories.h"
#include "glcb/glcb.h"
#include "glcb/kernel.h"

#include <cassert>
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
    const glcb::kernel::Type f32{glcb::kernel::Scalar::F32, 1}, i32{glcb::kernel::Scalar::I32, 1},
        u32{glcb::kernel::Scalar::U32, 1};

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

    std::vector<float> rhs(n);
    for (uint32_t i = 0; i < n; ++i) rhs[i] = rightHandSide(i);
    s.b = array(rhs.data());
    for (glcb::ArrayId& id : s.x) id = array(nullptr);
    const std::vector<uint32_t> none(n, 0u);
    for (int f = 0; f < 2; ++f) s.tally[f] = made(dev.createArray(u32, n, none.data(), Home::Texture, &why));

    if (solver == Solver::Relax) {
        Kernel clear;  // x = 0, and one more solve
        clear.name = "clear";
        clear.in = {{"tally", u32}};
        clear.out = {{"x", f32}, {"tally", u32}};
        clear.body = "s.x = 0.0;\ns.tally = s.tally + 1u;";
        Kernel relax;
        relax.name = "relax";
        relax.in = {{"b", f32}};
        relax.gather = {{"x", f32}};
        relax.out = {{"x", f32}};
        relax.params = {{"side", i32}};
        relax.body = detail::neighboursOf("x") + "s.x = (s.b + l + r + d + u) * 0.25;";
        s.restart = pipeline(clear);
        s.relax = pipeline(relax);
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
    Kernel apply;  // q = A p
    apply.name = "apply";
    apply.gather = {{"p", f32}};
    apply.out = {{"q", f32}};
    apply.params = {{"side", i32}};
    apply.body = detail::neighboursOf("p") + "s.q = 4.0 * load_p(gid) - l - r - d - u;";
    Kernel advance;  // x += alpha p, r -= alpha q, with alpha = r.r / p.q
    advance.name = "advance";
    advance.in = {{"x", f32}, {"r", f32}, {"p", f32}, {"q", f32}};
    advance.gather = {{"rr", f32}, {"pq", f32}};
    advance.out = {{"x", f32}, {"r", f32}};
    advance.body = "float alpha = load_rr(0) / load_pq(0);\ns.x = s.x + alpha * s.p;\ns.r = s.r - alpha * s.q;";
    Kernel direct;  // p = r + beta p, with beta = the new r.r / the old
    direct.name = "direct";
    direct.in = {{"r", f32}, {"p", f32}};
    direct.gather = {{"next", f32}, {"last", f32}};
    direct.out = {{"p", f32}};
    direct.body = "float beta = load_next(0) / load_last(0);\ns.p = s.r + beta * s.p;";
    s.restart = pipeline(start);
    s.apply = pipeline(apply);
    s.advance = pipeline(advance);
    s.direct = pipeline(direct);
    for (int f = 0; f < 2; ++f) {
        s.r[f] = array(nullptr);
        s.p[f] = array(nullptr);
    }
    s.q = array(nullptr);
    for (int f = 0; f < 2 && s.ok(); ++f) {
        s.rr[f] = dev.createReduction(f32, kSolveWindow, {{"r", f32}}, "load_r(i) * load_r(i)", {{"r", s.r[f]}}, &why);
        made(s.rr[f].result);
        s.pq[f] = dev.createReduction(f32, kSolveWindow, {{"p", f32}, {"q", f32}}, "load_p(i) * load_q(i)",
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

// An even number of steps from where the arrays [0] are, which is where they
// end: Jacobi's as one repeat command, an iteration of conjugate gradients
// as its kernels and reductions in turn.
inline void recordSteps(glcb::CommandBuffer& cb, const SolveStage& s, uint32_t steps) {
    assert(steps % 2 == 0 && "an odd number of steps ends in the other arrays");
    const Side side{s.side, {}};
    if (s.solver == Solver::Relax) {
        cb.setComputePipeline(s.relax);
        cb.repeat(steps, {s.relaxes[0], s.relaxes[1]}, s.n, 1, side);
        return;
    }
    for (uint32_t k = 0; k < steps; ++k) {
        const int f = int(k % 2);
        cb.setComputePipeline(s.apply);
        cb.setBindGroup(s.applies[f]);
        cb.dispatch(s.n, 1, side);
        cb.reduce(s.pq[f]);
        cb.setComputePipeline(s.advance);
        cb.setBindGroup(s.advances[f]);
        cb.dispatch(s.n, 1);
        cb.reduce(s.rr[1 - f]);
        cb.setComputePipeline(s.direct);
        cb.setBindGroup(s.directs[f]);
        cb.dispatch(s.n, 1);
    }
}

// `solves` solves, each a restart and kSolveSteps steps, after the `done`
// solves the stage has run before.
inline void record(glcb::CommandBuffer& cb, const SolveStage& s, uint64_t done, uint32_t solves) {
    for (uint32_t solve = 0; solve < solves; ++solve) {
        recordRestart(cb, s, done + solve);
        recordSteps(cb, s, kSolveSteps);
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
    const Drift drift = judgeSolve(s.solver, s.n, solution(dev, s), extraSteps);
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

}  // namespace bench
