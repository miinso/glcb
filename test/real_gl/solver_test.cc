// Feature: iterative solvers recorded as commands, on a real GLES 3.0 driver
// with WebGL2's rules on. A Poisson problem on a square grid (4 on the
// diagonal, -1 for each neighbour, zero beyond the edge) is taken through
// Jacobi steps and through conjugate gradient iterations whose vectors and
// scalars all stay on the device: the dot products are reductions, and their
// one-element results are gathered by the kernels that need them.
#include "glcb/angle.h"
#include "glcb/glcb.h"
#include "glcb/kernel.h"
#include "glcb/reduce.h"
#include "test/real_gl/headless.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using glcb::kernel::Home;
using glcb::kernel::Kernel;
using glcb::kernel::Layout;
using glcb::kernel::Program;
using glcb::kernel::Scalar;
using glcb::kernel::Type;

const Type f32{Scalar::F32, 1}, i32{Scalar::I32, 1};
constexpr uint32_t kWindow = 64;

// The side of the grid, as the kernels that look at neighbours take it.
struct Side {
    int32_t side, pad[3];
};

// A right-hand side in no pattern, in [-0.5, 0.5).
std::vector<float> rightHandSide(uint32_t n, uint32_t seed) {
    std::vector<float> b(n);
    uint32_t s = seed;
    for (uint32_t i = 0; i < n; ++i) {
        s ^= s << 13, s ^= s >> 17, s ^= s << 5;
        b[i] = float(s >> 8) / 16777216.0f - 0.5f;
    }
    return b;
}

// A product rounded to a float before anything is added to it, as a shader
// that does not fuse the two computes it.
float times(float x, float y) {
    const volatile float product = x * y;
    return float(product);
}

// The grid's neighbours of element i of v, left, right, below and above, zero beyond the edge.
struct Neighbours {
    float l, r, d, u;
};
template <class V>
Neighbours neighbours(const V& v, uint32_t side, uint32_t i) {
    const uint32_t col = i % side, row = i / side;
    return {col > 0 ? float(v[i - 1]) : 0.0f, col < side - 1 ? float(v[i + 1]) : 0.0f, row > 0 ? float(v[i - side]) : 0.0f,
            row < side - 1 ? float(v[i + side]) : 0.0f};
}

// What the kernels below compute, on the CPU, in the kernels' order.
std::vector<float> applied(const std::vector<float>& p, uint32_t side) {
    std::vector<float> q(p.size());
    for (uint32_t i = 0; i < p.size(); ++i) {
        const Neighbours n = neighbours(p, side, i);
        q[i] = 4.0f * p[i] - n.l - n.r - n.d - n.u;
    }
    return q;
}
float dot(const std::vector<float>& a, const std::vector<float>& b) {
    return glcb::reduce::folded<float>(uint32_t(a.size()), kWindow, [&](uint32_t i) { return times(a[i], b[i]); });
}
std::vector<float> jacobi(const std::vector<float>& b, uint32_t side, uint32_t steps) {
    std::vector<float> x(b.size(), 0.0f), next(b.size());
    for (uint32_t s = 0; s < steps; ++s) {
        for (uint32_t i = 0; i < x.size(); ++i) {
            const Neighbours n = neighbours(x, side, i);
            next[i] = (b[i] + n.l + n.r + n.d + n.u) * 0.25f;
        }
        x.swap(next);
    }
    return x;
}
struct Solved {
    std::vector<float> x;
    float rr = 0;  // the residual's dot product with itself
};
Solved conjugateGradients(const std::vector<float>& b, uint32_t side, uint32_t iterations) {
    Solved s;
    s.x.assign(b.size(), 0.0f);
    std::vector<float> r = b, p = b;
    s.rr = dot(r, r);
    for (uint32_t k = 0; k < iterations; ++k) {
        const std::vector<float> q = applied(p, side);
        const float alpha = s.rr / dot(p, q);
        for (uint32_t i = 0; i < b.size(); ++i) {
            s.x[i] = s.x[i] + times(alpha, p[i]);
            r[i] = r[i] - times(alpha, q[i]);
        }
        const float next = dot(r, r);
        const float beta = next / s.rr;
        for (uint32_t i = 0; i < b.size(); ++i) p[i] = r[i] + times(beta, p[i]);
        s.rr = next;
    }
    return s;
}

// The largest magnitude among `values`: infinite if one of them is not a
// number, which no comparison would notice.
double largest(const std::vector<double>& values) {
    double worst = 0;
    for (const double v : values) {
        if (!std::isfinite(v)) return std::numeric_limits<double>::infinity();
        worst = std::max(worst, std::fabs(v));
    }
    return worst;
}
double largest(const std::vector<float>& values) { return largest(std::vector<double>(values.begin(), values.end())); }
// The largest |b - A x| over the grid, in doubles.
double residual(const std::vector<float>& x, const std::vector<float>& b, uint32_t side) {
    std::vector<double> left(x.size());
    for (uint32_t i = 0; i < x.size(); ++i) {
        const Neighbours n = neighbours(x, side, i);
        left[i] = double(b[i]) - (4.0 * double(x[i]) - double(n.l) - double(n.r) - double(n.d) - double(n.u));
    }
    return largest(left);
}

// The elements of an array of floats that lives in a texture.
std::vector<float> read(const glcb::Device& dev, glcb::ArrayId array, uint32_t count) {
    const glcb::kernel::Fold fold = glcb::kernel::fold(count, dev.caps().textureSize);
    std::vector<float> texels(size_t(fold.width) * fold.rows * 4), out(count);
    GLuint f = 0;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dev.texture(array), 0);
    glReadPixels(0, 0, GLsizei(fold.width), GLsizei(fold.rows), GL_RGBA, GL_FLOAT, texels.data());
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &f);
    for (uint32_t i = 0; i < count; ++i) out[i] = texels[size_t(i) * 4];
    return out;
}

// The GLSL both kernels that look at neighbours start with: the element's
// four neighbours in `from`, zero beyond the edge of the grid.
std::string neighboursOf(const std::string& from) {
    return "int col = gid % P.side, row = gid / P.side;\n"
           "float l = col > 0 ? load_" + from + "(gid - 1) : 0.0;\n"
           "float r = col < P.side - 1 ? load_" + from + "(gid + 1) : 0.0;\n"
           "float d = row > 0 ? load_" + from + "(gid - P.side) : 0.0;\n"
           "float u = row < P.side - 1 ? load_" + from + "(gid + P.side) : 0.0;\n";
}

// Jacobi on the device: x ping-pongs between two arrays, a step a draw.
struct Jacobi {
    Jacobi(glcb::Device& dev, const std::vector<float>& b, uint32_t gridSide)
        : n(uint32_t(b.size())), side(int32_t(gridSide)) {
        Kernel k;
        k.name = "relax";
        k.in = {{"b", f32}};
        k.gather = {{"x", f32}};
        k.out = {{"x", f32}};
        k.params = {{"side", i32}};
        k.body = neighboursOf("x") + "s.x = (s.b + l + r + d + u) * 0.25;";
        Layout layout;
        layout.in = layout.out = {Home::Texture};
        pipeline = dev.createComputePipeline(Program{{&k}}, layout, &why);
        const std::vector<float> zeros(n, 0.0f);
        const glcb::ArrayId rhs = dev.createArray(f32, n, b.data(), Home::Texture, &why);
        for (glcb::ArrayId& id : x) id = dev.createArray(f32, n, zeros.data(), Home::Texture, &why);
        there = dev.createBindGroup(pipeline, {{"b", rhs}}, {{"x", x[1]}}, {{"x", x[0]}}, &why);
        back = dev.createBindGroup(pipeline, {{"b", rhs}}, {{"x", x[0]}}, {{"x", x[1]}}, &why);
    }
    bool ok() const { return there && back; }
    // An even number of steps, as one command: x is in x[0] again afterwards.
    void record(glcb::CommandBuffer& cb, uint32_t steps) const {
        cb.setComputePipeline(pipeline);
        cb.repeat(steps, {there, back}, n, 1, Side{side, {}});
    }

    uint32_t n;
    int32_t side;
    std::string why;
    glcb::ComputePipelineId pipeline = 0;
    glcb::ArrayId x[2] = {};
    glcb::BindGroupId there = 0, back = 0;
};

// Conjugate gradients on the device. x, r and p each ping-pong between two
// arrays, so an iteration comes in two phases that differ only in what is
// bound: phase f reads x[f], r[f] and p[f] and writes the others. The dot
// product of the residual with itself is a reduction per residual array: the
// one over r[f] is the old one of phase f and the new one of the other phase.
struct ConjugateGradients {
    ConjugateGradients(glcb::Device& dev, const std::vector<float>& b, uint32_t gridSide)
        : n(uint32_t(b.size())), side(int32_t(gridSide)) {
        Kernel apply;  // q = A p
        apply.name = "apply";
        apply.gather = {{"p", f32}};
        apply.out = {{"q", f32}};
        apply.params = {{"side", i32}};
        apply.body = neighboursOf("p") + "s.q = 4.0 * load_p(gid) - l - r - d - u;";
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
        Layout textures;
        textures.out = {Home::Texture};
        pApply = dev.createComputePipeline(Program{{&apply}}, textures, &why);
        textures.in = {Home::Texture, Home::Texture, Home::Texture, Home::Texture};
        textures.out = {Home::Texture, Home::Texture};
        pAdvance = dev.createComputePipeline(Program{{&advance}}, textures, &why);
        textures.in = {Home::Texture, Home::Texture};
        textures.out = {Home::Texture};
        pDirect = dev.createComputePipeline(Program{{&direct}}, textures, &why);

        // x starts at zero, so the residual and the first direction are b.
        const std::vector<float> zeros(n, 0.0f);
        for (int f = 0; f < 2; ++f) {
            x[f] = dev.createArray(f32, n, zeros.data(), Home::Texture, &why);
            r[f] = dev.createArray(f32, n, f == 0 ? b.data() : zeros.data(), Home::Texture, &why);
            p[f] = dev.createArray(f32, n, f == 0 ? b.data() : zeros.data(), Home::Texture, &why);
        }
        const glcb::ArrayId q = dev.createArray(f32, n, zeros.data(), Home::Texture, &why);
        for (int f = 0; f < 2; ++f) {
            rr[f] = dev.createReduction(f32, kWindow, {{"r", f32}}, "load_r(i) * load_r(i)", {{"r", r[f]}}, &why);
            pq[f] = dev.createReduction(f32, kWindow, {{"p", f32}, {"q", f32}}, "load_p(i) * load_q(i)",
                                        {{"p", p[f]}, {"q", q}}, &why);
        }
        for (int f = 0; f < 2 && rr[0].result && rr[1].result && pq[0].result && pq[1].result; ++f) {
            applies[f] = dev.createBindGroup(pApply, {}, {{"q", q}}, {{"p", p[f]}}, &why);
            advances[f] = dev.createBindGroup(pAdvance, {{"x", x[f]}, {"r", r[f]}, {"p", p[f]}, {"q", q}},
                                              {{"x", x[1 - f]}, {"r", r[1 - f]}},
                                              {{"rr", rr[f].result}, {"pq", pq[f].result}}, &why);
            directs[f] = dev.createBindGroup(pDirect, {{"r", r[1 - f]}, {"p", p[f]}}, {{"p", p[1 - f]}},
                                             {{"next", rr[1 - f].result}, {"last", rr[f].result}}, &why);
        }
    }
    bool ok() const { return applies[0] && applies[1] && advances[0] && advances[1] && directs[0] && directs[1]; }
    // An even number of iterations from the start: the solution is in x[0]
    // again afterwards, and rr[0] holds the residual's dot product with itself.
    void record(glcb::CommandBuffer& cb, uint32_t iterations) const {
        cb.reduce(rr[0]);
        for (uint32_t k = 0; k < iterations; ++k) {
            const int f = int(k % 2);
            cb.setComputePipeline(pApply);
            cb.setBindGroup(applies[f]);
            cb.dispatch(n, 1, Side{side, {}});
            cb.reduce(pq[f]);
            cb.setComputePipeline(pAdvance);
            cb.setBindGroup(advances[f]);
            cb.dispatch(n, 1);
            cb.reduce(rr[1 - f]);
            cb.setComputePipeline(pDirect);
            cb.setBindGroup(directs[f]);
            cb.dispatch(n, 1);
        }
    }

    uint32_t n;
    int32_t side;
    std::string why;
    glcb::ComputePipelineId pApply = 0, pAdvance = 0, pDirect = 0;
    glcb::ArrayId x[2] = {}, r[2] = {}, p[2] = {};
    glcb::Reduction rr[2], pq[2];
    glcb::BindGroupId applies[2] = {}, advances[2] = {}, directs[2] = {};
};

class SolverTest : public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_TRUE(context_.ok()) << context_.error();
        ASSERT_TRUE(dev_.profile().floatTargets);
    }
    template <class Solver>
    void run(const Solver& solver, uint32_t steps) {
        glcb::PassDesc pass;
        pass.raster = false;
        glcb::CommandBuffer cb(dev_.caps().uboAlign);
        solver.record(cb, steps);
        dev_.submit(pass, cb);
    }
    realgl::Headless context_{/*webglCompatible=*/true, 64, 64};
    glcb::Device dev_{glcb::angle::api([](const char* name) { return eglGetProcAddress(name); })};
};

// Scenario: steps of Jacobi on the device are the CPU's, to the bit
//   Given a Poisson problem on a grid of 128 by 128, its right-hand side in no pattern, and x at zero
//   When 20 steps are submitted as one repeated dispatch between two arrays
//   Then every element of x has the bits of the same 20 steps on the CPU
//   And no gathered array was copied, and the driver raised no error
TEST_F(SolverTest, StepsOfJacobiAreTheCpusToTheBit) {
    // Given
    const uint32_t side = 128, steps = 20;
    const std::vector<float> b = rightHandSide(side * side, 2463534242u);
    const Jacobi solver(dev_, b, side);
    ASSERT_TRUE(solver.ok()) << solver.why;
    // When
    run(solver, steps);
    const std::vector<float> got = read(dev_, solver.x[0], side * side);
    // Then
    const std::vector<float> want = jacobi(b, side, steps);
    size_t wrong = 0;
    for (size_t i = 0; i < want.size(); ++i) wrong += std::memcmp(&got[i], &want[i], sizeof(float)) != 0;
    EXPECT_EQ(wrong, 0u) << "of " << want.size() << " elements";
    EXPECT_GT(largest(want), 0.1);
    EXPECT_EQ(dev_.gatherCopies(), 0u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: iterations of conjugate gradients on the device follow the CPU's
//   Given the same problem on a grid of 128 by 128
//   When 10 iterations are submitted in one pass, their dot products reduced on the device
//     and their scalars gathered from the one element each reduction ends in
//   Then every element of x has the bits of the CPU's x after 10 iterations of the same arithmetic,
//     in which a product is rounded to a float before it is added, as this tier's driver does
//   And so has the residual's dot product with itself, which has fallen below a tenth of what it started at
//   And nothing was copied between a buffer and a texture on the way, and the driver raised no error
TEST_F(SolverTest, IterationsOfConjugateGradientsFollowTheCpus) {
    // Given
    const uint32_t side = 128, iterations = 10;
    const std::vector<float> b = rightHandSide(side * side, 2463534242u);
    const ConjugateGradients solver(dev_, b, side);
    ASSERT_TRUE(solver.ok()) << solver.why;
    // When
    run(solver, iterations);
    const std::vector<float> got = read(dev_, solver.x[0], side * side);
    const float rr = read(dev_, solver.rr[0].result, 1)[0];
    // Then
    const Solved want = conjugateGradients(b, side, iterations);
    size_t wrong = 0;
    for (size_t i = 0; i < got.size(); ++i) wrong += std::memcmp(&got[i], &want.x[i], sizeof(float)) != 0;
    EXPECT_EQ(wrong, 0u) << "of " << got.size() << " elements";
    EXPECT_GT(largest(want.x), 1.0);
    EXPECT_EQ(std::memcmp(&rr, &want.rr, sizeof rr), 0) << rr << " on the device, " << want.rr << " on the CPU";
    EXPECT_LT(double(rr), 0.1 * double(dot(b, b)));
    EXPECT_EQ(dev_.gatherCopies(), 0u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: conjugate gradients on the device solve the system
//   Given a Poisson problem on a grid of 16 by 16, its right-hand side in no pattern
//   When 40 iterations are submitted in one pass
//   Then what is left of b - A x, worked out in doubles on the CPU from the x read back,
//     is nowhere more than a ten-thousandth of the largest element of b
//   And 40 steps of Jacobi from the same start leave a hundred times as much, though less than b itself
TEST_F(SolverTest, ConjugateGradientsOnTheDeviceSolveTheSystem) {
    // Given
    const uint32_t side = 16, iterations = 40;
    const std::vector<float> b = rightHandSide(side * side, 88172645u);
    const ConjugateGradients solver(dev_, b, side);
    const Jacobi slower(dev_, b, side);
    ASSERT_TRUE(solver.ok()) << solver.why;
    ASSERT_TRUE(slower.ok()) << slower.why;
    // When
    run(solver, iterations);
    run(slower, iterations);
    const std::vector<float> x = read(dev_, solver.x[0], side * side);
    const std::vector<float> relaxed = read(dev_, slower.x[0], side * side);
    // Then
    EXPECT_LE(residual(x, b, side), 1e-4 * largest(b));
    EXPECT_GE(residual(relaxed, b, side), 100 * residual(x, b, side));
    EXPECT_LT(residual(relaxed, b, side), largest(b));
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

}  // namespace
