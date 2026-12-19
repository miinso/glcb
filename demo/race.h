// Demo: one Poisson problem solved twice at once, by Jacobi steps and by
// conjugate gradient iterations, with the kernels of the benchmark's solve
// stories (bench/solvers.h). Shows:
//   - a stencil as a gather of four neighbours, and hundreds of Jacobi steps
//     a frame as one repeated dispatch between two arrays;
//   - an iteration of conjugate gradients that never leaves the device: its
//     dot products are reduced there, and alpha and beta are gathered by the
//     next kernel from where the reductions end;
//   - a kernel and a reduction of the demo's own on the same arrays: the
//     residual b - A x of both, summed to one element each, the only two
//     numbers a frame reads back;
//   - a draw that samples the arrays' textures where the solvers left them.
//
// The problem is the benchmark's (4 on the diagonal, -1 for each neighbour,
// zero beyond the edge of a square grid); the right-hand side is a few
// charges (race_problem.h), so that x is a picture: the potential around them.
//
// The device keeps what a race made on it (arrays, pipelines, bind groups)
// until the device itself goes: a page makes one race and restarts it.
#pragma once

#include "bench/solve.h"
#include "bench/solvers.h"
#include "bench/stories.h"
#include "demo/race_problem.h"
#include "glcb/glcb.h"
#include "glcb/kernel.h"
#include "glcb/program_desc.h"

#include <GLES3/gl3.h>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace race {

// What the picture's draw reads from the uniform block View.
struct View {
    int32_t grid[4];  // x: the side of the grid, y: texels in a row of an array's texture
    float look[4];    // x, y: the canvas in pixels, z: the |x| drawn brightest
};

constexpr const char* kDrawVertex = R"(#version 300 es
void main() {
  // One triangle over the canvas, from the vertex's number alone.
  gl_Position = vec4(float(gl_VertexID & 1) * 4.0 - 1.0, float(gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
)";
constexpr const char* kDrawFragment = R"(#version 300 es
precision highp float;
precision highp int;  // an element's number does not fit the 16 bits a mediump int may have
precision highp sampler2D;
uniform sampler2D u_jacobi;
uniform sampler2D u_cg;
layout(std140) uniform View {
  ivec4 grid;
  vec4 look;
};
out vec4 o_color;
void main() {
  // Two squares, each in the middle of its half of the canvas.
  float halfWidth = look.x * 0.5;
  bool right = gl_FragCoord.x >= halfWidth;
  float size = min(halfWidth, look.y) * 0.92;
  vec2 origin = vec2((right ? halfWidth : 0.0) + (halfWidth - size) * 0.5, (look.y - size) * 0.5);
  vec2 uv = (gl_FragCoord.xy - origin) / size;
  o_color = vec4(0.012, 0.012, 0.03, 1.0);
  if (uv.x < 0.0 || uv.y < 0.0 || uv.x >= 1.0 || uv.y >= 1.0) return;
  ivec2 cell = ivec2(uv * float(grid.x));
  int i = cell.y * grid.x + cell.x;
  ivec2 at = ivec2(i % grid.y, i / grid.y);
  float v = (right ? texelFetch(u_cg, at, 0).r : texelFetch(u_jacobi, at, 0).r) / look.z;
  // Warm above zero and cold below, with a line at every tenth.
  float strength = pow(min(abs(v), 1.0), 0.55);
  vec3 tone = v > 0.0 ? vec3(1.0, 0.50, 0.16) : vec3(0.18, 0.50, 1.0);
  float line = smoothstep(0.0, 0.12, abs(fract(v * 10.0 + 0.5) - 0.5));
  o_color = vec4(tone * strength * (0.62 + 0.38 * line) + vec3(0.012, 0.012, 0.03), 1.0);
}
)";

class Race {
public:
    // Refused, with the reason in why(), where the grid has more cells than
    // 32 bits count or a texture of the device holds, holds no charge, or the
    // driver refuses one of the race's shaders.
    Race(glcb::Device& dev, uint32_t side) : dev_(dev), side_(side), n_(uint32_t(uint64_t(side) * side)) {
        using glcb::Bind;
        using glcb::kernel::Home;
        using glcb::kernel::Kernel;
        using glcb::kernel::Layout;
        using glcb::kernel::Program;
        const glcb::kernel::Type f32{glcb::kernel::Scalar::F32, 1}, i32{glcb::kernel::Scalar::I32, 1};
        const auto pipeline = [&](const Kernel& kernel) {
            Layout textures;
            textures.in.assign(kernel.in.size(), Home::Texture);
            textures.out.assign(kernel.out.size(), Home::Texture);
            return dev.createComputePipeline(Program{{&kernel}}, textures, &why_);
        };
        const auto array = [&](const float* data) { return dev.createArray(f32, n_, data, Home::Texture, &why_); };

        if (uint64_t(side) * side > std::numeric_limits<uint32_t>::max()) {
            why_ = "a grid of " + std::to_string(side) + " by " + std::to_string(side) + " has more cells than 32 bits count";
            return;
        }
        // An array that cannot be made says so before a right-hand side of that size is laid out.
        q_ = array(nullptr);
        for (int f = 0; f < 2; ++f) {
            jacobi_[f] = array(nullptr);
            x_[f] = array(nullptr);
            r_[f] = array(nullptr);
            p_[f] = array(nullptr);
            left_[f] = array(nullptr);
        }
        if (!q_) return;
        if (!left_[1]) return;  // LCOV_EXCL_BR_LINE: of the size of q, which was made
        const std::vector<float> rhs = charges(side);
        normOfB_ = normOf(rhs);
        if (normOfB_ == 0.0) {
            why_ = "a grid of " + std::to_string(side) + " by " + std::to_string(side) + " is too coarse to hold the charges";
            return;
        }
        b_ = array(rhs.data());
        if (!b_) return;  // LCOV_EXCL_BR_LINE: of the size of q, which was made

        // The benchmark's kernels, and three of the demo's own: the two
        // starts and the residual.
        Kernel clear;
        clear.name = "clear";
        clear.out = {{"x", f32}};
        clear.body = "s.x = 0.0;";
        Kernel start;  // from x = 0 the residual and the first direction are b
        start.name = "start";
        start.in = {{"b", f32}};
        start.out = {{"x", f32}, {"r", f32}, {"p", f32}};
        start.body = "s.x = 0.0;\ns.r = s.b;\ns.p = s.b;";
        Kernel residual;  // b - A x
        residual.name = "residual";
        residual.in = {{"b", f32}};
        residual.gather = {{"x", f32}};
        residual.out = {{"left", f32}};
        residual.params = {{"side", i32}};
        residual.body = bench::detail::neighboursOf("x") + "s.left = s.b - (4.0 * load_x(gid) - l - r - d - u);";
        clear_ = pipeline(clear);
        start_ = pipeline(start);
        residual_ = pipeline(residual);
        relax_ = pipeline(bench::detail::relaxKernel());
        apply_ = pipeline(bench::detail::applyKernel());
        advance_ = pipeline(bench::detail::advanceKernel());
        direct_ = pipeline(bench::detail::directKernel());
        // Past here a handle is null where the driver refused a shader.
        if (!clear_ || !start_ || !residual_ || !relax_ || !apply_ || !advance_ || !direct_) return;

        for (int f = 0; f < 2; ++f) {
            rr_[f] = dev.createReduction(f32, bench::kSolveWindow, {{"r", f32}}, bench::detail::kTermOfRr,
                                         {{"r", r_[f]}}, &why_);
            pq_[f] = dev.createReduction(f32, bench::kSolveWindow, {{"p", f32}, {"q", f32}}, bench::detail::kTermOfPq,
                                         {{"p", p_[f]}, {"q", q_}}, &why_);
            // |b - A x|^2: of Jacobi's x in [0], of the conjugate gradients' in [1].
            leftOver_[f] = dev.createReduction(f32, bench::kSolveWindow, {{"left", f32}}, "load_left(i) * load_left(i)",
                                               {{"left", left_[f]}}, &why_);
            if (!rr_[f].result || !pq_[f].result || !leftOver_[f].result) return;
        }
        clears_ = dev.createBindGroup(clear_, {}, {{"x", jacobi_[0]}}, {}, &why_);
        starts_ = dev.createBindGroup(start_, {{"b", b_}}, {{"x", x_[0]}, {"r", r_[0]}, {"p", p_[0]}}, {}, &why_);
        residuals_[0] = dev.createBindGroup(residual_, {{"b", b_}}, {{"left", left_[0]}}, {{"x", jacobi_[0]}}, &why_);
        residuals_[1] = dev.createBindGroup(residual_, {{"b", b_}}, {{"left", left_[1]}}, {{"x", x_[0]}}, &why_);
        if (!clears_ || !starts_ || !residuals_[0] || !residuals_[1]) return;  // LCOV_EXCL_BR_LINE: arrays that were made, by the kernels' names; a framebuffer the sums' did not refuse
        for (int f = 0; f < 2; ++f) {
            relaxes_[f] = dev.createBindGroup(relax_, {{"b", b_}}, {{"x", jacobi_[1 - f]}}, {{"x", jacobi_[f]}}, &why_);
            applies_[f] = dev.createBindGroup(apply_, {}, {{"q", q_}}, {{"p", p_[f]}}, &why_);
            advances_[f] = dev.createBindGroup(advance_, {{"x", x_[f]}, {"r", r_[f]}, {"p", p_[f]}, {"q", q_}},
                                               {{"x", x_[1 - f]}, {"r", r_[1 - f]}},
                                               {{"rr", rr_[f].result}, {"pq", pq_[f].result}}, &why_);
            directs_[f] = dev.createBindGroup(direct_, {{"r", r_[1 - f]}, {"p", p_[f]}}, {{"p", p_[1 - f]}},
                                              {{"next", rr_[1 - f].result}, {"last", rr_[f].result}}, &why_);
            if (!relaxes_[f] || !applies_[f] || !advances_[f] || !directs_[f]) return;  // LCOV_EXCL_BR_LINE: as above
        }

        glcb::ProgramDesc desc;
        desc.vertex = kDrawVertex;
        desc.fragment = kDrawFragment;
        desc.blocks = {{"View", 0}};
        desc.samplers = {{"u_jacobi", 0}, {"u_cg", 1}};
        glcb::Pipeline picture;
        picture.program = dev.program(desc, &why_);
        if (!picture.program) return;
        picture.topology = GL_TRIANGLES;
        picture.depthTest = picture.depthWrite = false;
        picture_ = dev.createPipeline(picture);
        glGenVertexArrays(1, &noAttributes_);
        ok_ = true;
    }
    Race(const Race&) = delete;
    Race& operator=(const Race&) = delete;
    Race(Race&&) = delete;
    Race& operator=(Race&&) = delete;
    // The device may still hold the vertex array as bound, and the driver
    // hands its name to the next one made.
    ~Race() {
        glDeleteVertexArrays(1, &noAttributes_);
        dev_.invalidate();
    }

    [[nodiscard]] bool ok() const { return ok_; }
    [[nodiscard]] const std::string& why() const { return why_; }
    [[nodiscard]] uint32_t side() const { return side_; }
    [[nodiscard]] uint64_t jacobiSteps() const { return jacobiSteps_; }
    [[nodiscard]] uint64_t cgIterations() const { return cgIterations_; }

    // Both from x = 0 again.
    void recordRestart(glcb::CommandBuffer& cb) {
        cb.setComputePipeline(clear_);
        cb.setBindGroup(clears_);
        cb.dispatch(n_, 1);
        cb.setComputePipeline(start_);
        cb.setBindGroup(starts_);
        cb.dispatch(n_, 1);
        cb.reduce(rr_[0]);
        jacobiSteps_ = cgIterations_ = 0;
    }

    // An even number of Jacobi steps, as one repeated dispatch: x goes from
    // one array to the other and back, and ends where it started.
    void recordJacobi(glcb::CommandBuffer& cb, uint32_t steps) {
        assert(steps % 2 == 0 && "Jacobi takes an even number of steps");
        const bench::Side side{int32_t(side_), {}};
        cb.setComputePipeline(relax_);
        cb.repeat(steps, {relaxes_[0], relaxes_[1]}, n_, 1, side);
        jacobiSteps_ += steps;
    }

    // An even number of conjugate gradient iterations, for the same reason.
    void recordCg(glcb::CommandBuffer& cb, uint32_t iterations) {
        assert(iterations % 2 == 0 && "conjugate gradients take an even number of iterations");
        const bench::Side side{int32_t(side_), {}};
        for (uint32_t k = 0; k < iterations; ++k) {
            const int f = int(k % 2);
            cb.setComputePipeline(apply_);
            cb.setBindGroup(applies_[f]);
            cb.dispatch(n_, 1, side);
            cb.reduce(pq_[f]);
            cb.setComputePipeline(advance_);
            cb.setBindGroup(advances_[f]);
            cb.dispatch(n_, 1);
            cb.reduce(rr_[1 - f]);
            cb.setComputePipeline(direct_);
            cb.setBindGroup(directs_[f]);
            cb.dispatch(n_, 1);
        }
        cgIterations_ += iterations;
    }

    // b - A x of both, each summed to one element.
    void recordResiduals(glcb::CommandBuffer& cb) {
        const bench::Side side{int32_t(side_), {}};
        for (int which = 0; which < 2; ++which) {
            cb.setComputePipeline(residual_);  // a reduction leaves its own pipeline set
            cb.setBindGroup(residuals_[which]);
            cb.dispatch(n_, 1, side);
            cb.reduce(leftOver_[which]);
        }
    }

    // |b - A x| / |b| as the last recordResiduals() left it: of Jacobi (0) or
    // of conjugate gradients (1). Waits for the GPU, and leaves the
    // framebuffer unbound: dev.invalidate() before the next submit.
    [[nodiscard]] double residual(int which) const {
        return std::sqrt(double(bench::first<float>(dev_, leftOver_[which].result, 1))) / normOfB_;
    }

    // x as the steps recorded so far leave it, of Jacobi (0) or of conjugate
    // gradients (1), and b - A x as the last recordResiduals() left it. Both
    // wait for the GPU and leave the framebuffer unbound, as residual() does.
    [[nodiscard]] std::vector<float> x(int which) const {
        return bench::all<float>(dev_, which == 0 ? jacobi_[0] : x_[0], n_);
    }
    [[nodiscard]] std::vector<float> leftOver(int which) const { return bench::all<float>(dev_, left_[which], n_); }

    // Jacobi's x on the left, the conjugate gradients' on the right.
    void recordDraw(glcb::CommandBuffer& cb, int width, int height, float brightest) {
        View view{};
        view.grid[0] = int32_t(side_);
        view.grid[1] = int32_t(glcb::kernel::fold(n_, dev_.caps().textureSize).width);
        view.look[0] = float(width);
        view.look[1] = float(height);
        view.look[2] = brightest;
        cb.setPipeline(picture_);
        cb.setVertexArray(noAttributes_);
        cb.setUniforms(0, view);
        cb.setTexture(0, GL_TEXTURE_2D, dev_.texture(jacobi_[0]));
        cb.setTexture(1, GL_TEXTURE_2D, dev_.texture(x_[0]));
        cb.draw(3);
    }

private:
    glcb::Device& dev_;
    uint32_t side_, n_;
    std::string why_;
    bool ok_ = false;
    double normOfB_ = 1.0;
    uint64_t jacobiSteps_ = 0, cgIterations_ = 0;
    glcb::ArrayId b_ = 0, q_ = 0, jacobi_[2] = {}, x_[2] = {}, r_[2] = {}, p_[2] = {}, left_[2] = {};
    glcb::ComputePipelineId clear_ = 0, start_ = 0, residual_ = 0, relax_ = 0, apply_ = 0, advance_ = 0, direct_ = 0;
    glcb::BindGroupId clears_ = 0, starts_ = 0, residuals_[2] = {}, relaxes_[2] = {}, applies_[2] = {}, advances_[2] = {},
                      directs_[2] = {};
    glcb::Reduction rr_[2], pq_[2], leftOver_[2];
    glcb::PipelineId picture_ = 0;
    GLuint noAttributes_ = 0;
};

}  // namespace race
