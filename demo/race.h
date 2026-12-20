// Demo: one Poisson problem solved three times at once, by Jacobi steps and
// by conjugate gradient iterations without a preconditioner and with
// Jacobi's. Shows:
//   - a stencil as a gather of four neighbours, each through the face
//     between, and hundreds of Jacobi steps a frame as one repeated dispatch
//     between two arrays;
//   - an iteration of conjugate gradients that never leaves the device: its
//     dot products are reduced there, and alpha and beta are gathered by the
//     next kernel from where the reductions end. Jacobi's preconditioner
//     costs it no draw: z = r / the diagonal is worked out where r.z and the
//     next direction need it;
//   - the residual b - A x of each, summed to one element each, the only
//     numbers a frame reads back;
//   - a draw that samples the arrays' textures where the solvers left them,
//     the three side by side.
//
// A is the medium's (race_problem.h): in vacuum the benchmark's, 4 on the
// diagonal and -1 for each neighbour, zero beyond the edge of a square grid;
// across a slab of water, larger where the water is. The update of x and r,
// and the next direction without a preconditioner, are the benchmark's
// kernels (bench/solvers.h); the step and A p take A through the medium's
// faces, and are the benchmark's to the bit in vacuum. The right-hand side
// is a few charges, so that x is a picture: the potential around them.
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

// The three solvers of a race: Jacobi's steps, and conjugate gradients
// without a preconditioner and with Jacobi's.
enum class Lane { Jacobi, Cg, Pcg };

// What the picture's draw reads from the uniform block View.
struct View {
    int32_t grid[4];  // x: the side of the grid, y: texels in a row of an array's texture, z to w: the rows of water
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
uniform sampler2D u_pcg;
layout(std140) uniform View {
  ivec4 grid;
  vec4 look;
};
out vec4 o_color;
void main() {
  // Three squares, each in the middle of its third of the canvas.
  float third = look.x / 3.0;
  int lane = min(int(gl_FragCoord.x / third), 2);
  float size = min(third, look.y) * 0.92;
  vec2 origin = vec2(float(lane) * third + (third - size) * 0.5, (look.y - size) * 0.5);
  vec2 uv = (gl_FragCoord.xy - origin) / size;
  o_color = vec4(0.012, 0.012, 0.03, 1.0);
  if (uv.x < 0.0 || uv.y < 0.0 || uv.x >= 1.0 || uv.y >= 1.0) return;
  ivec2 cell = ivec2(uv * float(grid.x));
  vec3 ground = cell.y >= grid.z && cell.y < grid.w ? vec3(0.012, 0.035, 0.09) : o_color.rgb;
  int i = cell.y * grid.x + cell.x;
  ivec2 at = ivec2(i % grid.y, i / grid.y);
  // A sampler is chosen by a constant: GLSL ES 3.00 indexes no array of them by a variable.
  float x = lane == 0 ? texelFetch(u_jacobi, at, 0).r : lane == 1 ? texelFetch(u_cg, at, 0).r : texelFetch(u_pcg, at, 0).r;
  float v = x / look.z;
  // Warm above zero and cold below, with a line at every tenth.
  float strength = pow(min(abs(v), 1.0), 0.55);
  vec3 tone = v > 0.0 ? vec3(1.0, 0.50, 0.16) : vec3(0.18, 0.50, 1.0);
  float line = smoothstep(0.0, 0.12, abs(fract(v * 10.0 + 0.5) - 0.5));
  o_color = vec4(tone * strength * (0.62 + 0.38 * line) + ground, 1.0);
}
)";

class Race {
public:
    // Refused, with the reason in why(), where the grid has more cells than
    // 32 bits count or a texture of the device holds, holds no charge, or the
    // driver refuses one of the race's shaders.
    Race(glcb::Device& dev, uint32_t side, Medium medium = Medium::Vacuum)
        : dev_(dev), side_(side), n_(uint32_t(uint64_t(side) * side)), medium_(medium) {
        using glcb::kernel::Home;
        using glcb::kernel::Kernel;
        using glcb::kernel::Layout;
        using glcb::kernel::Program;
        const glcb::kernel::Type f32{glcb::kernel::Scalar::F32, 1}, vec4{glcb::kernel::Scalar::F32, 4},
            i32{glcb::kernel::Scalar::I32, 1};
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
            for (Cg& cg : cg_) {
                cg.x[f] = array(nullptr);
                cg.r[f] = array(nullptr);
                cg.p[f] = array(nullptr);
            }
        }
        for (glcb::ArrayId& left : left_) left = array(nullptr);
        if (!q_) return;
        if (!left_[kLanes - 1]) return;  // LCOV_EXCL_BR_LINE: of the size of q, which was made
        const std::vector<float> rhs = charges(side);
        normOfB_ = normOf(rhs);
        if (normOfB_ == 0.0) {
            why_ = "a grid of " + std::to_string(side) + " by " + std::to_string(side) + " is too coarse to hold the charges";
            return;
        }
        const std::vector<float> e = permittivity(side, medium);
        for (uint32_t row = 0; row < side; ++row) {
            if (e[size_t(row) * side] == 1.0f) continue;
            if (waterEnd_ == 0) waterBegin_ = int32_t(row);
            waterEnd_ = int32_t(row) + 1;
        }
        const Stencil a = stencil(side, e);
        b_ = array(rhs.data());
        faces_ = dev.createArray(vec4, n_, a.faces.data(), Home::Texture, &why_);
        diagonal_ = array(a.diagonal.data());
        inverse_ = array(a.inverse.data());
        if (!b_ || !faces_ || !diagonal_ || !inverse_) return;  // LCOV_EXCL_BR_LINE: of the size of q, which was made

        // The benchmark's update of x and r and its next direction, and the
        // demo's own: the starts, a Jacobi step, A p and the residual through
        // the faces, and the next direction with Jacobi's preconditioner.
        Kernel clear;
        clear.name = "clear";
        clear.out = {{"x", f32}};
        clear.body = "s.x = 0.0;";
        Kernel start;  // from x = 0 the residual is b, and the first direction b too
        start.name = "start";
        start.in = {{"b", f32}};
        start.out = {{"x", f32}, {"r", f32}, {"p", f32}};
        start.body = "s.x = 0.0;\ns.r = s.b;\ns.p = s.b;";
        Kernel startJacobi;  // or z = b / the diagonal, with Jacobi's preconditioner
        startJacobi.name = "startJacobi";
        startJacobi.in = {{"b", f32}, {"inverse", f32}};
        startJacobi.out = {{"x", f32}, {"r", f32}, {"p", f32}};
        startJacobi.body = "s.x = 0.0;\ns.r = s.b;\ns.p = s.inverse * s.b;";
        Kernel relax;  // x = (b + each neighbour's x through the face between) / the diagonal
        relax.name = "relax";
        relax.in = {{"b", f32}, {"faces", vec4}, {"inverse", f32}};
        relax.gather = {{"x", f32}};
        relax.out = {{"x", f32}};
        relax.params = {{"side", i32}};
        relax.body = bench::detail::neighboursOf("x") +
                     "s.x = ((((s.b + s.faces.x * l) + s.faces.y * r) + s.faces.z * d) + s.faces.w * u) * s.inverse;";
        // A v of a cell, every product rounded before it is taken away, as race::leftOver() works it out.
        const auto appliedTo = [](const std::string& v) {
            return "(((s.diagonal * load_" + v + "(gid) - s.faces.x * l) - s.faces.y * r) - s.faces.z * d) - s.faces.w * u";
        };
        Kernel apply;  // q = A p
        apply.name = "apply";
        apply.in = {{"faces", vec4}, {"diagonal", f32}};
        apply.gather = {{"p", f32}};
        apply.out = {{"q", f32}};
        apply.params = {{"side", i32}};
        apply.body = bench::detail::neighboursOf("p") + "s.q = " + appliedTo("p") + ";";
        Kernel residual;  // b - A x
        residual.name = "residual";
        residual.in = {{"b", f32}, {"faces", vec4}, {"diagonal", f32}};
        residual.gather = {{"x", f32}};
        residual.out = {{"left", f32}};
        residual.params = {{"side", i32}};
        residual.body = bench::detail::neighboursOf("x") + "s.left = s.b - (" + appliedTo("x") + ");";
        Kernel directJacobi;  // p = z + beta p, z = r / the diagonal
        directJacobi.name = "directJacobi";
        directJacobi.in = {{"r", f32}, {"p", f32}, {"inverse", f32}};
        directJacobi.gather = {{"next", f32}, {"last", f32}};
        directJacobi.out = {{"p", f32}};
        directJacobi.body = "float beta = load_next(0) / load_last(0);\ns.p = s.inverse * s.r + beta * s.p;";
        clear_ = pipeline(clear);
        cg_[0].start = pipeline(start);
        cg_[1].start = pipeline(startJacobi);
        relax_ = pipeline(relax);
        apply_ = pipeline(apply);
        residual_ = pipeline(residual);
        advance_ = pipeline(bench::detail::advanceKernel());
        cg_[0].direct = pipeline(bench::detail::directKernel());
        cg_[1].direct = pipeline(directJacobi);
        // Past here a handle is null where the driver refused a shader.
        if (!clear_ || !cg_[0].start || !cg_[1].start || !relax_ || !apply_ || !residual_ || !advance_ ||
            !cg_[0].direct || !cg_[1].direct)
            return;

        for (int m = 0; m < 2; ++m) {
            Cg& cg = cg_[m];
            for (int f = 0; f < 2; ++f) {
                // r.r, or r.z with Jacobi's preconditioner: the products of
                // r and z = r / the diagonal, z rounded first as the CPU's.
                cg.rz[f] = m == 0 ? dev.createReduction(f32, bench::kSolveWindow, {{"r", f32}}, bench::detail::kTermOfRr,
                                                        {{"r", cg.r[f]}}, &why_)
                                  : dev.createReduction(f32, bench::kSolveWindow, {{"r", f32}, {"inverse", f32}},
                                                        kTermOfRz, {{"r", cg.r[f]}, {"inverse", inverse_}}, &why_);
                cg.pq[f] = dev.createReduction(f32, bench::kSolveWindow, {{"p", f32}, {"q", f32}},
                                               bench::detail::kTermOfPq, {{"p", cg.p[f]}, {"q", q_}}, &why_);
                if (!cg.rz[f].result || !cg.pq[f].result) return;
            }
        }
        for (int lane = 0; lane < kLanes; ++lane) {
            // |b - A x|^2 of each lane's x.
            leftOver_[lane] = dev.createReduction(f32, bench::kSolveWindow, {{"left", f32}},
                                                  "load_left(i) * load_left(i)", {{"left", left_[lane]}}, &why_);
            if (!leftOver_[lane].result) return;
        }
        clears_ = dev.createBindGroup(clear_, {}, {{"x", jacobi_[0]}}, {}, &why_);
        cg_[0].starts = dev.createBindGroup(cg_[0].start, {{"b", b_}},
                                            {{"x", cg_[0].x[0]}, {"r", cg_[0].r[0]}, {"p", cg_[0].p[0]}}, {}, &why_);
        cg_[1].starts = dev.createBindGroup(cg_[1].start, {{"b", b_}, {"inverse", inverse_}},
                                            {{"x", cg_[1].x[0]}, {"r", cg_[1].r[0]}, {"p", cg_[1].p[0]}}, {}, &why_);
        for (int lane = 0; lane < kLanes; ++lane)
            residuals_[lane] =
                dev.createBindGroup(residual_, {{"b", b_}, {"faces", faces_}, {"diagonal", diagonal_}},
                                    {{"left", left_[lane]}}, {{"x", lane == 0 ? jacobi_[0] : cg_[lane - 1].x[0]}}, &why_);
        if (!clears_ || !cg_[0].starts || !cg_[1].starts || !residuals_[0] || !residuals_[1] || !residuals_[2]) return;  // LCOV_EXCL_BR_LINE: arrays that were made, by the kernels' names; a framebuffer the sums' did not refuse
        for (int f = 0; f < 2; ++f) {
            relaxes_[f] = dev.createBindGroup(relax_, {{"b", b_}, {"faces", faces_}, {"inverse", inverse_}},
                                              {{"x", jacobi_[1 - f]}}, {{"x", jacobi_[f]}}, &why_);
            if (!relaxes_[f]) return;  // LCOV_EXCL_BR_LINE: as above
            for (int m = 0; m < 2; ++m) {
                Cg& cg = cg_[m];
                cg.applies[f] = dev.createBindGroup(apply_, {{"faces", faces_}, {"diagonal", diagonal_}}, {{"q", q_}},
                                                    {{"p", cg.p[f]}}, &why_);
                cg.advances[f] =
                    dev.createBindGroup(advance_, {{"x", cg.x[f]}, {"r", cg.r[f]}, {"p", cg.p[f]}, {"q", q_}},
                                        {{"x", cg.x[1 - f]}, {"r", cg.r[1 - f]}},
                                        {{"rr", cg.rz[f].result}, {"pq", cg.pq[f].result}}, &why_);
                std::vector<glcb::Bind> in = {{"r", cg.r[1 - f]}, {"p", cg.p[f]}};
                if (m == 1) in.push_back({"inverse", inverse_});
                cg.directs[f] = dev.createBindGroup(cg.direct, in, {{"p", cg.p[1 - f]}},
                                                    {{"next", cg.rz[1 - f].result}, {"last", cg.rz[f].result}}, &why_);
                if (!cg.applies[f] || !cg.advances[f] || !cg.directs[f]) return;  // LCOV_EXCL_BR_LINE: as above
            }
        }

        glcb::ProgramDesc desc;
        desc.vertex = kDrawVertex;
        desc.fragment = kDrawFragment;
        desc.blocks = {{"View", 0}};
        desc.samplers = {{"u_jacobi", 0}, {"u_cg", 1}, {"u_pcg", 2}};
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
    [[nodiscard]] Medium medium() const { return medium_; }
    [[nodiscard]] uint64_t jacobiSteps() const { return jacobiSteps_; }
    [[nodiscard]] uint64_t cgIterations(Preconditioner m = Preconditioner::None) const { return cg_[int(m)].iterations; }

    // All three from x = 0 again.
    void recordRestart(glcb::CommandBuffer& cb) {
        cb.setComputePipeline(clear_);
        cb.setBindGroup(clears_);
        cb.dispatch(n_, 1);
        jacobiSteps_ = 0;
        for (Cg& cg : cg_) {
            cb.setComputePipeline(cg.start);
            cb.setBindGroup(cg.starts);
            cb.dispatch(n_, 1);
            cb.reduce(cg.rz[0]);
            cg.iterations = 0;
        }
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

    // An even number of conjugate gradient iterations, for the same reason,
    // without a preconditioner or with Jacobi's.
    void recordCg(glcb::CommandBuffer& cb, uint32_t iterations, Preconditioner m = Preconditioner::None) {
        assert(iterations % 2 == 0 && "conjugate gradients take an even number of iterations");
        const bench::Side side{int32_t(side_), {}};
        Cg& cg = cg_[int(m)];
        for (uint32_t k = 0; k < iterations; ++k) {
            const int f = int(k % 2);
            cb.setComputePipeline(apply_);
            cb.setBindGroup(cg.applies[f]);
            cb.dispatch(n_, 1, side);
            cb.reduce(cg.pq[f]);
            cb.setComputePipeline(advance_);
            cb.setBindGroup(cg.advances[f]);
            cb.dispatch(n_, 1);
            cb.reduce(cg.rz[1 - f]);
            cb.setComputePipeline(cg.direct);
            cb.setBindGroup(cg.directs[f]);
            cb.dispatch(n_, 1);
        }
        cg.iterations += iterations;
    }

    // b - A x of all three, each summed to one element.
    void recordResiduals(glcb::CommandBuffer& cb) {
        const bench::Side side{int32_t(side_), {}};
        for (int lane = 0; lane < kLanes; ++lane) {
            cb.setComputePipeline(residual_);  // a reduction leaves its own pipeline set
            cb.setBindGroup(residuals_[lane]);
            cb.dispatch(n_, 1, side);
            cb.reduce(leftOver_[lane]);
        }
    }

    // |b - A x| / |b| of a lane's x as the last recordResiduals() left it.
    // Waits for the GPU, and leaves the framebuffer unbound: dev.invalidate()
    // before the next submit.
    [[nodiscard]] double residual(Lane lane) const {
        return std::sqrt(double(bench::first<float>(dev_, leftOver_[int(lane)].result, 1))) / normOfB_;
    }

    // A lane's x as the steps recorded so far leave it, and its b - A x as the
    // last recordResiduals() left it. Both wait for the GPU and leave the
    // framebuffer unbound, as residual() does.
    [[nodiscard]] std::vector<float> x(Lane lane) const {
        return bench::all<float>(dev_, lane == Lane::Jacobi ? jacobi_[0] : cg_[int(lane) - 1].x[0], n_);
    }
    [[nodiscard]] std::vector<float> leftOver(Lane lane) const {
        return bench::all<float>(dev_, left_[int(lane)], n_);
    }

    // Jacobi's x on the left, the conjugate gradients' in the middle and the
    // preconditioned's on the right, each over the water, if any.
    void recordDraw(glcb::CommandBuffer& cb, int width, int height, float brightest) {
        View view{};
        view.grid[0] = int32_t(side_);
        view.grid[1] = int32_t(glcb::kernel::fold(n_, dev_.caps().textureSize).width);
        view.grid[2] = waterBegin_;
        view.grid[3] = waterEnd_;
        view.look[0] = float(width);
        view.look[1] = float(height);
        view.look[2] = brightest;
        cb.setPipeline(picture_);
        cb.setVertexArray(noAttributes_);
        cb.setUniforms(0, view);
        cb.setTexture(0, GL_TEXTURE_2D, dev_.texture(jacobi_[0]));
        cb.setTexture(1, GL_TEXTURE_2D, dev_.texture(cg_[0].x[0]));
        cb.setTexture(2, GL_TEXTURE_2D, dev_.texture(cg_[1].x[0]));
        cb.draw(3);
    }

private:
    static constexpr int kLanes = 3;
    // r.z with Jacobi's preconditioner: r times z = r / the diagonal, z rounded first.
    static constexpr const char* kTermOfRz = "load_r(i) * (load_inverse(i) * load_r(i))";

    // One lane of conjugate gradients: its arrays, two of each that an
    // iteration goes from and to, and its sums, kernels and bindings.
    struct Cg {
        glcb::ArrayId x[2] = {}, r[2] = {}, p[2] = {};
        glcb::Reduction rz[2], pq[2];  // r.z (r.r without a preconditioner) and p.q
        glcb::ComputePipelineId start = 0, direct = 0;
        glcb::BindGroupId starts = 0, applies[2] = {}, advances[2] = {}, directs[2] = {};
        uint64_t iterations = 0;
    };

    glcb::Device& dev_;
    uint32_t side_, n_;
    Medium medium_;
    std::string why_;
    bool ok_ = false;
    double normOfB_ = 1.0;
    uint64_t jacobiSteps_ = 0;
    int32_t waterBegin_ = 0, waterEnd_ = 0;  // the rows of water, from the first to past the last
    glcb::ArrayId b_ = 0, faces_ = 0, diagonal_ = 0, inverse_ = 0, q_ = 0, jacobi_[2] = {}, left_[kLanes] = {};
    Cg cg_[2];  // without a preconditioner, and with Jacobi's: by Preconditioner
    glcb::ComputePipelineId clear_ = 0, relax_ = 0, apply_ = 0, residual_ = 0, advance_ = 0;
    glcb::BindGroupId clears_ = 0, residuals_[kLanes] = {}, relaxes_[2] = {};
    glcb::Reduction leftOver_[kLanes];
    glcb::PipelineId picture_ = 0;
    GLuint noAttributes_ = 0;
};

}  // namespace race
