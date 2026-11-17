// Demo: a galaxy stepped on the GPU of a WebGL2 / GLES 3.0 context.
//
// A few massive bodies orbit one another and a great many light particles
// fall around them. One kernel of a dozen lines does both: it gathers the
// bodies and moves its own element. Everything lives in float textures, so a
// step is one triangle per group and nothing is copied or read back; the
// frame then draws the particles straight from the texture the step wrote.
//
// No Emscripten here: galaxy_page.cc is the page, and the same header runs on
// a native context.
#pragma once

#include "glcb/glcb.h"
#include "glcb/kernel.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace galaxy {

struct Settings {
    uint32_t particles = 1u << 18;
    uint32_t bodies = 24;
    uint32_t substeps = 2;  // steps of the simulation per frame
    float dt = 0.004f;
    float soft = 0.02f;     // added to the squared distance: no body pulls infinitely
};

// std140: what the kernel's parameter struct P is laid out as.
struct StepParams {
    float dt, soft, pad[2];
};

// The one kernel. s.pos.w is the element's mass, which only a body has.
inline glcb::kernel::Kernel fallKernel() {
    using glcb::kernel::Scalar;
    const glcb::kernel::Type vec4{Scalar::F32, 4}, f32{Scalar::F32, 1};
    glcb::kernel::Kernel k;
    k.name = "fall";
    k.in = k.out = {{"pos", vec4}, {"vel", vec4}};
    k.gather = {{"bodies", vec4}};
    k.params = {{"dt", f32}, {"soft", f32}};
    k.body = "vec3 acc = vec3(0.0);\n"
             "for (int j = 0; j < size_bodies(); ++j) {\n"
             "  vec4 b = load_bodies(j);\n"
             "  vec3 d = b.xyz - s.pos.xyz;\n"
             "  float r2 = dot(d, d) + P.soft;\n"
             "  acc += d * (b.w * inversesqrt(r2) / r2);\n"
             "}\n"
             "s.vel.xyz += acc * P.dt;\n"
             "s.pos.xyz += s.vel.xyz * P.dt;";
    return k;
}

// A cheap generator of numbers in [0, 1): the start only has to look natural.
struct Random {
    uint32_t state;
    float next() {
        state = state * 1664525u + 1013904223u;
        return float(state >> 8) / 16777216.0f;
    }
};

// A disc of `count` elements in circular orbit round a mass `centre` at the
// origin, between radii `inner` and `outer`: four floats of position and four
// of velocity each. `mass` gives element i its mass (pos.w).
template <class Mass>
void disc(uint32_t count, float centre, float inner, float outer, float thickness, uint32_t seed, Mass mass,
          std::vector<float>& pos, std::vector<float>& vel) {
    Random random{seed};
    pos.assign(size_t(count) * 4, 0.0f);
    vel.assign(size_t(count) * 4, 0.0f);
    for (uint32_t i = 0; i < count; ++i) {
        const float r = inner + (outer - inner) * std::sqrt(random.next());
        const float angle = 6.2831853f * random.next();
        const float speed = std::sqrt(centre / r);
        pos[size_t(i) * 4 + 0] = r * std::cos(angle);
        pos[size_t(i) * 4 + 1] = thickness * (random.next() - 0.5f);
        pos[size_t(i) * 4 + 2] = r * std::sin(angle);
        pos[size_t(i) * 4 + 3] = mass(i);
        vel[size_t(i) * 4 + 0] = -speed * std::sin(angle);
        vel[size_t(i) * 4 + 2] = speed * std::cos(angle);
    }
}

// What the frame's draw reads from the uniform block View.
struct View {
    float viewProj[16];
    int32_t fold[4];   // x: row length - 1, y: log2(row length)
    float look[4];     // x: point size, y: brightness, z: speed that is drawn hottest, w: 1 for a body
};

constexpr const char* kDrawVertex = R"(#version 300 es
precision highp float;
precision highp sampler2D;
uniform sampler2D u_pos;
uniform sampler2D u_vel;
layout(std140) uniform View {
  mat4 viewProj;
  ivec4 fold;
  vec4 look;
};
out vec3 v_color;
out float v_glow;
void main() {
  ivec2 at = ivec2(gl_VertexID & fold.x, gl_VertexID >> fold.y);
  vec4 p = texelFetch(u_pos, at, 0);
  float speed = length(texelFetch(u_vel, at, 0).xyz);
  gl_Position = viewProj * vec4(p.xyz, 1.0);
  float heat = clamp(speed / look.z, 0.0, 1.0);
  vec3 star = mix(vec3(0.10, 0.25, 1.0), vec3(1.0, 0.55, 0.20), heat);
  // A body is a glow as wide as its mass is large; a particle is a dot.
  gl_PointSize = look.w > 0.5 ? look.x * (1.0 + 0.6 * log2(1.0 + p.w)) : look.x;
  v_color = (look.w > 0.5 ? vec3(1.0, 0.92, 0.80) : star) * look.y;
  v_glow = look.w;
}
)";
constexpr const char* kDrawFragment = R"(#version 300 es
precision mediump float;
in vec3 v_color;
in float v_glow;
out vec4 o_color;
void main() {
  float fade = 1.0;
  if (v_glow > 0.5) {
    float d = length(gl_PointCoord - vec2(0.5)) * 2.0;
    fade = pow(max(1.0 - d, 0.0), 2.5);
  }
  o_color = vec4(v_color * fade, 1.0);
}
)";

// Column-major 4x4 matrices, as GLSL reads them.
struct Mat4 {
    float m[16];
};
inline Mat4 multiply(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for (int c = 0; c < 4; ++c)
        for (int row = 0; row < 4; ++row)
            for (int k = 0; k < 4; ++k) r.m[c * 4 + row] += a.m[k * 4 + row] * b.m[c * 4 + k];
    return r;
}
inline Mat4 perspective(float fovY, float aspect, float zNear, float zFar) {
    const float f = 1.0f / std::tan(fovY * 0.5f);
    Mat4 r{};
    r.m[0] = f / aspect;
    r.m[5] = f;
    r.m[10] = (zFar + zNear) / (zNear - zFar);
    r.m[11] = -1.0f;
    r.m[14] = 2.0f * zFar * zNear / (zNear - zFar);
    return r;
}
// A camera on a circle of radius `distance` round the origin, `height` above the disc.
inline Mat4 orbitCamera(float angle, float distance, float height) {
    const float eye[3] = {distance * std::cos(angle), height, distance * std::sin(angle)};
    const float length = std::sqrt(eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]);
    const float f[3] = {-eye[0] / length, -eye[1] / length, -eye[2] / length};  // towards the origin
    const float sLength = std::sqrt(f[2] * f[2] + f[0] * f[0]);
    const float s[3] = {-f[2] / sLength, 0.0f, f[0] / sLength};                 // f x up
    const float u[3] = {s[1] * f[2] - s[2] * f[1], s[2] * f[0] - s[0] * f[2], s[0] * f[1] - s[1] * f[0]};
    Mat4 r{};
    r.m[0] = s[0], r.m[4] = s[1], r.m[8] = s[2];
    r.m[1] = u[0], r.m[5] = u[1], r.m[9] = u[2];
    r.m[2] = -f[0], r.m[6] = -f[1], r.m[10] = -f[2];
    r.m[12] = -(s[0] * eye[0] + s[1] * eye[1] + s[2] * eye[2]);
    r.m[13] = -(u[0] * eye[0] + u[1] * eye[1] + u[2] * eye[2]);
    r.m[14] = f[0] * eye[0] + f[1] * eye[1] + f[2] * eye[2];
    r.m[15] = 1.0f;
    return r;
}

// The simulation on a device: two sets of arrays, stepped there and back.
class Galaxy {
public:
    Galaxy(glcb::Device& dev, const Settings& settings) : dev_(dev), settings_(settings) {
        using glcb::kernel::Home;
        using glcb::kernel::Scalar;
        const glcb::kernel::Type vec4{Scalar::F32, 4};
        const glcb::kernel::Kernel kernel = fallKernel();
        const glcb::kernel::Program program{{&kernel}};
        glcb::kernel::Layout layout;
        layout.in.assign(kernel.in.size(), Home::Texture);
        layout.out.assign(kernel.out.size(), Home::Texture);
        pipeline_ = dev.createComputePipeline(program, layout, &why_);
        if (!pipeline_) return;

        // One heavy body in the middle, the others far lighter and in orbit round it.
        const float centre = 1000.0f;
        std::vector<float> pos, vel;
        disc(settings.bodies, centre, 2.0f, 7.0f, 0.3f, 7u,
             [&](uint32_t i) { return i == 0 ? centre : 2.0f + float(i % 5) * 6.0f; }, pos, vel);
        for (int k = 0; k < 3; ++k) pos[k] = vel[k] = 0.0f;  // body 0 is the centre
        for (Set& set : sets_) {
            set.bodyPos = dev.createArray(vec4, settings.bodies, pos.data(), Home::Texture, &why_);
            set.bodyVel = dev.createArray(vec4, settings.bodies, vel.data(), Home::Texture, &why_);
        }
        disc(settings.particles, centre, 0.6f, 9.0f, 0.15f, 99u, [](uint32_t) { return 0.0f; }, pos, vel);
        for (Set& set : sets_) {
            set.pos = dev.createArray(vec4, settings.particles, pos.data(), Home::Texture, &why_);
            set.vel = dev.createArray(vec4, settings.particles, vel.data(), Home::Texture, &why_);
            if (!set.pos || !set.vel || !set.bodyPos || !set.bodyVel) return;
        }
        for (int from = 0; from < 2; ++from) {
            const Set& a = sets_[from];
            const Set& b = sets_[1 - from];
            groups_[from].particles = dev.createBindGroup(pipeline_, {{"pos", a.pos}, {"vel", a.vel}},
                                                          {{"pos", b.pos}, {"vel", b.vel}}, {{"bodies", a.bodyPos}}, &why_);
            groups_[from].bodies = dev.createBindGroup(pipeline_, {{"pos", a.bodyPos}, {"vel", a.bodyVel}},
                                                       {{"pos", b.bodyPos}, {"vel", b.bodyVel}}, {{"bodies", a.bodyPos}}, &why_);
            if (!groups_[from].particles || !groups_[from].bodies) return;
        }

        glcb::ProgramDesc desc;
        desc.vertex = kDrawVertex;
        desc.fragment = kDrawFragment;
        desc.blocks = {{"View", 0}};
        desc.samplers = {{"u_pos", 0}, {"u_vel", 1}};
        glcb::Pipeline points;
        points.program = dev.program(desc, &why_);
        if (!points.program) return;
        points.topology = GL_POINTS;
        points.depthTest = points.depthWrite = false;
        points.blend = true;  // light adds up
        points.blendFunc = {{GL_ONE, GL_ONE, GL_ONE, GL_ONE}};
        points_ = dev.createPipeline(points);
        glGenVertexArrays(1, &noAttributes_);
        ok_ = true;
    }
    Galaxy(const Galaxy&) = delete;
    Galaxy& operator=(const Galaxy&) = delete;
    ~Galaxy() { glDeleteVertexArrays(1, &noAttributes_); }

    [[nodiscard]] bool ok() const { return ok_; }
    [[nodiscard]] const std::string& why() const { return why_; }
    [[nodiscard]] uint64_t steps() const { return steps_; }

    // The frame's steps: the particles and the bodies each move by the bodies as they were.
    void recordSteps(glcb::CommandBuffer& cb) {
        const StepParams params{settings_.dt, settings_.soft, {0.0f, 0.0f}};
        cb.setComputePipeline(pipeline_);
        for (uint32_t s = 0; s < settings_.substeps; ++s) {
            cb.setBindGroup(groups_[current_].particles);
            cb.dispatch(settings_.particles, 1, params);
            cb.setBindGroup(groups_[current_].bodies);
            cb.dispatch(settings_.bodies, 1, params);
            current_ = 1 - current_;
            ++steps_;
        }
    }

    // The frame's picture: every particle a point, then the bodies as larger ones.
    void recordDraw(glcb::CommandBuffer& cb, const Mat4& viewProj, float pointSize, float brightness) {
        const Set& now = sets_[current_];
        cb.setPipeline(points_);
        cb.setVertexArray(noAttributes_);
        drawPoints(cb, viewProj, now.pos, now.vel, settings_.particles, pointSize, brightness, false);
        drawPoints(cb, viewProj, now.bodyPos, now.bodyVel, settings_.bodies, 5.0f, 1.0f, true);
    }

private:
    struct Set {
        glcb::ArrayId pos = 0, vel = 0, bodyPos = 0, bodyVel = 0;
    };
    struct Groups {
        glcb::BindGroupId particles = 0, bodies = 0;
    };

    void drawPoints(glcb::CommandBuffer& cb, const Mat4& viewProj, glcb::ArrayId pos, glcb::ArrayId vel, uint32_t count,
                    float pointSize, float brightness, bool body) {
        const glcb::kernel::Fold fold = glcb::kernel::fold(count, dev_.caps().textureSize);
        View view{};
        for (int i = 0; i < 16; ++i) view.viewProj[i] = viewProj.m[i];
        view.fold[0] = int32_t(fold.width - 1);
        view.fold[1] = int32_t(std::lround(std::log2(double(fold.width))));
        view.look[0] = pointSize;
        view.look[1] = brightness;
        view.look[2] = 28.0f;
        view.look[3] = body ? 1.0f : 0.0f;
        cb.setUniforms(0, view);
        cb.setTexture(0, GL_TEXTURE_2D, dev_.texture(pos));
        cb.setTexture(1, GL_TEXTURE_2D, dev_.texture(vel));
        cb.draw(int32_t(count));
    }

    glcb::Device& dev_;
    Settings settings_;
    std::string why_;
    bool ok_ = false;
    glcb::ComputePipelineId pipeline_ = 0;
    glcb::PipelineId points_ = 0;
    GLuint noAttributes_ = 0;
    Set sets_[2];
    Groups groups_[2];  // groups_[i] reads set i and writes the other
    int current_ = 0;   // the set that holds the latest step
    uint64_t steps_ = 0;
};

}  // namespace galaxy
