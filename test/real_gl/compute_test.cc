// Feature: compute pipelines on a real GLES 3.0 driver with WebGL2's rules on.
// The mock can say which calls a dispatch makes; only a driver can say that
// they are legal and that the arrays end up holding the right numbers.
#include "test/real_gl/headless.h"

#include "glcb/angle.h"
#include "glcb/glcb.h"
#include "glcb/kernel.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using glcb::kernel::Home;
using glcb::kernel::Kernel;
using glcb::kernel::Layout;
using glcb::kernel::Program;
using glcb::kernel::Scalar;
using glcb::kernel::Type;

const Type f32{Scalar::F32, 1}, vec3{Scalar::F32, 3}, vec4{Scalar::F32, 4}, u32{Scalar::U32, 1};

// Every array of the program in a buffer.
Layout buffers(const Program& program) {
    const glcb::kernel::Arrays a = glcb::kernel::arrays(program);
    Layout l;
    l.in.assign(a.in.size(), Home::Buffer);
    l.out.assign(a.out.size(), Home::Buffer);
    return l;
}

// The array's elements, read straight from its buffer.
template <class T>
std::vector<T> read(const glcb::Device& dev, glcb::ArrayId array) {
    std::vector<T> out(dev.bytes(array) / sizeof(T));
    glBindBuffer(GL_ARRAY_BUFFER, dev.buffer(array));
    const void* p = glMapBufferRange(GL_ARRAY_BUFFER, 0, GLsizeiptr(dev.bytes(array)), GL_MAP_READ_BIT);
    if (p) std::memcpy(out.data(), p, dev.bytes(array));
    glUnmapBuffer(GL_ARRAY_BUFFER);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    return out;
}

Kernel number() {
    Kernel k;
    k.name = "number";
    k.out = {{"id", u32}};
    k.body = "s.id = uint(gid) * 3u + 5u;";
    return k;
}

class ComputeTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() { context = std::make_unique<realgl::Headless>(/*webglCompatible=*/true, 64, 64); }
    static void TearDownTestSuite() { context.reset(); }

    void SetUp() override {
        ASSERT_TRUE(context->ok()) << context->error();
        while (glGetError() != GL_NO_ERROR) {}
    }
    void TearDown() override { EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR)) << "a GL error was left behind"; }

    glcb::PassDesc computePass() {
        glcb::PassDesc d;
        d.raster = false;
        return d;
    }

    static std::unique_ptr<realgl::Headless> context;
};
std::unique_ptr<realgl::Headless> ComputeTest::context;

// Scenario: a kernel that reads nothing numbers every element
//   Given a pipeline for a kernel that writes gid * 3 + 5, and an array of 1000 uint
//   When 1000 elements are dispatched
//   Then the context reports no error
//   And element i holds i * 3 + 5, exactly
TEST_F(ComputeTest, ADispatchWithoutInputsWritesEveryElement) {
    // Given
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    std::string why;
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program), &why);
    ASSERT_NE(pipeline, 0u) << why;
    const glcb::ArrayId id = dev.createArray(u32, 1000);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", id}}, &why);
    ASSERT_NE(group, 0u) << why;

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(1000, 1);
    dev.submit(computePass(), cb);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    std::vector<uint32_t> want(1000);
    for (uint32_t i = 0; i < 1000; ++i) want[i] = i * 3u + 5u;
    EXPECT_EQ(read<uint32_t>(dev, id), want);
}

// Scenario: particles ping-pong between two pairs of arrays, four steps in one submit
//   Given 100000 particles, a fused accelerate-and-move program and two bind groups,
//         each reading the arrays the other writes
//   When one stream dispatches four times, alternating the groups, each with its own time step
//   Then the context reports no error
//   And the arrays the last dispatch wrote hold what the CPU gets, to a relative 1e-5
//   And the particles moved
TEST_F(ComputeTest, FourDispatchesPingPongParticlesLikeTheCpu) {
    // Given
    Kernel accelerate;
    accelerate.name = "accelerate";
    accelerate.in = accelerate.out = {{"vel", vec4}};
    accelerate.params = {{"g", vec3}, {"dt", f32}};
    accelerate.body = "s.vel.xyz += P.g * P.dt;";
    Kernel move;
    move.name = "move";
    move.in = {{"pos", vec4}, {"vel", vec4}};
    move.out = {{"pos", vec4}};
    move.params = {{"dt", f32}};
    move.body = "s.pos.xyz += s.vel.xyz * P.dt;";
    const Program program{{&accelerate, &move}};
    struct Accelerate {
        float g[3], dt;
    };
    struct Move {
        float dt, pad[3];
    };
    constexpr size_t kCount = 100000;
    std::vector<float> pos(kCount * 4), vel(kCount * 4);
    for (size_t i = 0; i < kCount * 4; ++i) {
        pos[i] = 1e-5f * float(i) - 1.5f;
        vel[i] = 0.37f * float(i % 17) - 2.0f;
    }
    const float g[3] = {0.0f, -9.8f, 0.5f};
    const float dts[4] = {1.0f / 60, 1.0f / 120, 1.0f / 30, 1.0f / 240};
    std::vector<float> wantPos = pos, wantVel = vel;
    for (const float dt : dts) {
        for (size_t i = 0; i < kCount; ++i) {
            for (size_t c = 0; c < 3; ++c) {
                wantVel[i * 4 + c] += g[c] * dt;
                wantPos[i * 4 + c] += wantVel[i * 4 + c] * dt;
            }
        }
    }
    glcb::Device dev;
    std::string why;
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program), &why);
    ASSERT_NE(pipeline, 0u) << why;
    const glcb::ArrayId p[2] = {dev.createArray(vec4, kCount, pos.data()), dev.createArray(vec4, kCount)};
    const glcb::ArrayId v[2] = {dev.createArray(vec4, kCount, vel.data()), dev.createArray(vec4, kCount)};
    glcb::BindGroupId groups[2];
    for (int k = 0; k < 2; ++k) {
        groups[k] = dev.createBindGroup(pipeline, {{"pos", p[k]}, {"vel", v[k]}}, {{"pos", p[1 - k]}, {"vel", v[1 - k]}}, &why);
        ASSERT_NE(groups[k], 0u) << why;
    }

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    for (int step = 0; step < 4; ++step) {
        cb.setBindGroup(groups[step % 2]);
        cb.dispatch(uint32_t(kCount), 1, Accelerate{{g[0], g[1], g[2]}, dts[step]}, Move{dts[step], {}});
    }
    dev.submit(computePass(), cb);

    // Then
    // (four steps end in the arrays the first group reads)
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    const std::vector<float> gotPos = read<float>(dev, p[0]), gotVel = read<float>(dev, v[0]);
    size_t wrong = 0;
    for (size_t i = 0; i < kCount * 4; ++i) {
        if (std::abs(gotPos[i] - wantPos[i]) > 1e-5f * std::max(1.0f, std::abs(wantPos[i]))) ++wrong;
        if (std::abs(gotVel[i] - wantVel[i]) > 1e-5f * std::max(1.0f, std::abs(wantVel[i]))) ++wrong;
    }
    EXPECT_EQ(wrong, 0u);
    EXPECT_NE(wantPos[1], pos[1]);
}

// Scenario: a vertex buffer binding other code left behind
//   (WebGL2 refuses a capture into a buffer that is bound anywhere else, and
//    the generic vertex buffer binding counts)
//   Given an output array that raw GL left bound as the generic vertex buffer
//   When a dispatch into it is submitted while the device still believes nothing is bound
//   Then the draw is refused with GL_INVALID_OPERATION and the array keeps its contents
//   When the device is told its view is stale and the dispatch is submitted again
//   Then the context reports no error and the array is written
TEST_F(ComputeTest, AVertexBufferBindingLeftByOtherCodeNeedsInvalidate) {
    // Given
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const std::vector<uint32_t> sevens(64, 7u);
    const glcb::ArrayId id = dev.createArray(u32, 64, sevens.data());
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", id}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(64, 1);
    glBindBuffer(GL_ARRAY_BUFFER, dev.buffer(id));

    // When
    dev.submit(computePass(), cb);
    const GLenum stale = glGetError();
    while (glGetError() != GL_NO_ERROR) {}
    const std::vector<uint32_t> untouched = read<uint32_t>(dev, id);

    // Then
    EXPECT_EQ(stale, GLenum(GL_INVALID_OPERATION));
    EXPECT_EQ(untouched, sevens);

    // When
    glBindBuffer(GL_ARRAY_BUFFER, dev.buffer(id));
    dev.invalidate();
    dev.submit(computePass(), cb);
    const GLenum told = glGetError();

    // Then
    EXPECT_EQ(told, GLenum(GL_NO_ERROR));
    EXPECT_EQ(read<uint32_t>(dev, id)[63], 63u * 3u + 5u);
}

// Scenario: a kernel gathers from an array the device keeps in a texture, exactly
//   Given a table of 10000 uint in an array, which takes more than one row of its texture
//   And a kernel that writes table[(gid * 7) % size] for each of 10000 elements
//   When a bind group gathers the table and is dispatched
//   Then the context reports no error: the copy from the array's buffer into the texture is legal
//   And every element holds the table entry the CPU picks, bit for bit
TEST_F(ComputeTest, AKernelGathersFromAnArrayExactly) {
    // Given
    constexpr uint32_t kCount = 10000;
    std::vector<uint32_t> table(kCount);
    for (uint32_t i = 0; i < kCount; ++i) table[i] = i * i * 2654435761u + 1u;
    Kernel pick;
    pick.name = "pick";
    pick.out = {{"got", u32}};
    pick.gather = {{"table", u32}};
    pick.body = "s.got = load_table((gid * 7) % size_table());";
    const Program program{{&pick}};
    glcb::Device dev;
    std::string why;
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program), &why);
    ASSERT_NE(pipeline, 0u) << why;
    const glcb::ArrayId got = dev.createArray(u32, kCount), from = dev.createArray(u32, kCount, table.data());

    // When
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"got", got}}, {{"table", from}}, &why);
    ASSERT_NE(group, 0u) << why;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(kCount, 1);
    dev.submit(computePass(), cb);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    ASSERT_GT(kCount, glcb::kernel::fold(kCount, dev.caps().textureSize).width) << "the table fits one row here";
    std::vector<uint32_t> want(kCount);
    for (uint32_t i = 0; i < kCount; ++i) want[i] = table[(i * 7) % kCount];
    EXPECT_EQ(read<uint32_t>(dev, got), want);
}

// Scenario: an array is reversed in place, because a gather reads it as it was
//   Given an array of 1000 uint and a kernel that gathers it and writes it back to front
//   When a bind group gathers and writes the same array, dispatched once, and then once more
//   Then the context reports no error either time
//   And the array is reversed after the first dispatch and as it began after the second
TEST_F(ComputeTest, AnArrayIsReversedInPlace) {
    // Given
    constexpr uint32_t kCount = 1000;
    std::vector<uint32_t> start(kCount);
    for (uint32_t i = 0; i < kCount; ++i) start[i] = i * 2654435761u;
    Kernel reverse;
    reverse.name = "reverse";
    reverse.gather = {{"x", u32}};
    reverse.out = {{"x", u32}};
    reverse.body = "s.x = load_x(size_x() - 1 - gid);";
    const Program program{{&reverse}};
    glcb::Device dev;
    std::string why;
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program), &why);
    ASSERT_NE(pipeline, 0u) << why;
    const glcb::ArrayId x = dev.createArray(u32, kCount, start.data());
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"x", x}}, {{"x", x}}, &why);
    ASSERT_NE(group, 0u) << why;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(kCount, 1);

    // When
    dev.submit(computePass(), cb);
    const GLenum first = glGetError();
    const std::vector<uint32_t> once = read<uint32_t>(dev, x);
    dev.submit(computePass(), cb);
    const GLenum second = glGetError();
    const std::vector<uint32_t> twice = read<uint32_t>(dev, x);

    // Then
    EXPECT_EQ(first, GLenum(GL_NO_ERROR));
    EXPECT_EQ(second, GLenum(GL_NO_ERROR));
    EXPECT_EQ(once, std::vector<uint32_t>(start.rbegin(), start.rend()));
    EXPECT_EQ(twice, start);
}

// Scenario: gravity gathers every body, fused with the step that moves them, for three steps
//   Given 512 bodies in an array, and a second array to step into
//   And a kernel that sums the pull of every body, fused with a kernel that moves the body by it
//   And two bind groups that ping-pong the arrays, each gathering the array it reads
//   When three steps are dispatched in one submit
//   Then the context reports no error
//   And every body is where three steps on the CPU put it, to a relative 1e-4:
//       each step gathered what the step before it wrote
TEST_F(ComputeTest, GravityGathersEveryBodyStepAfterStep) {
    // Given
    constexpr size_t kCount = 512;
    constexpr int kSteps = 3;
    std::vector<float> pos(kCount * 4);
    for (size_t i = 0; i < kCount; ++i) {
        pos[i * 4 + 0] = std::sin(float(i) * 0.37f) * 3.0f;
        pos[i * 4 + 1] = std::cos(float(i) * 0.91f) * 3.0f;
        pos[i * 4 + 2] = std::sin(float(i) * 0.13f + 1.0f) * 3.0f;
        pos[i * 4 + 3] = 1.0f + float(i % 5);  // mass
    }
    Kernel gravity;
    gravity.name = "gravity";
    gravity.in = {{"pos", vec4}};
    gravity.gather = {{"bodies", vec4}};
    gravity.temps = {{"acc", vec3}};
    gravity.params = {{"soft2", f32}};
    gravity.body =
        "s.acc = vec3(0.0);\n"
        "for (int j = 0; j < size_bodies(); ++j) {\n"
        "  vec4 b = load_bodies(j);\n"
        "  vec3 d = b.xyz - s.pos.xyz;\n"
        "  float r2 = dot(d, d) + P.soft2;\n"
        "  s.acc += d * (b.w / (r2 * sqrt(r2)));\n"
        "}";
    Kernel drift;
    drift.name = "drift";
    drift.in = drift.out = {{"pos", vec4}};
    drift.params = {{"dt", f32}};
    drift.body = "s.pos.xyz += s.acc * P.dt;";
    const Program program{{&gravity, &drift}};
    struct Soft {
        float soft2, pad[3];
    };
    struct Dt {
        float dt, pad[3];
    };
    const float soft2 = 0.01f, dt = 1e-2f;
    std::vector<float> want = pos;
    for (int step = 0; step < kSteps; ++step) {
        const std::vector<float> was = want;
        for (size_t i = 0; i < kCount; ++i) {
            float acc[3] = {0, 0, 0};
            for (size_t j = 0; j < kCount; ++j) {
                const float d[3] = {was[j * 4] - was[i * 4], was[j * 4 + 1] - was[i * 4 + 1], was[j * 4 + 2] - was[i * 4 + 2]};
                const float r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + soft2;
                const float pull = was[j * 4 + 3] / (r2 * std::sqrt(r2));
                for (size_t c = 0; c < 3; ++c) acc[c] += d[c] * pull;
            }
            for (size_t c = 0; c < 3; ++c) want[i * 4 + c] += acc[c] * dt;
        }
    }
    glcb::Device dev;
    std::string why;
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program), &why);
    ASSERT_NE(pipeline, 0u) << why;
    const glcb::ArrayId p[2] = {dev.createArray(vec4, kCount, pos.data()), dev.createArray(vec4, kCount)};
    glcb::BindGroupId groups[2];
    for (int k = 0; k < 2; ++k) {
        groups[k] = dev.createBindGroup(pipeline, {{"pos", p[k]}}, {{"pos", p[1 - k]}}, {{"bodies", p[k]}}, &why);
        ASSERT_NE(groups[k], 0u) << why;
    }

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    for (int step = 0; step < kSteps; ++step) {
        cb.setBindGroup(groups[step % 2]);
        cb.dispatch(uint32_t(kCount), 1, Soft{soft2, {}}, Dt{dt, {}});
    }
    dev.submit(computePass(), cb);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    const std::vector<float> got = read<float>(dev, p[kSteps % 2]);
    size_t wrong = 0, moved = 0;
    for (size_t i = 0; i < kCount * 4; ++i) {
        if (std::abs(got[i] - want[i]) > 1e-4f * std::max(1.0f, std::abs(want[i]))) ++wrong;
        if (std::abs(want[i] - pos[i]) > 1e-3f) ++moved;
    }
    EXPECT_EQ(wrong, 0u);
    EXPECT_GT(moved, kCount);  // the three steps are told apart from two
}

}  // namespace

namespace {

// A framebuffer that draws into `targets`, one colour attachment each. It is left bound.
GLuint framebuffer(const std::vector<GLuint>& targets) {
    GLuint f = 0;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    std::vector<GLenum> buffers;
    for (size_t j = 0; j < targets.size(); ++j) {
        buffers.push_back(GLenum(GL_COLOR_ATTACHMENT0 + j));
        glFramebufferTexture2D(GL_FRAMEBUFFER, buffers.back(), GL_TEXTURE_2D, targets[j], 0);
    }
    glDrawBuffers(GLsizei(buffers.size()), buffers.data());
    return f;
}

// Four numbers per texel of an array that lives in a texture, read through a
// framebuffer of the test's own: every texel of the texture, not only the
// array's elements.
template <class T>
std::vector<T> texels(const glcb::Device& dev, glcb::ArrayId array, uint32_t count, GLenum format, GLenum type) {
    const glcb::kernel::Fold fold = glcb::kernel::fold(count, dev.caps().textureSize);
    std::vector<T> out(size_t(fold.width) * fold.rows * 4);
    const GLuint f = framebuffer({dev.texture(array)});
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glReadPixels(0, 0, GLsizei(fold.width), GLsizei(fold.rows), format, type, out.data());
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &f);
    return out;
}

}  // namespace

// Scenario: a program in textures runs every dispatched element once, on integers, and no other texel
//   Given a kernel that reads a uint and an ivec2 array, gathers a table and writes
//     a uint, an ivec2 and a uvec3 array, planned with its arrays in textures
//   And arrays of 9000 elements in textures, which fold into three rows of 4096,
//     the three that are written cleared to a mark, and the table in a buffer
//   When the device dispatches 5000 elements: one full row and 904 texels of the second
//   Then the context reports no error
//   And texel i of each output holds what the CPU computes for element i, exactly
//   And every texel past the 5000th still holds the mark: the rest of the second row
//     was discarded and the third row was never drawn
TEST_F(ComputeTest, AProgramInTexturesRunsEveryDispatchedElementOnceOnIntegers) {
    // Given
    constexpr uint32_t kCount = 9000, kRun = 5000, kMark = 0xDEADu;
    const Type ivec2{Scalar::I32, 2}, uvec3{Scalar::U32, 3};
    Kernel k;
    k.name = "scramble";
    k.in = {{"h", u32}, {"v", ivec2}};
    k.gather = {{"table", u32}};
    k.out = {{"h", u32}, {"sum", ivec2}, {"tag", uvec3}};
    k.params = {{"salt", u32}};
    k.body = "s.h = s.h * 3u + load_table(size_table() - 1 - gid) + P.salt;\n"
             "s.sum = s.v + ivec2(gid, -gid);\n"
             "s.tag = uvec3(uint(gid), s.h, 7u);";
    const Program program{{&k}};
    glcb::Device dev;
    ASSERT_GE(dev.caps().textureSize, 4096u);
    std::string why;
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{}, &why);
    ASSERT_NE(pipeline, 0u) << why;

    std::vector<uint32_t> h(kCount), table(kCount);
    std::vector<int32_t> v(kCount * 2);
    for (uint32_t i = 0; i < kCount; ++i) {
        h[i] = i * 2654435761u;
        v[i * 2] = int32_t(i) * 7 - 3000;
        v[i * 2 + 1] = -int32_t(i * i);
        table[i] = i * 40503u + 11u;
    }
    const glcb::ArrayId aH = dev.createArray(u32, kCount, h.data(), Home::Texture);
    const glcb::ArrayId aV = dev.createArray(ivec2, kCount, v.data(), Home::Texture);
    const glcb::ArrayId aTable = dev.createArray(u32, kCount, table.data());
    const glcb::ArrayId oH = dev.createArray(u32, kCount, nullptr, Home::Texture);
    const glcb::ArrayId oSum = dev.createArray(ivec2, kCount, nullptr, Home::Texture);
    const glcb::ArrayId oTag = dev.createArray(uvec3, kCount, nullptr, Home::Texture);
    const GLuint marking = framebuffer({dev.texture(oH), dev.texture(oSum), dev.texture(oTag)});
    const GLuint markU[4] = {kMark, kMark, kMark, kMark};
    const GLint markI[4] = {-7, -7, -7, -7};
    glClearBufferuiv(GL_COLOR, 0, markU);
    glClearBufferiv(GL_COLOR, 1, markI);
    glClearBufferuiv(GL_COLOR, 2, markU);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &marking);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {{"h", aH}, {"v", aV}},
                                                        {{"h", oH}, {"sum", oSum}, {"tag", oTag}}, {{"table", aTable}}, &why);
    ASSERT_NE(group, 0u) << why;
    struct Salt {
        uint32_t salt, pad[3];
    };

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(kRun, 1, Salt{99u, {}});
    dev.submit(computePass(), cb);
    const GLenum dispatched = glGetError();

    // Then
    EXPECT_EQ(dispatched, GLenum(GL_NO_ERROR));
    const std::vector<uint32_t> gotH = texels<uint32_t>(dev, oH, kCount, GL_RGBA_INTEGER, GL_UNSIGNED_INT);
    const std::vector<int32_t> gotSum = texels<int32_t>(dev, oSum, kCount, GL_RGBA_INTEGER, GL_INT);
    const std::vector<uint32_t> gotTag = texels<uint32_t>(dev, oTag, kCount, GL_RGBA_INTEGER, GL_UNSIGNED_INT);
    const size_t all = gotH.size() / 4;
    ASSERT_EQ(all, size_t(3 * 4096));
    size_t wrong = 0, kept = 0;
    for (uint32_t i = 0; i < kRun; ++i) {
        const uint32_t wantH = h[i] * 3u + table[kCount - 1 - i] + 99u;
        if (gotH[i * 4] != wantH) ++wrong;
        if (gotSum[i * 4] != v[i * 2] + int32_t(i) || gotSum[i * 4 + 1] != v[i * 2 + 1] - int32_t(i)) ++wrong;
        if (gotTag[i * 4] != i || gotTag[i * 4 + 1] != wantH || gotTag[i * 4 + 2] != 7u) ++wrong;
    }
    for (size_t i = kRun; i < all; ++i)
        if (gotH[i * 4] == kMark && gotSum[i * 4] == -7 && gotSum[i * 4 + 1] == -7 && gotTag[i * 4] == kMark) ++kept;
    EXPECT_EQ(wrong, 0u);
    EXPECT_EQ(kept, all - kRun);
}

// Scenario: the fused N-body step runs in float textures like on the CPU, step after step
//   Given 300 bodies, their pos and vel in arrays that live in float textures, and a second pair to step into
//   And gravity, kick and move fused into one program over textures that gathers the pos it reads
//   And a device that turned EXT_color_buffer_float on
//   And two bind groups that ping-pong the pairs
//   When three steps are dispatched in one submit, each reading what the one before it wrote
//   Then the context reports no error
//   And every pos and vel is where three steps on the CPU put it, to a relative 1e-4
TEST_F(ComputeTest, TheFusedNBodyStepRunsInFloatTexturesStepAfterStep) {
    // Given
    constexpr uint32_t kCount = 300;
    constexpr int kSteps = 3;
    const float soft2 = 0.01f, dt = 1e-2f;
    Kernel gravity;
    gravity.name = "gravity";
    gravity.in = {{"pos", vec4}};
    gravity.gather = {{"bodies", vec4}};
    gravity.temps = {{"acc", vec3}};
    gravity.params = {{"soft2", f32}};
    gravity.body =
        "s.acc = vec3(0.0);\n"
        "for (int j = 0; j < size_bodies(); ++j) {\n"
        "  vec4 b = load_bodies(j);\n"
        "  vec3 d = b.xyz - s.pos.xyz;\n"
        "  float r2 = dot(d, d) + P.soft2;\n"
        "  s.acc += d * (b.w / (r2 * sqrt(r2)));\n"
        "}";
    Kernel kick;
    kick.name = "kick";
    kick.in = kick.out = {{"vel", vec4}};
    kick.params = {{"dt", f32}};
    kick.body = "s.vel.xyz += s.acc * P.dt;";
    Kernel move;
    move.name = "move";
    move.in = {{"pos", vec4}, {"vel", vec4}};
    move.out = {{"pos", vec4}};
    move.params = {{"dt", f32}};
    move.body = "s.pos.xyz += s.vel.xyz * P.dt;";
    const Program fused{{&gravity, &kick, &move}};
    // A WebGL-compatible context has the extension off until the device asks for it.
    glcb::Device dev(glcb::angle::api(eglGetProcAddress));
    ASSERT_TRUE(dev.caps().colorBufferFloat) << "this driver has no EXT_color_buffer_float";
    std::string why;
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(fused, Layout{}, &why);
    ASSERT_NE(pipeline, 0u) << why;

    std::vector<float> pos(kCount * 4, 0.0f), vel(kCount * 4, 0.0f);
    for (uint32_t i = 0; i < kCount; ++i) {
        pos[i * 4 + 0] = std::sin(float(i) * 0.37f) * 3.0f;
        pos[i * 4 + 1] = std::cos(float(i) * 0.91f) * 3.0f;
        pos[i * 4 + 2] = std::sin(float(i) * 0.13f + 1.0f) * 3.0f;
        pos[i * 4 + 3] = 1.0f + float(i % 5);  // mass
        vel[i * 4 + 0] = std::cos(float(i) * 0.5f) * 0.1f;
        vel[i * 4 + 1] = std::sin(float(i) * 0.7f) * 0.1f;
    }
    std::vector<float> wantPos = pos, wantVel = vel;
    for (int step = 0; step < kSteps; ++step) {
        const std::vector<float> was = wantPos;
        for (uint32_t i = 0; i < kCount; ++i) {
            float acc[3] = {0, 0, 0};
            for (uint32_t j = 0; j < kCount; ++j) {
                const float d[3] = {was[j * 4] - was[i * 4], was[j * 4 + 1] - was[i * 4 + 1], was[j * 4 + 2] - was[i * 4 + 2]};
                const float r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + soft2;
                const float pull = was[j * 4 + 3] / (r2 * std::sqrt(r2));
                for (size_t c = 0; c < 3; ++c) acc[c] += d[c] * pull;
            }
            for (size_t c = 0; c < 3; ++c) {
                wantVel[i * 4 + c] += acc[c] * dt;
                wantPos[i * 4 + c] += wantVel[i * 4 + c] * dt;
            }
        }
    }
    glcb::ArrayId aPos[2], aVel[2];
    for (int k = 0; k < 2; ++k) {
        aPos[k] = dev.createArray(vec4, kCount, k == 0 ? pos.data() : nullptr, Home::Texture);
        aVel[k] = dev.createArray(vec4, kCount, k == 0 ? vel.data() : nullptr, Home::Texture);
    }
    // Step k draws into the pair it does not read, and gathers the pos it reads.
    glcb::BindGroupId groups[2];
    for (int k = 0; k < 2; ++k) {
        groups[k] = dev.createBindGroup(pipeline, {{"pos", aPos[k]}, {"vel", aVel[k]}},
                                        {{"pos", aPos[1 - k]}, {"vel", aVel[1 - k]}}, {{"bodies", aPos[k]}}, &why);
        ASSERT_NE(groups[k], 0u) << why;
    }
    const GLenum made = glGetError();
    struct One {
        float value, pad[3];
    };

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    for (int step = 0; step < kSteps; ++step) {
        cb.setBindGroup(groups[step % 2]);
        cb.dispatch(kCount, 1, One{soft2, {}}, One{dt, {}}, One{dt, {}});
    }
    dev.submit(computePass(), cb);
    const GLenum dispatched = glGetError();

    // Then
    EXPECT_EQ(made, GLenum(GL_NO_ERROR));
    EXPECT_EQ(dispatched, GLenum(GL_NO_ERROR));
    const std::vector<float> gotPos = texels<float>(dev, aPos[kSteps % 2], kCount, GL_RGBA, GL_FLOAT);
    const std::vector<float> gotVel = texels<float>(dev, aVel[kSteps % 2], kCount, GL_RGBA, GL_FLOAT);
    size_t wrong = 0, moved = 0;
    for (size_t i = 0; i < size_t(kCount) * 4; ++i) {
        if (std::abs(gotPos[i] - wantPos[i]) > 1e-4f * std::max(1.0f, std::abs(wantPos[i]))) ++wrong;
        if (std::abs(gotVel[i] - wantVel[i]) > 1e-4f * std::max(1.0f, std::abs(wantVel[i]))) ++wrong;
        if (std::abs(wantPos[i] - pos[i]) > 1e-4f) ++moved;
    }
    EXPECT_EQ(wrong, 0u);
    EXPECT_GT(moved, size_t(kCount));
}

// Scenario: a dispatch over textures is not disturbed by what a raster pass left, and gives the state back
//   Given a raster pass of 64 by 64 whose pipeline culls front faces, blends and tests depth
//   And the pipeline that numbers an array of 5000 uints in a texture
//   When the raster pass, a compute pass with the dispatch, and the raster pass again are submitted
//   Then the context reports no error
//   And element i holds i * 3 + 5: the triangle was not culled
//   And the canvas is bound when the compute pass ends
//   And afterwards the canvas is bound, the viewport is 64 by 64, and culling and blending are on again
TEST_F(ComputeTest, ADispatchOverTexturesIsNotDisturbedByARasterPassAndGivesTheStateBack) {
    // Given
    constexpr uint32_t kCount = 5000;
    glcb::Device dev;
    glcb::Pipeline hostile;
    hostile.cull = GL_FRONT;
    hostile.blend = true;
    hostile.blendFunc = {{GL_ZERO, GL_ONE, GL_ZERO, GL_ONE}};
    hostile.depthFunc = GL_NEVER;
    const glcb::PipelineId raster = dev.createPipeline(hostile);
    glcb::CommandBuffer scene(dev.caps().uboAlign);
    scene.setPipeline(raster);
    glcb::PassDesc pass;
    pass.width = pass.height = 64;
    const Kernel k = number();
    const Program program{{&k}};
    std::string why;
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{}, &why);
    ASSERT_NE(pipeline, 0u) << why;
    const glcb::ArrayId id = dev.createArray(u32, kCount, nullptr, Home::Texture);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", id}}, &why);
    ASSERT_NE(group, 0u) << why;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(kCount, 1);

    // When
    dev.submit(pass, scene);
    dev.submit(computePass(), cb);
    GLint afterCompute = -1;
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &afterCompute);
    dev.submit(pass, scene);
    const GLenum submitted = glGetError();

    // Then
    EXPECT_EQ(submitted, GLenum(GL_NO_ERROR));
    GLint bound = -1, viewport[4] = {0, 0, 0, 0};
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &bound);
    glGetIntegerv(GL_VIEWPORT, viewport);
    EXPECT_EQ(afterCompute, 0);
    EXPECT_EQ(bound, 0);
    EXPECT_EQ(viewport[2], 64);
    EXPECT_EQ(viewport[3], 64);
    EXPECT_TRUE(glIsEnabled(GL_CULL_FACE));
    EXPECT_TRUE(glIsEnabled(GL_BLEND));
    const std::vector<uint32_t> got = texels<uint32_t>(dev, id, kCount, GL_RGBA_INTEGER, GL_UNSIGNED_INT);
    size_t wrong = 0;
    for (uint32_t i = 0; i < kCount; ++i)
        if (got[i * 4] != i * 3u + 5u) ++wrong;
    EXPECT_EQ(wrong, 0u);
    glDisable(GL_CULL_FACE);  // the context is shared with the cases after this one
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
}

// Scenario: an array drawn in a texture is gathered into a buffer in the same pass
//   Given the pipeline that numbers an array of 5000 uints in a texture
//   And a pipeline over buffers that gathers that array back to front into a buffer
//   When both are dispatched in one compute pass, the capture after the triangle
//   Then the context reports no error: the capture does not sample a texture of the bound framebuffer
//   And element i of the buffer holds (4999 - i) * 3 + 5
TEST_F(ComputeTest, AnArrayDrawnInATextureIsGatheredIntoABufferInTheSamePass) {
    // Given
    constexpr uint32_t kCount = 5000;
    glcb::Device dev;
    const Kernel n = number();
    Kernel back;
    back.name = "back";
    back.gather = {{"id", u32}};
    back.out = {{"mirrored", u32}};
    back.body = "s.mirrored = load_id(size_id() - 1 - gid);";
    const Program numbers{{&n}}, mirrors{{&back}};
    std::string why;
    const glcb::ComputePipelineId grid = dev.createComputePipeline(numbers, Layout{}, &why);
    ASSERT_NE(grid, 0u) << why;
    const glcb::ComputePipelineId feedback = dev.createComputePipeline(mirrors, buffers(mirrors), &why);
    ASSERT_NE(feedback, 0u) << why;
    const glcb::ArrayId id = dev.createArray(u32, kCount, nullptr, Home::Texture);
    const glcb::ArrayId mirrored = dev.createArray(u32, kCount);
    const glcb::BindGroupId gridGroup = dev.createBindGroup(grid, {}, {{"id", id}}, &why);
    ASSERT_NE(gridGroup, 0u) << why;
    const glcb::BindGroupId feedbackGroup = dev.createBindGroup(feedback, {}, {{"mirrored", mirrored}}, {{"id", id}}, &why);
    ASSERT_NE(feedbackGroup, 0u) << why;

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(grid);
    cb.setBindGroup(gridGroup);
    cb.dispatch(kCount, 1);
    cb.setComputePipeline(feedback);
    cb.setBindGroup(feedbackGroup);
    cb.dispatch(kCount, 1);
    dev.submit(computePass(), cb);
    const GLenum dispatched = glGetError();

    // Then
    EXPECT_EQ(dispatched, GLenum(GL_NO_ERROR));
    std::vector<uint32_t> want(kCount);
    for (uint32_t i = 0; i < kCount; ++i) want[i] = (kCount - 1 - i) * 3u + 5u;
    EXPECT_EQ(read<uint32_t>(dev, mirrored), want);
}

// Scenario: a triangle between two captures is drawn, and the pass leaves the rasterizer on
//   Given a pipeline over buffers that adds one, with bind groups both ways over 5000 uints counted from 0
//   And the pipeline that numbers an array of 5000 uints in a texture
//   When a step, the numbering and a step back are dispatched in one compute pass
//   And a raster pass that clears the canvas to blue follows
//   Then the context reports no error
//   And the buffers hold i + 2 and i + 1: both captures ran
//   And element i of the texture holds i * 3 + 5: the triangle between them was not discarded
//   And the rasterizer is on when the compute pass ends, and the canvas is blue: the clear was not dropped
TEST_F(ComputeTest, ATriangleBetweenTwoCapturesIsDrawnAndThePassLeavesTheRasterizerOn) {
    // Given
    constexpr uint32_t kCount = 5000;
    glcb::Device dev;
    Kernel plus;
    plus.name = "plus";
    plus.in = plus.out = {{"x", u32}};
    plus.body = "s.x = s.x + 1u;";
    const Kernel n = number();
    const Program steps{{&plus}}, numbers{{&n}};
    std::string why;
    const glcb::ComputePipelineId feedback = dev.createComputePipeline(steps, buffers(steps), &why);
    ASSERT_NE(feedback, 0u) << why;
    const glcb::ComputePipelineId grid = dev.createComputePipeline(numbers, Layout{}, &why);
    ASSERT_NE(grid, 0u) << why;
    std::vector<uint32_t> start(kCount);
    for (uint32_t i = 0; i < kCount; ++i) start[i] = i;
    const glcb::ArrayId a = dev.createArray(u32, kCount, start.data()), b = dev.createArray(u32, kCount);
    const glcb::ArrayId id = dev.createArray(u32, kCount, nullptr, Home::Texture);
    const glcb::BindGroupId there = dev.createBindGroup(feedback, {{"x", a}}, {{"x", b}}, &why);
    ASSERT_NE(there, 0u) << why;
    const glcb::BindGroupId back = dev.createBindGroup(feedback, {{"x", b}}, {{"x", a}}, &why);
    ASSERT_NE(back, 0u) << why;
    const glcb::BindGroupId numbered = dev.createBindGroup(grid, {}, {{"id", id}}, &why);
    ASSERT_NE(numbered, 0u) << why;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(feedback);
    cb.setBindGroup(there);
    cb.dispatch(kCount, 1);
    cb.setComputePipeline(grid);
    cb.setBindGroup(numbered);
    cb.dispatch(kCount, 1);
    cb.setComputePipeline(feedback);
    cb.setBindGroup(back);
    cb.dispatch(kCount, 1);
    glcb::PassDesc blue;
    blue.width = blue.height = 64;
    blue.color[0] = blue.color[1] = 0;
    blue.color[2] = blue.color[3] = 1;
    const glcb::CommandBuffer nothing(dev.caps().uboAlign);

    // When
    dev.submit(computePass(), cb);
    const bool discarding = glIsEnabled(GL_RASTERIZER_DISCARD) == GL_TRUE;
    dev.submit(blue, nothing);
    const GLenum submitted = glGetError();

    // Then
    EXPECT_EQ(submitted, GLenum(GL_NO_ERROR));
    std::vector<uint32_t> twoOn(kCount), oneOn(kCount);
    for (uint32_t i = 0; i < kCount; ++i) {
        twoOn[i] = i + 2;
        oneOn[i] = i + 1;
    }
    EXPECT_EQ(read<uint32_t>(dev, a), twoOn);
    EXPECT_EQ(read<uint32_t>(dev, b), oneOn);
    const std::vector<uint32_t> got = texels<uint32_t>(dev, id, kCount, GL_RGBA_INTEGER, GL_UNSIGNED_INT);
    size_t wrong = 0;
    for (uint32_t i = 0; i < kCount; ++i)
        if (got[i * 4] != i * 3u + 5u) ++wrong;
    EXPECT_EQ(wrong, 0u);
    EXPECT_FALSE(discarding);
    uint8_t rgba[4] = {9, 9, 9, 9};
    glReadPixels(32, 32, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    EXPECT_EQ(rgba[0], 0);
    EXPECT_EQ(rgba[1], 0);
    EXPECT_EQ(rgba[2], 255);
}

// Scenario: arrays that live in textures are uploaded and gathered exactly
//   Given 5000 elements of three floats and 5000 of three uints, each made in a texture with data,
//     and 7 ivec2 and 9 floats made the same way: every kind of upload a context has to take
//   And a kernel that gathers all four and writes, per element, what it found back to front
//   When one dispatch runs over arrays in buffers
//   Then the context reports no error, at creation or at the dispatch
//   And every output element holds exactly what was uploaded: the fourth lane of a
//     three-lane texel is never seen, and the second row of each texture is found
TEST_F(ComputeTest, ArraysThatLiveInTexturesAreUploadedAndGatheredExactly) {
    // Given
    constexpr uint32_t kCount = 5000;
    const Type uvec3{Scalar::U32, 3}, ivec2{Scalar::I32, 2};
    std::vector<float> normals(kCount * 3);
    std::vector<uint32_t> tags(kCount * 3);
    for (uint32_t i = 0; i < kCount * 3; ++i) {
        normals[i] = std::sin(float(i) * 0.61f) * 100.0f;
        tags[i] = i * 2654435761u;
    }
    const int32_t cells[14] = {-1, 2, -3, 4, -5, 6, -7, 8, -9, 10, -11, 12, -13, 14};
    const float weights[9] = {0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f, 8.5f};
    Kernel k;
    k.name = "lookup";
    k.gather = {{"normals", vec3}, {"tags", uvec3}, {"cells", ivec2}, {"weights", f32}};
    k.out = {{"n", vec3}, {"t", uvec3}, {"c", ivec2}, {"w", f32}};
    k.body = "int j = size_normals() - 1 - gid;\n"
             "s.n = load_normals(j);\n"
             "s.t = load_tags(j);\n"
             "s.c = load_cells(gid % size_cells());\n"
             "s.w = load_weights(gid % size_weights());";
    const Program program{{&k}};
    glcb::Device dev;
    std::string why;
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program), &why);
    ASSERT_NE(pipeline, 0u) << why;

    // When
    const glcb::ArrayId aNormals = dev.createArray(vec3, kCount, normals.data(), Home::Texture);
    const glcb::ArrayId aTags = dev.createArray(uvec3, kCount, tags.data(), Home::Texture);
    const glcb::ArrayId aCells = dev.createArray(ivec2, 7, cells, Home::Texture);
    const glcb::ArrayId aWeights = dev.createArray(f32, 9, weights, Home::Texture);
    const GLenum created = glGetError();
    const glcb::ArrayId n = dev.createArray(vec3, kCount), t = dev.createArray(uvec3, kCount);
    const glcb::ArrayId c = dev.createArray(ivec2, kCount), w = dev.createArray(f32, kCount);
    const glcb::BindGroupId group = dev.createBindGroup(
        pipeline, {}, {{"n", n}, {"t", t}, {"c", c}, {"w", w}},
        {{"normals", aNormals}, {"tags", aTags}, {"cells", aCells}, {"weights", aWeights}}, &why);
    ASSERT_NE(group, 0u) << why;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(kCount, 1);
    dev.submit(computePass(), cb);
    const GLenum dispatched = glGetError();

    // Then
    EXPECT_EQ(created, GLenum(GL_NO_ERROR));
    EXPECT_EQ(dispatched, GLenum(GL_NO_ERROR));
    const std::vector<float> gotN = read<float>(dev, n), gotW = read<float>(dev, w);
    const std::vector<uint32_t> gotT = read<uint32_t>(dev, t);
    const std::vector<int32_t> gotC = read<int32_t>(dev, c);
    size_t wrong = 0;
    for (uint32_t i = 0; i < kCount; ++i) {
        const uint32_t j = kCount - 1 - i;
        for (uint32_t lane = 0; lane < 3; ++lane) {
            if (gotN[i * 3 + lane] != normals[j * 3 + lane]) ++wrong;
            if (gotT[i * 3 + lane] != tags[j * 3 + lane]) ++wrong;
        }
        if (gotC[i * 2] != cells[(i % 7) * 2] || gotC[i * 2 + 1] != cells[(i % 7) * 2 + 1]) ++wrong;
        if (gotW[i] != weights[i % 9]) ++wrong;
    }
    EXPECT_EQ(wrong, 0u);
}

namespace {

// x <- x * 3 + step + gid + salt: a different result for every order and number of steps.
Kernel stir() {
    Kernel k;
    k.name = "stir";
    k.in = {{"x", u32}};
    k.out = {{"x", u32}};
    k.params = {{"salt", u32}};
    k.body = "s.x = s.x * 3u + uint(iter) + uint(gid) + P.salt;";
    return k;
}
struct Salt {
    uint32_t salt, pad[3];
};
// What `steps` steps of stir leave in element i that started as x.
uint32_t stirred(uint32_t x, uint32_t i, uint32_t steps, uint32_t salt) {
    for (uint32_t s = 0; s < steps; ++s) x = x * 3u + s + i + salt;
    return x;
}

}  // namespace

// Scenario: a repeat over textures is its steps one after another, each seeing its number
//   Given 5000 uint in an array that lives in a texture, a second array to step into,
//     and two bind groups that carry the first to the second and back
//   When a repeat of 5 steps through the two groups is submitted as one command
//   Then the context reports no error
//   And the second array holds what 5 steps on the CPU give, exactly: the odd steps end there
//   And the first holds what 4 steps give
TEST_F(ComputeTest, ARepeatOverTexturesIsItsStepsOneAfterAnother) {
    // Given
    constexpr uint32_t kCount = 5000, kSalt = 17;
    const Kernel k = stir();
    const Program program{{&k}};
    glcb::Device dev;
    std::string why;
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{}, &why);
    ASSERT_NE(pipeline, 0u) << why;
    std::vector<uint32_t> x(kCount);
    for (uint32_t i = 0; i < kCount; ++i) x[i] = i * 2654435761u + 1u;
    const glcb::ArrayId a = dev.createArray(u32, kCount, x.data(), Home::Texture);
    const glcb::ArrayId b = dev.createArray(u32, kCount, nullptr, Home::Texture);
    const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"x", a}}, {{"x", b}}, {}, &why);
    const glcb::BindGroupId back = dev.createBindGroup(pipeline, {{"x", b}}, {{"x", a}}, {}, &why);
    ASSERT_NE(there, 0u) << why;
    ASSERT_NE(back, 0u) << why;

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.repeat(5, {there, back}, kCount, 1, Salt{kSalt, {}});
    dev.submit(computePass(), cb);
    const GLenum repeated = glGetError();

    // Then
    EXPECT_EQ(repeated, GLenum(GL_NO_ERROR));
    const std::vector<uint32_t> gotA = texels<uint32_t>(dev, a, kCount, GL_RGBA_INTEGER, GL_UNSIGNED_INT);
    const std::vector<uint32_t> gotB = texels<uint32_t>(dev, b, kCount, GL_RGBA_INTEGER, GL_UNSIGNED_INT);
    size_t wrongA = 0, wrongB = 0;
    for (uint32_t i = 0; i < kCount; ++i) {
        if (gotA[i * 4] != stirred(x[i], i, 4, kSalt)) ++wrongA;
        if (gotB[i * 4] != stirred(x[i], i, 5, kSalt)) ++wrongB;
    }
    EXPECT_EQ(wrongA, 0u);
    EXPECT_EQ(wrongB, 0u);
}

// Scenario: a repeat over buffers is its steps one after another, each seeing its number
//   Given 1000 uint in an array that lives in a buffer, a second array to step into,
//     and two bind groups that carry the first to the second and back
//   When a repeat of 6 steps through the two groups is submitted, and then a single step through the first
//   Then the context reports no error
//   And the first array holds what 6 steps on the CPU give, exactly: the even steps end there
//   And the second holds the first's elements stepped once more as step 0
TEST_F(ComputeTest, ARepeatOverBuffersIsItsStepsOneAfterAnother) {
    // Given
    constexpr uint32_t kCount = 1000, kSalt = 5;
    const Kernel k = stir();
    const Program program{{&k}};
    glcb::Device dev;
    std::string why;
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program), &why);
    ASSERT_NE(pipeline, 0u) << why;
    std::vector<uint32_t> x(kCount);
    for (uint32_t i = 0; i < kCount; ++i) x[i] = i * 40503u + 7u;
    const glcb::ArrayId a = dev.createArray(u32, kCount, x.data());
    const glcb::ArrayId b = dev.createArray(u32, kCount);
    const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"x", a}}, {{"x", b}}, {}, &why);
    const glcb::BindGroupId back = dev.createBindGroup(pipeline, {{"x", b}}, {{"x", a}}, {}, &why);
    ASSERT_NE(there, 0u) << why;
    ASSERT_NE(back, 0u) << why;

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.repeat(6, {there, back}, kCount, 1, Salt{kSalt, {}});
    cb.repeat(1, {there}, kCount, 1, Salt{kSalt, {}});
    dev.submit(computePass(), cb);
    const GLenum repeated = glGetError();

    // Then
    EXPECT_EQ(repeated, GLenum(GL_NO_ERROR));
    const std::vector<uint32_t> gotA = read<uint32_t>(dev, a);
    const std::vector<uint32_t> gotB = read<uint32_t>(dev, b);
    ASSERT_EQ(gotA.size(), size_t(kCount));
    ASSERT_EQ(gotB.size(), size_t(kCount));
    size_t wrongA = 0, wrongB = 0;
    for (uint32_t i = 0; i < kCount; ++i) {
        const uint32_t six = stirred(x[i], i, 6, kSalt);
        if (gotA[i] != six) ++wrongA;
        if (gotB[i] != stirred(six, i, 1, kSalt)) ++wrongB;
    }
    EXPECT_EQ(wrongA, 0u);
    EXPECT_EQ(wrongB, 0u);
}

namespace {

// Whether the driver compiles a vertex shader that declares `declaration` before an empty main.
bool compiles(const std::string& declaration) {
    const std::string source = "#version 300 es\n" + declaration + "\nvoid main() { gl_Position = vec4(0.0); }\n";
    const char* text = source.c_str();
    const GLuint shader = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(shader, 1, &text, nullptr);
    glCompileShader(shader);
    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    glDeleteShader(shader);
    return ok == GL_TRUE;
}

}  // namespace

// Scenario: every name the planner refuses is one the driver would not compile
//   Given the planner's table of the words GLSL keeps, and one name for each of its other rules:
//     the three kept prefixes, two underscores in a row, and a name that starts with a digit
//   When a shader that declares a struct with a member of each name is compiled, and
//     functions spelled like those of a kernel and a gather with a leading underscore
//     and a function that reads a parameter called P through the macro P of a kernel's body
//   Then the driver refuses every one of them: the planner refuses nothing that would have worked
//   And it compiles the same shader with the member called flatten, the function k0_flat,
//     and the parameter read under another name
TEST_F(ComputeTest, EveryNameThePlannerRefusesIsOneTheDriverWouldNotCompile) {
    // Given
    std::vector<std::string> members;
    for (const char* word : glcb::kernel::kReservedWords) members.emplace_back(word);
    for (const char* other : {"gl_x", "webgl_x", "_webgl_x", "a__b", "2x"}) members.emplace_back(other);
    const auto member = [](const std::string& name) { return "struct State { float " + name + "; };"; };

    // When
    std::vector<std::string> compiled;
    for (const std::string& name : members)
        if (compiles(member(name))) compiled.push_back(name);
    const bool kernelName = compiles("void k0__tail() {}"), gatherName = compiles("int size__far() { return 0; }");
    const auto body = [](const std::string& name) {
        return "struct P0 { float " + name + "; };\nuniform P0 D;\n#define P D\nfloat k0() { return P." + name + "; }";
    };
    const bool calledP = compiles(body("P"));
    const bool control = compiles(member("flatten")), prefixed = compiles("void k0_flat() {}"), calledDt = compiles(body("dt"));

    // Then
    EXPECT_TRUE(compiled.empty()) << "the driver takes: " << ::testing::PrintToString(compiled);
    EXPECT_FALSE(kernelName);
    EXPECT_FALSE(gatherName);
    EXPECT_FALSE(calledP);
    EXPECT_TRUE(control);
    EXPECT_TRUE(prefixed);
    EXPECT_TRUE(calledDt);
}

// Scenario: the names the planner lets through next to its rules build on the driver
//   Given a kernel called flat that gathers an array called sample and takes a parameter,
//     fused with a kernel called 2x, over arrays, a temporary and parameters called
//     flatten, _a, a_, gl, main and texture
//   When a compute pipeline is asked for, over buffers and over textures
//   Then both are built and the context reports no error
TEST_F(ComputeTest, TheNamesThePlannerLetsThroughBuildOnTheDriver) {
    // Given
    Kernel flat;
    flat.name = "flat";
    flat.in = {{"flatten", u32}, {"_a", u32}};
    flat.gather = {{"sample", u32}, {"a_", u32}};
    flat.out = {{"a_", u32}, {"gl", u32}};
    flat.temps = {{"main", u32}};
    flat.params = {{"texture", u32}};
    flat.body = "s.main = load_sample(gid) + load_a_(gid) + P.texture;\ns.a_ = s.flatten + s.main;\ns.gl = s._a;";
    Kernel digits;
    digits.name = "2x";
    digits.out = {{"gl", u32}};
    digits.body = "s.gl *= 2u;";
    const Program program{{&flat, &digits}};
    glcb::Device dev;
    std::string overBuffers, overTextures;

    // When
    const glcb::ComputePipelineId a = dev.createComputePipeline(program, buffers(program), &overBuffers);
    const glcb::ComputePipelineId b = dev.createComputePipeline(program, Layout{}, &overTextures);
    const GLenum built = glGetError();

    // Then
    EXPECT_NE(a, 0u) << overBuffers;
    EXPECT_NE(b, 0u) << overTextures;
    EXPECT_EQ(built, GLenum(GL_NO_ERROR));
}
