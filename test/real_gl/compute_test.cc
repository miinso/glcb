// Feature: compute pipelines on a real GLES 3.0 driver with WebGL2's rules on.
// The mock can say which calls a dispatch makes; only a driver can say that
// they are legal and that the arrays end up holding the right numbers.
#include "test/real_gl/headless.h"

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

    // Then: four steps end in the arrays the first group reads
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
//   And when the device is told its view is stale and the dispatch is submitted again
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
    glBindBuffer(GL_ARRAY_BUFFER, dev.buffer(id));
    dev.invalidate();
    dev.submit(computePass(), cb);
    const GLenum told = glGetError();

    // Then
    EXPECT_EQ(stale, GLenum(GL_INVALID_OPERATION));
    EXPECT_EQ(untouched, sevens);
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
