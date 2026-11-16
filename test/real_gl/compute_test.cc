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

}  // namespace
