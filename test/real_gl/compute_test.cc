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

namespace {

// A texture of `width` x `rows` texels in `internal` format, filled from `texels` if given.
GLuint texture(GLenum internal, GLenum format, GLenum type, uint32_t width, uint32_t rows, const void* texels) {
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexStorage2D(GL_TEXTURE_2D, 1, internal, GLsizei(width), GLsizei(rows));
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    if (texels) glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, GLsizei(width), GLsizei(rows), format, type, texels);
    return t;
}

// A uniform buffer holding `bytes`, bound to `slot`.
GLuint block(uint32_t slot, const void* bytes, size_t size) {
    GLuint b = 0;
    glGenBuffers(1, &b);
    glBindBuffer(GL_UNIFORM_BUFFER, b);
    glBufferData(GL_UNIFORM_BUFFER, GLsizeiptr(size), bytes, GL_STATIC_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, slot, b);
    return b;
}

// A framebuffer that draws into `targets`, one colour attachment each.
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

// Four numbers per texel of colour attachment `j` of the bound framebuffer.
template <class T>
std::vector<T> texels(size_t j, GLenum format, GLenum type, uint32_t width, uint32_t rows) {
    std::vector<T> out(size_t(width) * rows * 4);
    glReadBuffer(GLenum(GL_COLOR_ATTACHMENT0 + j));
    glReadPixels(0, 0, GLsizei(width), GLsizei(rows), format, type, out.data());
    return out;
}

}  // namespace

// Scenario: a grid program runs every element once, in a framebuffer, on integers
//   Given a kernel that reads a uint and an ivec2 array, gathers a table and writes
//     a uint, an ivec2 and a uvec3 array, planned with its arrays in textures
//   And 1000 elements folded into rows of 64, so the last row has 24 texels to spare
//   And the arrays' textures, a framebuffer over the three outputs cleared to a mark,
//     and the two blocks: the launch with its row length, and the table's shape
//   When the planned program draws its triangle over the framebuffer
//   Then the context reports no error and the framebuffer was complete
//   And texel i of each output holds what the CPU computes for element i, exactly
//   And the 24 texels past the count still hold the mark: their fragments were discarded
TEST_F(ComputeTest, AGridProgramRunsEveryElementOnceOnIntegers) {
    // Given
    constexpr uint32_t kCount = 1000, kWidth = 64, kRows = 16, kTexels = kWidth * kRows, kMark = 0xDEADu;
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
    glcb::Device dev;
    const glcb::kernel::Plan plan = glcb::kernel::plan({{&k}}, {}, dev.profile());
    ASSERT_EQ(plan.backend, glcb::kernel::Backend::Grid) << plan.why;
    std::string why;
    const GLuint program = dev.program(plan.desc, &why);
    ASSERT_NE(program, 0u) << why;

    std::vector<uint32_t> h(kTexels), table(kCount);
    std::vector<int32_t> v(kTexels * 2);
    for (uint32_t i = 0; i < kTexels; ++i) {
        h[i] = i * 2654435761u;
        v[i * 2] = int32_t(i) * 7 - 3000;
        v[i * 2 + 1] = -int32_t(i * i);
    }
    for (uint32_t i = 0; i < kCount; ++i) table[i] = i * 40503u + 11u;
    const glcb::kernel::Fold fold = glcb::kernel::fold(kCount, dev.caps().textureSize);
    std::vector<uint32_t> folded(size_t(fold.width) * fold.rows);
    std::copy(table.begin(), table.end(), folded.begin());
    const GLuint tTable = texture(GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, fold.width, fold.rows, folded.data());
    const GLuint tH = texture(GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, kWidth, kRows, h.data());
    const GLuint tV = texture(GL_RG32I, GL_RG_INTEGER, GL_INT, kWidth, kRows, v.data());
    // GLES 3.0 draws into no three-channel integer format: a uvec3 array takes RGBA texels.
    const GLuint outH = texture(GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, kWidth, kRows, nullptr);
    const GLuint outSum = texture(GL_RG32I, GL_RG_INTEGER, GL_INT, kWidth, kRows, nullptr);
    const GLuint outTag = texture(GL_RGBA32UI, GL_RGBA_INTEGER, GL_UNSIGNED_INT, kWidth, kRows, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);

    struct Salt {
        uint32_t salt, pad[3];
    };
    std::vector<uint8_t> params;
    glcb::kernel::beginBlock(params, {int32_t(kCount), 0, int32_t(kWidth), 0});
    const Salt salt{99u, {}};
    glcb::kernel::appendParams(params, &salt, sizeof salt);
    ASSERT_EQ(params.size(), plan.blockBytes);
    const glcb::kernel::Shape shape = glcb::kernel::shape(fold, kCount);
    const GLuint bParams = block(glcb::kernel::kParamsSlot, params.data(), params.size());
    const GLuint bShape = block(glcb::kernel::kShapeSlot, &shape, sizeof shape);
    const GLuint fbo = framebuffer({outH, outSum, outTag});
    const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    const GLuint markU[4] = {kMark, kMark, kMark, kMark};
    const GLint markI[4] = {-7, -7, -7, -7};
    glClearBufferuiv(GL_COLOR, 0, markU);
    glClearBufferiv(GL_COLOR, 1, markI);
    glClearBufferuiv(GL_COLOR, 2, markU);

    // When: gather 0 is on unit 0, the inputs on the units after it
    glUseProgram(program);
    const GLuint units[3] = {tTable, tH, tV};
    for (GLuint u = 0; u < 3; ++u) {
        glActiveTexture(GL_TEXTURE0 + u);
        glBindTexture(GL_TEXTURE_2D, units[u]);
    }
    glViewport(0, 0, kWidth, kRows);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDisable(GL_SCISSOR_TEST);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    const GLenum drawn = glGetError();

    // Then
    EXPECT_EQ(status, GLenum(GL_FRAMEBUFFER_COMPLETE));
    EXPECT_EQ(drawn, GLenum(GL_NO_ERROR));
    const std::vector<uint32_t> gotH = texels<uint32_t>(0, GL_RGBA_INTEGER, GL_UNSIGNED_INT, kWidth, kRows);
    const std::vector<int32_t> gotSum = texels<int32_t>(1, GL_RGBA_INTEGER, GL_INT, kWidth, kRows);
    const std::vector<uint32_t> gotTag = texels<uint32_t>(2, GL_RGBA_INTEGER, GL_UNSIGNED_INT, kWidth, kRows);
    size_t wrong = 0, kept = 0;
    for (uint32_t i = 0; i < kCount; ++i) {
        const uint32_t wantH = h[i] * 3u + table[kCount - 1 - i] + 99u;
        if (gotH[i * 4] != wantH) ++wrong;
        if (gotSum[i * 4] != v[i * 2] + int32_t(i) || gotSum[i * 4 + 1] != v[i * 2 + 1] - int32_t(i)) ++wrong;
        if (gotTag[i * 4] != i || gotTag[i * 4 + 1] != wantH || gotTag[i * 4 + 2] != 7u) ++wrong;
    }
    for (uint32_t i = kCount; i < kTexels; ++i)
        if (gotH[i * 4] == kMark && gotSum[i * 4] == -7 && gotSum[i * 4 + 1] == -7 && gotTag[i * 4] == kMark) ++kept;
    EXPECT_EQ(wrong, 0u);
    EXPECT_EQ(kept, size_t(kTexels - kCount));

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    const GLuint made[] = {tTable, tH, tV, outH, outSum, outTag};
    glDeleteTextures(6, made);
    const GLuint blocks[] = {bParams, bShape};
    glDeleteBuffers(2, blocks);
}

// Scenario: the fused N-body step runs in a framebuffer like on the CPU, step after step
//   Given 300 bodies folded into rows of 32, their pos and vel in float textures, and a second pair to step into
//   And gravity, kick and move fused into one grid program that gathers the pos it reads
//   And a device that turned EXT_color_buffer_float on
//   When two steps are drawn, the second reading what the first wrote
//   Then the context reports no error
//   And every pos and vel is where two steps on the CPU put it, to a relative 1e-4
TEST_F(ComputeTest, TheFusedNBodyStepRunsInAFramebufferStepAfterStep) {
    // Given
    constexpr uint32_t kCount = 300, kWidth = 32, kRows = 10, kTexels = kWidth * kRows;
    constexpr int kSteps = 2;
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
    const glcb::kernel::Plan plan = glcb::kernel::plan(fused, {}, dev.profile());
    ASSERT_EQ(plan.backend, glcb::kernel::Backend::Grid) << plan.why;
    std::string why;
    const GLuint program = dev.program(plan.desc, &why);
    ASSERT_NE(program, 0u) << why;

    std::vector<float> pos(kTexels * 4, 0.0f), vel(kTexels * 4, 0.0f);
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
    // The pos texture is the gathered one as well: rows of 32 is how its 300 bodies are folded here.
    GLuint tPos[2], tVel[2], fbo[2];
    for (int k = 0; k < 2; ++k) {
        tPos[k] = texture(GL_RGBA32F, GL_RGBA, GL_FLOAT, kWidth, kRows, k == 0 ? pos.data() : nullptr);
        tVel[k] = texture(GL_RGBA32F, GL_RGBA, GL_FLOAT, kWidth, kRows, k == 0 ? vel.data() : nullptr);
    }
    glBindTexture(GL_TEXTURE_2D, 0);
    // The program writes vel, then pos (plan.arrays.out); step k draws into the pair it does not read.
    ASSERT_EQ(plan.arrays.out[0].name, "vel");
    for (int k = 0; k < 2; ++k) fbo[k] = framebuffer({tVel[1 - k], tPos[1 - k]});
    const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    struct One {
        float value, pad[3];
    };
    std::vector<uint8_t> params;
    glcb::kernel::beginBlock(params, {int32_t(kCount), 0, int32_t(kWidth), 0});
    for (const float value : {soft2, dt, dt}) {
        const One one{value, {}};
        glcb::kernel::appendParams(params, &one, sizeof one);
    }
    ASSERT_EQ(params.size(), plan.blockBytes);
    glcb::kernel::Shape shape;
    shape.mask = int32_t(kWidth - 1);
    shape.count = int32_t(kCount);
    shape.shift = 5;
    const GLuint bParams = block(glcb::kernel::kParamsSlot, params.data(), params.size());
    const GLuint bShape = block(glcb::kernel::kShapeSlot, &shape, sizeof shape);

    // When: unit 0 is the gather, then pos and vel (plan.arrays.in)
    ASSERT_EQ(plan.arrays.in[0].name, "pos");
    glUseProgram(program);
    glViewport(0, 0, kWidth, kRows);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDisable(GL_SCISSOR_TEST);
    for (int step = 0; step < kSteps; ++step) {
        const int k = step % 2;
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[k]);
        const GLuint units[3] = {tPos[k], tPos[k], tVel[k]};
        for (GLuint u = 0; u < 3; ++u) {
            glActiveTexture(GL_TEXTURE0 + u);
            glBindTexture(GL_TEXTURE_2D, units[u]);
        }
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
    const GLenum drawn = glGetError();

    // Then
    EXPECT_EQ(status, GLenum(GL_FRAMEBUFFER_COMPLETE));
    EXPECT_EQ(drawn, GLenum(GL_NO_ERROR));
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[(kSteps - 1) % 2]);
    const std::vector<float> gotVel = texels<float>(0, GL_RGBA, GL_FLOAT, kWidth, kRows);
    const std::vector<float> gotPos = texels<float>(1, GL_RGBA, GL_FLOAT, kWidth, kRows);
    size_t wrong = 0, moved = 0;
    for (size_t i = 0; i < size_t(kCount) * 4; ++i) {
        if (std::abs(gotPos[i] - wantPos[i]) > 1e-4f * std::max(1.0f, std::abs(wantPos[i]))) ++wrong;
        if (std::abs(gotVel[i] - wantVel[i]) > 1e-4f * std::max(1.0f, std::abs(wantVel[i]))) ++wrong;
        if (std::abs(wantPos[i] - pos[i]) > 1e-4f) ++moved;
    }
    EXPECT_EQ(wrong, 0u);
    EXPECT_GT(moved, size_t(kCount));

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(2, fbo);
    glDeleteTextures(2, tPos);
    glDeleteTextures(2, tVel);
    const GLuint blocks[] = {bParams, bShape};
    glDeleteBuffers(2, blocks);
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
