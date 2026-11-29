// Feature: the library on a real GLES 3.0 driver, under WebGL validation.
// The mock shows what the device sends; this shows that a real WebGL-rules
// context accepts it and produces the right bytes and pixels.
#include "test/real_gl/headless.h"

#include "glcb/angle.h"
#include "glcb/glcb.h"
#include "glcb/kernel.h"
#include "glcb/shader.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

using ::testing::ElementsAreArray;
using ::testing::HasSubstr;

struct Sim {
    float delta[4];
};
struct Frame {
    float offsetScale[4];
    float color[4];
};

const float kQuad[12] = {-1, -1.25f, 0, 1, -1.25f, 0, 1, 0.75f, 0, -1, 0.75f, 0};
const float kQuadMovedUp[12] = {-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0};  // + 2 x (0, 0.125, 0)

// The compute program: one snippet run twice, fused into one vertex shader.
glcb::ProgramDesc moveTwice() {
    static const glcb::shader::Snippet move{"move", "s.pos += sim.delta.xyz;"};
    glcb::shader::Chain chain;
    chain.state = {{"vec3", "pos"}};
    chain.stages = {&move, &move};
    chain.uniforms = "uniform Sim { vec4 delta; } sim;";
    glcb::ProgramDesc desc = glcb::feedbackProgram(chain);
    desc.blocks = {{"Sim", 1}};
    return desc;
}

glcb::ProgramDesc flatColour() {
    glcb::ProgramDesc desc;
    desc.vertex =
        "#version 300 es\n"
        "layout(location = 0) in vec3 a_pos;\n"
        "uniform Frame { vec4 os; vec4 color; };\n"
        "void main() { gl_Position = vec4(a_pos.xy * os.z + os.xy, a_pos.z, 1.0); }\n";
    desc.fragment =
        "#version 300 es\n"
        "precision highp float;\n"
        "uniform Frame { vec4 os; vec4 color; };\n"
        "out vec4 o;\n"
        "void main() { o = color; }\n";
    desc.blocks = {{"Frame", 0}};
    return desc;
}

// A program that shows one texture on the left half of a 64-pixel-wide
// target and another on the right, with its samplers on units 1 and 2.
glcb::ProgramDesc twoTextures() {
    glcb::ProgramDesc desc;
    desc.vertex =
        "#version 300 es\n"
        "layout(location = 0) in vec3 a_pos;\n"
        "void main() { gl_Position = vec4(a_pos, 1.0); }\n";
    desc.fragment =
        "#version 300 es\n"
        "precision highp float;\n"
        "uniform sampler2D u_left;\n"
        "uniform sampler2D u_right;\n"
        "out vec4 o;\n"
        "void main() { o = gl_FragCoord.x < 32.0 ? texture(u_left, vec2(0.5)) : texture(u_right, vec2(0.5)); }\n";
    desc.samplers = {{"u_left", 1}, {"u_right", 2}};
    return desc;
}

// A `width` x 1 RGBA8 texture of one colour. `minFilter` 0 keeps the default,
// which needs mipmaps this texture does not have once it is wider than 1.
GLuint makeTexture(GLsizei width, const std::array<uint8_t, 4>& rgba, GLint minFilter) {
    std::vector<uint8_t> texels;
    for (GLsizei i = 0; i < width; ++i) texels.insert(texels.end(), rgba.begin(), rgba.end());
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels.data());
    if (minFilter) glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, minFilter);
    glBindTexture(GL_TEXTURE_2D, 0);
    return t;
}

GLuint makeBuffer(GLenum target, const void* data, GLsizeiptr bytes) {
    GLuint b = 0;
    glGenBuffers(1, &b);
    glBindBuffer(target, b);
    glBufferData(target, bytes, data, GL_DYNAMIC_COPY);
    glBindBuffer(target, 0);  // WebGL: a feedback target may not stay bound anywhere else
    return b;
}

// A vertex array reading vec3 positions from `positions`, indexed by `indices` (0 = none).
GLuint makeVertexArray(GLuint positions, GLuint indices) {
    GLuint vao = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, positions);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    if (indices) glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indices);
    glBindVertexArray(0);
    return vao;
}

// A vertex array reading one float attribute per buffer: attribute i has `lanes[i]` lanes.
GLuint makeFloatArrays(const std::vector<GLuint>& buffers, const std::vector<GLint>& lanes) {
    GLuint vao = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    for (size_t i = 0; i < buffers.size(); ++i) {
        glBindBuffer(GL_ARRAY_BUFFER, buffers[i]);
        glEnableVertexAttribArray(GLuint(i));
        glVertexAttribPointer(GLuint(i), lanes[i], GL_FLOAT, GL_FALSE, 0, nullptr);
    }
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);
    return vao;
}

// A capture pipeline for a planned kernel; 0 with the reason in `error` if it does not build.
glcb::PipelineId kernelPipeline(glcb::Device& dev, const glcb::kernel::Plan& plan, std::string* error) {
    glcb::Pipeline p;
    p.program = dev.program(plan.desc, error);
    p.topology = GL_POINTS;
    p.depthTest = false;
    return p.program ? dev.createPipeline(p) : 0;
}

std::vector<float> readFloats(GLuint buffer, size_t count) {
    std::vector<float> out(count);
    glBindBuffer(GL_ARRAY_BUFFER, buffer);
    const void* p = glMapBufferRange(GL_ARRAY_BUFFER, 0, GLsizeiptr(count * sizeof(float)), GL_MAP_READ_BIT);
    if (p) std::memcpy(out.data(), p, count * sizeof(float));
    glUnmapBuffer(GL_ARRAY_BUFFER);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    return out;
}

std::vector<int> pixel(int x, int y) {
    unsigned char rgba[4] = {0, 0, 0, 0};
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    return {rgba[0], rgba[1], rgba[2], rgba[3]};
}

class WebGlCompatTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() { context = std::make_unique<realgl::Headless>(/*webglCompatible=*/true, 64, 64); }
    static void TearDownTestSuite() { context.reset(); }

    void SetUp() override {
        ASSERT_TRUE(context->ok()) << context->error();
        while (glGetError() != GL_NO_ERROR) {}
    }
    void TearDown() override { EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR)) << "a GL error was left behind"; }

    glcb::PipelineId computePipeline(glcb::Device& dev) {
        glcb::Pipeline p;
        p.program = dev.program(moveTwice());
        p.topology = GL_POINTS;
        p.depthTest = false;
        return dev.createPipeline(p);
    }
    glcb::PassDesc computePass() {
        glcb::PassDesc d;
        d.raster = false;
        return d;
    }

    // Submits empty compute passes until `slot` has delivered `sequence`
    // reads. Returns how many submits that took, or -1 if it never happened.
    int submitsUntilDelivered(glcb::Device& dev, uint32_t slot, uint64_t sequence) {
        const glcb::CommandBuffer nothing(dev.caps().uboAlign);
        for (int n = 1; n <= 500; ++n) {
            dev.submit(computePass(), nothing);
            if (dev.readback(slot).sequence >= sequence) return n;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return -1;
    }

    static std::unique_ptr<realgl::Headless> context;
};
std::unique_ptr<realgl::Headless> WebGlCompatTest::context;

// Scenario: the context is what WebGL2 runs on
//   Given a headless ANGLE context created with WebGL compatibility
//   When its version and that extension are asked for
//   Then it reports OpenGL ES 3.0 and has GL_ANGLE_webgl_compatibility enabled
TEST_F(WebGlCompatTest, ContextIsEs30WithWebGlValidation) {
    // Given / When / Then
    EXPECT_THAT(reinterpret_cast<const char*>(glGetString(GL_VERSION)), HasSubstr("OpenGL ES 3.0"));
    EXPECT_TRUE(glcb::angle::has("GL_ANGLE_webgl_compatibility"));
}

// Scenario: an assembled chain compiles and links on a real compiler
//   Given the fused two-stage chain program with its uniform block on slot 1
//   When the device builds it
//   Then a program object exists, with no error text and no GL error
TEST_F(WebGlCompatTest, ChainProgramLinks) {
    // Given
    glcb::Device dev;
    std::string error;

    // When
    const GLuint program = dev.program(moveTwice(), &error);

    // Then
    EXPECT_NE(program, 0u) << error;
    EXPECT_TRUE(error.empty()) << error;
    EXPECT_EQ(glIsProgram(program), GL_TRUE);
}

// Scenario: a shader the real compiler rejects
//   Given a vertex shader that is not GLSL
//   When the device builds it
//   Then the result is 0 and the error carries the compiler's vertex log
TEST_F(WebGlCompatTest, BrokenShaderReportsTheCompilerLog) {
    // Given
    glcb::Device dev;
    glcb::ProgramDesc desc = moveTwice();
    desc.vertex = "#version 300 es\nthis is not glsl\n";
    std::string error;

    // When
    const GLuint program = dev.program(desc, &error);

    // Then
    EXPECT_EQ(program, 0u);
    EXPECT_THAT(error, HasSubstr("vertex: "));
    EXPECT_GT(error.size(), sizeof("vertex: \n"));
}

// Scenario: CPU data is stepped on the GPU and comes back right
//   Given buffer A, an empty buffer B and a vertex array reading A
//   When one stream uploads a quad into A and captures the chain's output into B
//   Then the context reports no error
//   And B holds the quad moved up by twice the uniform delta
TEST_F(WebGlCompatTest, UploadThenCaptureProducesTheChainResult) {
    // Given
    glcb::Device dev;
    const GLuint a = makeBuffer(GL_ARRAY_BUFFER, nullptr, sizeof kQuad);
    const GLuint b = makeBuffer(GL_ARRAY_BUFFER, nullptr, sizeof kQuad);
    const GLuint readsA = makeVertexArray(a, 0);
    const glcb::PipelineId integrate = computePipeline(dev);

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{b, 0, 0}};
    cb.updateBuffer(a, 0, kQuad, sizeof kQuad);
    cb.beginTransformFeedback(integrate, out, 1);
    cb.setUniforms(1, Sim{{0, 0.125f, 0, 0}});
    cb.setVertexArray(readsA);
    cb.draw(4);
    cb.endTransformFeedback();
    dev.submit(computePass(), cb);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    EXPECT_THAT(readFloats(b, 12), ElementsAreArray(kQuadMovedUp));
}

// Scenario: a chain over integers runs on a real compiler and matches the CPU bit for bit
//   (an integer vertex output that is not flat does not compile)
//   Given 65536 unsigned seeds and a chain that hashes each one and turns the hash into a float
//   When the chain is captured into a buffer of hashes and a buffer of floats
//   Then the program built, and the context reports no error
//   And both buffers hold exactly what the same hash gives on the CPU
TEST_F(WebGlCompatTest, IntegerChainMatchesTheCpuBitForBit) {
    // Given
    static const glcb::shader::Snippet pcg{
        "pcg", "s.h = s.h * 747796405u + 2891336453u;"
               " uint w = ((s.h >> ((s.h >> 28u) + 4u)) ^ s.h) * 277803737u;"
               " s.h = (w >> 22u) ^ w;"
               " s.x = float(s.h >> 8u) * (1.0 / 16777216.0);"};
    glcb::shader::Chain chain;
    chain.state = {{"uint", "h"}, {"float", "x"}};
    chain.stages = {&pcg};
    constexpr uint32_t kCount = 65536;
    std::vector<uint32_t> seeds(kCount), wantHash(kCount);
    std::vector<float> zeros(kCount, 0.0f), wantFloat(kCount);
    for (uint32_t i = 0; i < kCount; ++i) {
        seeds[i] = i * 2654435761u + 12345u;
        const uint32_t state = seeds[i] * 747796405u + 2891336453u;
        const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        wantHash[i] = (word >> 22u) ^ word;
        wantFloat[i] = float(wantHash[i] >> 8u) * (1.0f / 16777216.0f);
    }
    const GLsizeiptr bytes = GLsizeiptr(kCount * 4);
    const GLuint inHash = makeBuffer(GL_ARRAY_BUFFER, seeds.data(), bytes);
    const GLuint inFloat = makeBuffer(GL_ARRAY_BUFFER, zeros.data(), bytes);
    const GLuint outHash = makeBuffer(GL_ARRAY_BUFFER, nullptr, bytes);
    const GLuint outFloat = makeBuffer(GL_ARRAY_BUFFER, nullptr, bytes);
    GLuint vao = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, inHash);
    glEnableVertexAttribArray(0);
    glVertexAttribIPointer(0, 1, GL_UNSIGNED_INT, 0, nullptr);
    glBindBuffer(GL_ARRAY_BUFFER, inFloat);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, 0, nullptr);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);
    glcb::Device dev;
    std::string error;
    glcb::Pipeline hash;
    hash.program = dev.program(glcb::feedbackProgram(chain), &error);
    hash.topology = GL_POINTS;
    hash.depthTest = false;
    ASSERT_NE(hash.program, 0u) << error;

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{outHash, 0, 0}, {outFloat, 0, 0}};
    cb.beginTransformFeedback(dev.createPipeline(hash), out, 2);
    cb.setVertexArray(vao);
    cb.draw(int32_t(kCount));
    cb.endTransformFeedback();
    dev.submit(computePass(), cb);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    const std::vector<float> gotBits = readFloats(outHash, kCount);
    std::vector<uint32_t> gotHash(kCount);
    std::memcpy(gotHash.data(), gotBits.data(), kCount * sizeof(uint32_t));
    EXPECT_EQ(gotHash, wantHash);
    const std::vector<float> gotFloat = readFloats(outFloat, kCount);
    EXPECT_EQ(std::memcmp(gotFloat.data(), wantFloat.data(), kCount * sizeof(float)), 0);
    EXPECT_GT(wantFloat[1], 0.0f);  // the reference is not all zeros
}

// Scenario: a planned kernel steps particles on the GPU as the CPU does
//   Given 1000 particles and a kernel that integrates vel and pos with parameters g, dt and damping
//   When the planned program is captured with the launch and the parameters in the block on slot 6
//   Then the program built, and the context reports no error
//   And the captured pos and vel are the CPU's step, to a relative 1e-6
TEST_F(WebGlCompatTest, PlannedKernelStepsParticlesLikeTheCpu) {
    // Given
    using glcb::kernel::Scalar;
    glcb::kernel::Kernel step;
    step.name = "step";
    step.in = step.out = {{"pos", {Scalar::F32, 4}}, {"vel", {Scalar::F32, 4}}};
    step.params = {{"g", {Scalar::F32, 3}}, {"dt", {Scalar::F32, 1}}, {"damping", {Scalar::F32, 1}}};
    step.body = "s.vel.xyz = (s.vel.xyz + P.g * P.dt) * P.damping;\ns.pos.xyz += s.vel.xyz * P.dt;";
    glcb::kernel::Layout buffers;
    buffers.in = buffers.out = {glcb::kernel::Home::Buffer, glcb::kernel::Home::Buffer};
    const glcb::kernel::Plan plan = glcb::kernel::plan({{&step}}, buffers);
    struct Block {
        int32_t launch[4];
        float g[3], dt, damping, pad[3];
    };
    const Block block{{1000, 0, 0, 0}, {0.0f, -9.8f, 0.5f}, 1.0f / 60, 0.999f, {}};
    ASSERT_EQ(sizeof(Block), 16u + plan.paramSizes[0]);
    constexpr size_t kCount = 1000;
    std::vector<float> pos(kCount * 4), vel(kCount * 4), wantPos(kCount * 4), wantVel(kCount * 4);
    for (size_t i = 0; i < kCount * 4; ++i) {
        pos[i] = 0.001f * float(i) - 1.5f;
        vel[i] = 0.37f * float(i % 17) - 2.0f;
    }
    for (size_t i = 0; i < kCount; ++i) {
        for (size_t c = 0; c < 3; ++c) {
            wantVel[i * 4 + c] = (vel[i * 4 + c] + block.g[c] * block.dt) * block.damping;
            wantPos[i * 4 + c] = pos[i * 4 + c] + wantVel[i * 4 + c] * block.dt;
        }
        wantVel[i * 4 + 3] = vel[i * 4 + 3];
        wantPos[i * 4 + 3] = pos[i * 4 + 3];
    }
    const GLsizeiptr bytes = GLsizeiptr(kCount * 4 * sizeof(float));
    const GLuint inPos = makeBuffer(GL_ARRAY_BUFFER, pos.data(), bytes);
    const GLuint inVel = makeBuffer(GL_ARRAY_BUFFER, vel.data(), bytes);
    const GLuint outPos = makeBuffer(GL_ARRAY_BUFFER, nullptr, bytes);
    const GLuint outVel = makeBuffer(GL_ARRAY_BUFFER, nullptr, bytes);
    const GLuint vao = makeFloatArrays({inPos, inVel}, {4, 4});
    glcb::Device dev;
    std::string error;
    const glcb::PipelineId pipeline = kernelPipeline(dev, plan, &error);
    ASSERT_EQ(error, "");

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{outPos, 0, 0}, {outVel, 0, 0}};
    cb.beginTransformFeedback(pipeline, out, 2);
    cb.setUniforms(glcb::kernel::kParamsSlot, block);
    cb.setVertexArray(vao);
    cb.draw(int32_t(kCount));
    cb.endTransformFeedback();
    dev.submit(computePass(), cb);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    const std::vector<float> gotPos = readFloats(outPos, kCount * 4), gotVel = readFloats(outVel, kCount * 4);
    size_t wrong = 0;
    for (size_t i = 0; i < kCount * 4; ++i) {
        if (std::abs(gotPos[i] - wantPos[i]) > 1e-6f * std::max(1.0f, std::abs(wantPos[i]))) ++wrong;
        if (std::abs(gotVel[i] - wantVel[i]) > 1e-6f * std::max(1.0f, std::abs(wantVel[i]))) ++wrong;
    }
    EXPECT_EQ(wrong, 0u);
    EXPECT_NE(wantVel[1], vel[1]);  // the step moved something
}

// Scenario: two kernels fused into one draw give what they give one after the other
//   (fusion is not bit-exact: the compiler rearranges arithmetic across the kernels)
//   Given 1000 particles, a kernel that accelerates vel and a kernel that moves pos by vel
//   When they run fused, as one capture
//   And when they run as two programs, the second reading what the first captured
//   Then the context reports no error
//   And both give the CPU's vel and pos, to a relative 1e-6
TEST_F(WebGlCompatTest, FusedKernelsMatchTheSameKernelsRunOneByOne) {
    // Given
    using glcb::kernel::Scalar;
    glcb::kernel::Kernel accelerate;
    accelerate.name = "accelerate";
    accelerate.in = accelerate.out = {{"vel", {Scalar::F32, 4}}};
    accelerate.params = {{"g", {Scalar::F32, 3}}, {"dt", {Scalar::F32, 1}}};
    accelerate.body = "s.vel.xyz += P.g * P.dt;";
    glcb::kernel::Kernel move;
    move.name = "move";
    move.in = {{"pos", {Scalar::F32, 4}}, {"vel", {Scalar::F32, 4}}};
    move.out = {{"pos", {Scalar::F32, 4}}};
    move.params = {{"dt", {Scalar::F32, 1}}};
    move.body = "s.pos.xyz += s.vel.xyz * P.dt;";
    glcb::kernel::Layout one, two;
    one.in = one.out = {glcb::kernel::Home::Buffer};
    two.in = two.out = {glcb::kernel::Home::Buffer, glcb::kernel::Home::Buffer};
    glcb::kernel::Layout twoInOneOut = two;
    twoInOneOut.out.pop_back();
    const glcb::kernel::Plan fused = glcb::kernel::plan({{&accelerate, &move}}, two);  // in: vel, pos  out: vel, pos
    const glcb::kernel::Plan first = glcb::kernel::plan({{&accelerate}}, one);
    const glcb::kernel::Plan second = glcb::kernel::plan({{&move}}, twoInOneOut);
    struct AccelerateBlock {
        int32_t launch[4];
        float g[3], dt;
    };
    struct MoveBlock {
        int32_t launch[4];
        float dt, pad[3];
    };
    struct FusedBlock {
        int32_t launch[4];
        float g[3], dt;
        float moveDt, pad[3];
    };
    const float g[3] = {0.25f, -9.8f, 1.5f}, dt = 1.0f / 60, moveDt = 1.0f / 30;
    constexpr size_t kCount = 1000;
    std::vector<float> pos(kCount * 4), vel(kCount * 4), wantPos(kCount * 4), wantVel(kCount * 4);
    for (size_t i = 0; i < kCount * 4; ++i) {
        pos[i] = 0.003f * float(i) - 5.0f;
        vel[i] = 0.41f * float(i % 23) - 3.0f;
    }
    wantPos = pos;
    wantVel = vel;
    for (size_t i = 0; i < kCount; ++i)
        for (size_t c = 0; c < 3; ++c) {
            wantVel[i * 4 + c] = vel[i * 4 + c] + g[c] * dt;
            wantPos[i * 4 + c] = pos[i * 4 + c] + wantVel[i * 4 + c] * moveDt;
        }
    const GLsizeiptr bytes = GLsizeiptr(kCount * 4 * sizeof(float));
    const GLuint inPos = makeBuffer(GL_ARRAY_BUFFER, pos.data(), bytes);
    const GLuint inVel = makeBuffer(GL_ARRAY_BUFFER, vel.data(), bytes);
    const GLuint fusedVel = makeBuffer(GL_ARRAY_BUFFER, nullptr, bytes), fusedPos = makeBuffer(GL_ARRAY_BUFFER, nullptr, bytes);
    const GLuint stepVel = makeBuffer(GL_ARRAY_BUFFER, nullptr, bytes), stepPos = makeBuffer(GL_ARRAY_BUFFER, nullptr, bytes);
    const GLuint readsVelPos = makeFloatArrays({inVel, inPos}, {4, 4});
    const GLuint readsVel = makeFloatArrays({inVel}, {4});
    const GLuint readsPosSteppedVel = makeFloatArrays({inPos, stepVel}, {4, 4});
    glcb::Device dev;
    std::string error;
    const glcb::PipelineId fusedPipeline = kernelPipeline(dev, fused, &error);
    const glcb::PipelineId firstPipeline = kernelPipeline(dev, first, &error);
    const glcb::PipelineId secondPipeline = kernelPipeline(dev, second, &error);
    ASSERT_EQ(error, "");
    ASSERT_THAT(fused.paramSizes, ElementsAreArray({16u, 16u}));

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const glcb::TfTarget fusedOut[] = {{fusedVel, 0, 0}, {fusedPos, 0, 0}};
    cb.beginTransformFeedback(fusedPipeline, fusedOut, 2);
    cb.setUniforms(glcb::kernel::kParamsSlot, FusedBlock{{1000, 0, 0, 0}, {g[0], g[1], g[2]}, dt, moveDt, {}});
    cb.setVertexArray(readsVelPos);
    cb.draw(int32_t(kCount));
    cb.endTransformFeedback();

    const glcb::TfTarget firstOut[] = {{stepVel, 0, 0}};
    cb.beginTransformFeedback(firstPipeline, firstOut, 1);
    cb.setUniforms(glcb::kernel::kParamsSlot, AccelerateBlock{{1000, 0, 0, 0}, {g[0], g[1], g[2]}, dt});
    cb.setVertexArray(readsVel);
    cb.draw(int32_t(kCount));
    cb.endTransformFeedback();
    const glcb::TfTarget secondOut[] = {{stepPos, 0, 0}};
    cb.beginTransformFeedback(secondPipeline, secondOut, 1);
    cb.setUniforms(glcb::kernel::kParamsSlot, MoveBlock{{1000, 0, 0, 0}, moveDt, {}});
    cb.setVertexArray(readsPosSteppedVel);
    cb.draw(int32_t(kCount));
    cb.endTransformFeedback();
    dev.submit(computePass(), cb);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    const auto wrong = [&](GLuint buffer, const std::vector<float>& want) {
        const std::vector<float> got = readFloats(buffer, kCount * 4);
        size_t n = 0;
        for (size_t i = 0; i < kCount * 4; ++i)
            if (!(std::abs(got[i] - want[i]) <= 1e-6f * std::max(1.0f, std::abs(want[i])))) ++n;
        return n;
    };
    EXPECT_EQ(wrong(fusedVel, wantVel), 0u);
    EXPECT_EQ(wrong(fusedPos, wantPos), 0u);
    EXPECT_EQ(wrong(stepVel, wantVel), 0u);
    EXPECT_EQ(wrong(stepPos, wantPos), 0u);
    EXPECT_NE(wantPos[0], pos[0] + vel[0] * moveDt);  // pos moved by the accelerated vel, not the old one
}

// Scenario: a parameter bounds a loop
//   (a struct member of a std140 block as a loop bound: legal, and here is the compiler agreeing)
//   Given a kernel that adds one to x as many times as its integer parameter says
//   When it is captured with the parameter at 5
//   Then the program built, the context reports no error, and every x grew by exactly 5
TEST_F(WebGlCompatTest, PlannedKernelLoopsAsOftenAsAParameterSays) {
    // Given
    using glcb::kernel::Scalar;
    glcb::kernel::Kernel count;
    count.name = "count";
    count.in = count.out = {{"x", {Scalar::F32, 1}}};
    count.params = {{"steps", {Scalar::I32, 1}}};
    count.body = "for (int j = 0; j < P.steps; ++j) s.x += 1.0;";
    glcb::kernel::Layout buffers;
    buffers.in = buffers.out = {glcb::kernel::Home::Buffer};
    const glcb::kernel::Plan plan = glcb::kernel::plan({{&count}}, buffers);
    struct Block {
        int32_t launch[4];
        int32_t steps, pad[3];
    };
    const Block block{{4, 0, 0, 0}, 5, {}};
    const float x[4] = {0.0f, 1.5f, -3.0f, 100.0f};
    const GLuint in = makeBuffer(GL_ARRAY_BUFFER, x, sizeof x);
    const GLuint outX = makeBuffer(GL_ARRAY_BUFFER, nullptr, sizeof x);
    const GLuint vao = makeFloatArrays({in}, {1});
    glcb::Device dev;
    std::string error;
    const glcb::PipelineId pipeline = kernelPipeline(dev, plan, &error);
    ASSERT_EQ(error, "");

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{outX, 0, 0}};
    cb.beginTransformFeedback(pipeline, out, 1);
    cb.setUniforms(glcb::kernel::kParamsSlot, block);
    cb.setVertexArray(vao);
    cb.draw(4);
    cb.endTransformFeedback();
    dev.submit(computePass(), cb);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    EXPECT_THAT(readFloats(outX, 4), ElementsAreArray({5.0f, 6.5f, 2.0f, 105.0f}));
}

// Scenario: gid counts from the first vertex of the launch
//   Given a kernel with no inputs that writes 3 * gid + 5 as an unsigned integer
//   When 100 vertices are drawn from vertex 7 of an empty vertex array, with the launch saying 7
//   Then the context reports no error and the capture holds 5, 8, 11, ... exactly
TEST_F(WebGlCompatTest, PlannedKernelCountsGidFromTheFirstVertexOfTheLaunch) {
    // Given
    glcb::kernel::Kernel index;
    index.name = "index";
    index.out = {{"i", {glcb::kernel::Scalar::U32, 1}}};
    index.body = "s.i = uint(gid) * 3u + 5u;";
    glcb::kernel::Layout buffers;
    buffers.out = {glcb::kernel::Home::Buffer};
    const glcb::kernel::Plan plan = glcb::kernel::plan({{&index}}, buffers);
    const int32_t launch[4] = {100, 7, 0, 0};
    const GLuint outIndex = makeBuffer(GL_ARRAY_BUFFER, nullptr, 100 * sizeof(uint32_t));
    const GLuint nothing = makeFloatArrays({}, {});
    glcb::Device dev;
    std::string error;
    const glcb::PipelineId pipeline = kernelPipeline(dev, plan, &error);
    ASSERT_EQ(error, "");

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{outIndex, 0, 0}};
    cb.beginTransformFeedback(pipeline, out, 1);
    cb.setUniforms(glcb::kernel::kParamsSlot, launch, sizeof launch);
    cb.setVertexArray(nothing);
    cb.draw(100, 7);
    cb.endTransformFeedback();
    dev.submit(computePass(), cb);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    const std::vector<float> bits = readFloats(outIndex, 100);
    std::vector<uint32_t> got(100), want(100);
    std::memcpy(got.data(), bits.data(), 100 * sizeof(uint32_t));
    for (uint32_t i = 0; i < 100; ++i) want[i] = i * 3u + 5u;
    EXPECT_EQ(got, want);
}

// Scenario: this context really enforces the WebGL double-binding rule
//   (the control for the scenarios around it: without WebGL validation the
//    same calls succeed, and passing here would prove nothing)
//   Given buffer B bound as a feedback target and still bound to COPY_WRITE
//   When a capture draw is issued with raw GL
//   Then the draw is rejected with GL_INVALID_OPERATION
TEST_F(WebGlCompatTest, RawGlWithAStaleBindingIsRejected) {
    // Given
    glcb::Device dev;
    const GLuint a = makeBuffer(GL_ARRAY_BUFFER, kQuad, sizeof kQuad);
    const GLuint b = makeBuffer(GL_ARRAY_BUFFER, nullptr, sizeof kQuad);
    const GLuint readsA = makeVertexArray(a, 0);
    const GLuint program = dev.program(moveTwice());
    const GLuint sim = makeBuffer(GL_UNIFORM_BUFFER, nullptr, 256);

    // When
    glUseProgram(program);
    glBindBufferRange(GL_UNIFORM_BUFFER, 1, sim, 0, 16);
    glBindVertexArray(readsA);
    glBindBuffer(GL_COPY_WRITE_BUFFER, b);  // the stale binding
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, b);
    glEnable(GL_RASTERIZER_DISCARD);
    glBeginTransformFeedback(GL_POINTS);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR)) << "setup itself must be legal";
    glDrawArrays(GL_POINTS, 0, 4);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_INVALID_OPERATION));

    glEndTransformFeedback();
    glDisable(GL_RASTERIZER_DISCARD);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, 0);
    glBindBuffer(GL_COPY_WRITE_BUFFER, 0);
    glBindVertexArray(0);
    dev.invalidate();
}

// Scenario: the device clears the stale binding itself
//   Given a stream that uploads into buffer B and then captures into B
//       (the upload leaves B on COPY_WRITE, the situation rejected above)
//   When it is submitted
//   Then the context reports no error and B holds the chain result
TEST_F(WebGlCompatTest, CaptureIntoAJustUploadedBufferIsLegal) {
    // Given
    glcb::Device dev;
    const GLuint a = makeBuffer(GL_ARRAY_BUFFER, kQuad, sizeof kQuad);
    const GLuint b = makeBuffer(GL_ARRAY_BUFFER, nullptr, sizeof kQuad);
    const GLuint readsA = makeVertexArray(a, 0);
    const glcb::PipelineId integrate = computePipeline(dev);
    const float zeros[12] = {};

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{b, 0, 0}};
    cb.updateBuffer(b, 0, zeros, sizeof zeros);
    cb.beginTransformFeedback(integrate, out, 1);
    cb.setUniforms(1, Sim{{0, 0.125f, 0, 0}});
    cb.setVertexArray(readsA);
    cb.draw(4);
    cb.endTransformFeedback();
    dev.submit(computePass(), cb);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    EXPECT_THAT(readFloats(b, 12), ElementsAreArray(kQuadMovedUp));
}

// Scenario: a captured buffer is the vertex source of the next pass
//   (ping-pong: the capture target has to be released before it can be read)
//   Given a compute pass that captures the moved quad into buffer B
//   When a raster pass draws B full-screen in green
//   Then the context reports no error and the centre pixel is green
TEST_F(WebGlCompatTest, CapturedBufferFeedsTheNextDraw) {
    // Given
    glcb::Device dev;
    const GLuint a = makeBuffer(GL_ARRAY_BUFFER, kQuad, sizeof kQuad);
    const GLuint b = makeBuffer(GL_ARRAY_BUFFER, nullptr, sizeof kQuad);
    const uint32_t indexData[6] = {0, 1, 2, 0, 2, 3};
    const GLuint indices = makeBuffer(GL_ELEMENT_ARRAY_BUFFER, indexData, sizeof indexData);
    const GLuint readsA = makeVertexArray(a, 0);
    const GLuint readsB = makeVertexArray(b, indices);
    const glcb::PipelineId integrate = computePipeline(dev);
    glcb::Pipeline fill;
    fill.program = dev.program(flatColour());
    const glcb::PipelineId draw = dev.createPipeline(fill);

    glcb::CommandBuffer compute(dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{b, 0, 0}};
    compute.beginTransformFeedback(integrate, out, 1);
    compute.setUniforms(1, Sim{{0, 0.125f, 0, 0}});
    compute.setVertexArray(readsA);
    compute.draw(4);
    compute.endTransformFeedback();
    dev.submit(computePass(), compute);

    // When
    glcb::CommandBuffer raster(dev.caps().uboAlign);
    raster.setPipeline(draw);
    raster.setUniforms(0, Frame{{0, 0, 1, 0}, {0, 1, 0, 1}});
    raster.setVertexArray(readsB);
    raster.drawIndexed(6);
    glcb::PassDesc pass;
    pass.width = pass.height = 64;
    dev.submit(pass, raster);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    EXPECT_THAT(pixel(32, 32), ElementsAreArray({0, 255, 0, 255}));
}

// Scenario: a raster pass puts pixels in the framebuffer
//   Given a full-screen quad and a flat-colour program with its block on slot 0
//   When a pass clears to blue and one stream draws the quad in the lower-left quadrant in red
//   Then a pixel inside that quadrant is red and one outside is the clear colour
TEST_F(WebGlCompatTest, RasterPassDrawsWhatWasRecorded) {
    // Given
    glcb::Device dev;
    const GLuint positions = makeBuffer(GL_ARRAY_BUFFER, kQuadMovedUp, sizeof kQuadMovedUp);
    const uint32_t indexData[6] = {0, 1, 2, 0, 2, 3};
    const GLuint indices = makeBuffer(GL_ELEMENT_ARRAY_BUFFER, indexData, sizeof indexData);
    const GLuint vao = makeVertexArray(positions, indices);
    glcb::Pipeline fill;
    fill.program = dev.program(flatColour());
    ASSERT_NE(fill.program, 0u);
    const glcb::PipelineId pipeline = dev.createPipeline(fill);

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(pipeline);
    cb.setUniforms(0, Frame{{-0.5f, -0.5f, 0.5f, 0}, {1, 0, 0, 1}});
    cb.setVertexArray(vao);
    cb.drawIndexed(6);
    glcb::PassDesc pass;
    pass.width = pass.height = 64;
    pass.color[0] = 0;
    pass.color[1] = 0;
    pass.color[2] = 1;
    dev.submit(pass, cb);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    EXPECT_THAT(pixel(16, 16), ElementsAreArray({255, 0, 0, 255}));
    EXPECT_THAT(pixel(48, 48), ElementsAreArray({0, 0, 255, 255}));
}

// Scenario: a draw samples the textures bound to its units
//   Given a yellow texture that is complete on its own
//   And a cyan texture that is only complete through a sampler object
//   And a program that shows unit 1 on the left half and unit 2 on the right
//   When a stream binds the yellow texture to unit 1, the cyan texture and the
//       sampler to unit 2, and draws a full-screen quad
//   Then the left half is yellow and the right half is cyan
TEST_F(WebGlCompatTest, DrawSamplesTheTexturesBoundToItsUnits) {
    // Given
    const GLuint yellow = makeTexture(1, {{255, 204, 0, 255}}, GL_NEAREST);
    const GLuint cyan = makeTexture(2, {{0, 204, 255, 255}}, 0);
    GLuint nearest = 0;
    glGenSamplers(1, &nearest);
    glSamplerParameteri(nearest, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glSamplerParameteri(nearest, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glcb::Device dev;
    const GLuint positions = makeBuffer(GL_ARRAY_BUFFER, kQuadMovedUp, sizeof kQuadMovedUp);
    const uint32_t indexData[6] = {0, 1, 2, 0, 2, 3};
    const GLuint indices = makeBuffer(GL_ELEMENT_ARRAY_BUFFER, indexData, sizeof indexData);
    const GLuint vao = makeVertexArray(positions, indices);
    glcb::Pipeline textured;
    textured.program = dev.program(twoTextures());
    ASSERT_NE(textured.program, 0u);
    const glcb::PipelineId pipeline = dev.createPipeline(textured);

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(pipeline);
    cb.setTexture(1, GL_TEXTURE_2D, yellow);
    cb.setTexture(2, GL_TEXTURE_2D, cyan, nearest);
    cb.setVertexArray(vao);
    cb.drawIndexed(6);
    glcb::PassDesc pass;
    pass.width = pass.height = 64;
    dev.submit(pass, cb);

    // Then
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    EXPECT_THAT(pixel(16, 32), ElementsAreArray({255, 204, 0, 255}));
    EXPECT_THAT(pixel(48, 32), ElementsAreArray({0, 204, 255, 255}));
}

// Scenario: a capture's result comes back without waiting for the GPU
//   Given a stream that captures the chain's output into B and asks for B's bytes
//   When it is submitted
//   Then nothing has been delivered yet (the submit never waits)
//   When more submits go by
//   Then slot 0 delivers the quad moved up by twice the delta, and no GL error was raised
TEST_F(WebGlCompatTest, CaptureResultComesBackThroughReadBuffer) {
    // Given
    glcb::Device dev;
    const GLuint a = makeBuffer(GL_ARRAY_BUFFER, kQuad, sizeof kQuad);
    const GLuint b = makeBuffer(GL_ARRAY_BUFFER, nullptr, sizeof kQuad);
    const GLuint readsA = makeVertexArray(a, 0);
    const glcb::PipelineId integrate = computePipeline(dev);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{b, 0, 0}};
    cb.beginTransformFeedback(integrate, out, 1);
    cb.setUniforms(1, Sim{{0, 0.125f, 0, 0}});
    cb.setVertexArray(readsA);
    cb.draw(4);
    cb.endTransformFeedback();
    cb.readBuffer(0, b, 0, sizeof kQuad);

    // When
    dev.submit(computePass(), cb);

    // Then
    EXPECT_EQ(dev.readback(0).sequence, 0u);

    // When
    const int submits = submitsUntilDelivered(dev, 0, 1);

    // Then
    ASSERT_GT(submits, 0) << "the fence never signaled";
    RecordProperty("submits_until_delivered", submits);
    const glcb::Readback got = dev.readback(0);
    ASSERT_EQ(got.size, sizeof kQuad);
    std::vector<float> floats(12);
    std::memcpy(floats.data(), got.data, got.size);
    EXPECT_THAT(floats, ElementsAreArray(kQuadMovedUp));
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: reading every frame does not disturb a ping-pong simulation
//   Given buffers A and B stepped into each other, each step followed by a read of its target
//   When six such frames are submitted
//   Then no frame raises a GL error (staging and COPY_READ bindings never collide with a target)
//   And the last delivery is the quad after six steps
TEST_F(WebGlCompatTest, ReadingEveryFrameKeepsPingPongLegal) {
    // Given
    glcb::Device dev;
    const GLuint buffers[2] = {makeBuffer(GL_ARRAY_BUFFER, kQuad, sizeof kQuad),
                               makeBuffer(GL_ARRAY_BUFFER, nullptr, sizeof kQuad)};
    const GLuint reads[2] = {makeVertexArray(buffers[0], 0), makeVertexArray(buffers[1], 0)};
    const glcb::PipelineId integrate = computePipeline(dev);

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    for (int frame = 0; frame < 6; ++frame) {
        const int from = frame % 2, to = 1 - from;
        cb.reset();
        const glcb::TfTarget out[] = {{buffers[to], 0, 0}};
        cb.beginTransformFeedback(integrate, out, 1);
        cb.setUniforms(1, Sim{{0, 0.0625f, 0, 0}});  // two stages: +0.125 per frame
        cb.setVertexArray(reads[from]);
        cb.draw(4);
        cb.endTransformFeedback();
        cb.readBuffer(0, buffers[to], 0, sizeof kQuad);
        dev.submit(computePass(), cb);
        ASSERT_EQ(glGetError(), GLenum(GL_NO_ERROR)) << "frame " << frame;
        // The fence of this frame's read has signaled before the next frame asks
        // it, so no slot fills and no read is dropped. A sleep stood here, and
        // Direct3D's software rasterizer once took longer than it.
        glFinish();
    }
    const uint64_t delivered = dev.readback(0).sequence;
    ASSERT_GT(submitsUntilDelivered(dev, 0, 6), 0) << "delivered " << delivered << " of 6";

    // Then
    const glcb::Readback got = dev.readback(0);
    ASSERT_EQ(got.size, sizeof kQuad);
    std::vector<float> floats(12);
    std::memcpy(floats.data(), got.data, got.size);
    std::vector<float> want(kQuad, kQuad + 12);
    for (size_t i = 1; i < want.size(); i += 3) want[i] += 6 * 0.125f;
    EXPECT_THAT(floats, ElementsAreArray(want));
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: pixels come back through a pack buffer
//   Given a pass that clears to blue, draws the lower-left quadrant red and asks for
//         a 2x1 block that straddles the quadrant's right edge
//   When it is submitted and later submits go by
//   Then the slot delivers one red and one blue pixel
TEST_F(WebGlCompatTest, PixelsComeBackThroughReadPixels) {
    // Given
    glcb::Device dev;
    const GLuint positions = makeBuffer(GL_ARRAY_BUFFER, kQuadMovedUp, sizeof kQuadMovedUp);
    const uint32_t indexData[6] = {0, 1, 2, 0, 2, 3};
    const GLuint indices = makeBuffer(GL_ELEMENT_ARRAY_BUFFER, indexData, sizeof indexData);
    const GLuint vao = makeVertexArray(positions, indices);
    glcb::Pipeline fill;
    fill.program = dev.program(flatColour());
    ASSERT_NE(fill.program, 0u);
    const glcb::PipelineId pipeline = dev.createPipeline(fill);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(pipeline);
    cb.setUniforms(0, Frame{{-0.5f, -0.5f, 0.5f, 0}, {1, 0, 0, 1}});
    cb.setVertexArray(vao);
    cb.drawIndexed(6);
    cb.readPixels(3, 31, 16, 2, 1);
    glcb::PassDesc pass;
    pass.width = pass.height = 64;
    pass.color[0] = 0;
    pass.color[1] = 0;
    pass.color[2] = 1;

    // When
    dev.submit(pass, cb);
    ASSERT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    ASSERT_GT(submitsUntilDelivered(dev, 3, 1), 0) << "the fence never signaled";

    // Then
    const glcb::Readback got = dev.readback(3);
    ASSERT_EQ(got.size, 8u);
    EXPECT_THAT(std::vector<int>(got.data, got.data + 8), ElementsAreArray({255, 0, 0, 255, 0, 0, 255, 255}));
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

}  // namespace
