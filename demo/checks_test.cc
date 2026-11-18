// Feature: what the case studies under demo/studies took from reading alone,
// run on a real driver (headless ANGLE with WebGL2's validation on).
#include "demo/sort.h"
#include "glcb/angle.h"
#include "glcb/glcb.h"
#include "glcb/kernel.h"
#include "test/real_gl/headless.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using glcb::kernel::Home;
using glcb::kernel::Scalar;

// Every texel of an array that lives in a texture, four lanes each.
template <class T>
std::vector<T> texels(const glcb::Device& dev, glcb::ArrayId array, uint32_t n) {
    const glcb::kernel::Fold fold = glcb::kernel::fold(n, dev.caps().textureSize);
    const uint32_t rows = glcb::kernel::rowsOf(fold, n);
    std::vector<T> lanes(size_t(fold.width) * rows * 4);
    GLuint f = 0;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dev.texture(array), 0);
    const bool floats = std::is_floating_point<T>::value;
    const GLenum type = floats ? GL_FLOAT : std::is_signed<T>::value ? GL_INT : GL_UNSIGNED_INT;
    glReadPixels(0, 0, GLsizei(fold.width), GLsizei(rows), floats ? GL_RGBA : GL_RGBA_INTEGER, type, lanes.data());
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &f);
    lanes.resize(size_t(n) * 4);
    return lanes;
}

// Keys in no pattern, many of them equal: n keys below n / 4.
std::vector<uint32_t> pairsOf(uint32_t n) {
    std::vector<uint32_t> pairs(size_t(n) * 2);
    uint32_t x = 2463534242u;
    for (uint32_t i = 0; i < n; ++i) {
        x ^= x << 13, x ^= x >> 17, x ^= x << 5;
        pairs[size_t(i) * 2] = x % (n / 4);
        pairs[size_t(i) * 2 + 1] = i;
    }
    return pairs;
}

// The pairs sorted on the device by one repeat command; what the driver and the device said.
struct Sorted {
    Sorted(glcb::Device& dev, uint32_t n) {
        const glcb::kernel::Type pair{Scalar::U32, 2};
        const glcb::kernel::Kernel kernel = sorting::bitonicKernel();
        const glcb::kernel::Program program{{&kernel}};
        glcb::kernel::Layout layout;
        layout.in = layout.out = {Home::Texture};
        const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, layout, &why);
        const std::vector<uint32_t> start = pairsOf(n);
        const glcb::ArrayId a = dev.createArray(pair, n, start.data(), Home::Texture, &why);
        const glcb::ArrayId b = dev.createArray(pair, n, nullptr, Home::Texture, &why);
        const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"item", a}}, {{"item", b}}, {{"items", a}}, &why);
        const glcb::BindGroupId back = dev.createBindGroup(pipeline, {{"item", b}}, {{"item", a}}, {{"items", b}}, &why);
        if (!pipeline || !a || !b || !there || !back) return;
        const uint32_t steps = sorting::passes(n);
        glcb::PassDesc pass;
        pass.raster = false;
        glcb::CommandBuffer cb(dev.caps().uboAlign);
        cb.setComputePipeline(pipeline);
        cb.repeat(steps, {there, back}, n, 1);
        const auto from = std::chrono::steady_clock::now();
        dev.submit(pass, cb);
        glFinish();
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
        result = steps % 2 == 1 ? b : a;
        const std::vector<uint32_t> lanes = texels<uint32_t>(dev, result, n);
        for (uint32_t i = 0; i < n; ++i) got.emplace_back(lanes[size_t(i) * 4], lanes[size_t(i) * 4 + 1]);
        for (uint32_t i = 0; i < n; ++i) want.emplace_back(start[size_t(i) * 2], start[size_t(i) * 2 + 1]);
        std::sort(want.begin(), want.end());
    }
    std::string why;
    glcb::ArrayId result = 0;
    double ms = 0.0;
    std::vector<std::pair<uint32_t, uint32_t>> got, want;
};

class Checks : public ::testing::Test {
protected:
    void SetUp() override { ASSERT_TRUE(context_.ok()) << context_.error(); }
    realgl::Headless context_{/*webglCompatible=*/true, 64, 64};
    glcb::Device dev_{glcb::angle::api([](const char* name) { return eglGetProcAddress(name); })};
};

// Scenario: a network of compares driven by one repeat sorts as the CPU does
//   Given 1024 pairs of a key and a number, many keys equal, in a texture
//   When one repeat command runs the 55 passes of the network
//   Then the pairs are in the order std::sort gives, equal keys by number
//   And no gathered array was copied, and the driver raised no error
TEST_F(Checks, ANetworkOfComparesInOneRepeatSortsAsTheCpuDoes) {
    // Given / When
    const Sorted sorted(dev_, 1024);
    ASSERT_NE(sorted.result, 0u) << sorted.why;
    // Then
    EXPECT_EQ(sorting::passes(1024), 55u);
    EXPECT_EQ(sorted.got, sorted.want);
    EXPECT_EQ(dev_.gatherCopies(), 0u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: the same network sorts an array that takes many rows of its texture
//   Given 1048576 pairs, which fold into 256 rows of 4096
//   When one repeat command runs the 210 passes
//   Then the pairs are in the order std::sort gives
TEST_F(Checks, TheNetworkSortsAnArrayOfManyRows) {
    // Given / When
    const Sorted sorted(dev_, 1u << 20);
    ASSERT_NE(sorted.result, 0u) << sorted.why;
    std::printf("sorted 2^20 pairs in %u passes: %.1f ms on %s\n", unsigned(sorting::passes(1u << 20)), sorted.ms,
                reinterpret_cast<const char*>(glGetString(GL_RENDERER)));
    // Then
    EXPECT_EQ(sorting::passes(1u << 20), 210u);
    EXPECT_TRUE(sorted.got == sorted.want);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: a kernel with no input array finds each key's run by searching
//   Given 1024 sorted pairs with keys below 256
//   When a kernel that reads no array of its own is run over 256 elements, gathering the pairs
//   Then element c holds where the pairs of key c start and end, as the CPU finds them
TEST_F(Checks, AKernelWithNoInputFindsEachKeysRunBySearching) {
    // Given
    const uint32_t n = 1024, keys = n / 4;
    const Sorted sorted(dev_, n);
    ASSERT_NE(sorted.result, 0u) << sorted.why;
    std::string why;
    const glcb::kernel::Kernel kernel = sorting::rangeKernel();
    const glcb::kernel::Program program{{&kernel}};
    glcb::kernel::Layout layout;
    layout.out = {Home::Texture};
    const glcb::ComputePipelineId pipeline = dev_.createComputePipeline(program, layout, &why);
    ASSERT_NE(pipeline, 0u) << why;
    const glcb::ArrayId ranges = dev_.createArray({Scalar::I32, 2}, keys, nullptr, Home::Texture, &why);
    const glcb::BindGroupId group = dev_.createBindGroup(pipeline, {}, {{"range", ranges}}, {{"items", sorted.result}}, &why);
    ASSERT_NE(group, 0u) << why;
    // When
    glcb::PassDesc pass;
    pass.raster = false;
    glcb::CommandBuffer cb(dev_.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(keys, 1);
    dev_.submit(pass, cb);
    const std::vector<int32_t> got = texels<int32_t>(dev_, ranges, keys);
    // Then
    uint32_t wrong = 0;
    for (uint32_t key = 0; key < keys; ++key) {
        const auto first = std::lower_bound(sorted.want.begin(), sorted.want.end(), std::make_pair(key, 0u));
        const auto last = std::lower_bound(sorted.want.begin(), sorted.want.end(), std::make_pair(key + 1, 0u));
        wrong += got[size_t(key) * 4] != int32_t(first - sorted.want.begin()) ? 1 : 0;
        wrong += got[size_t(key) * 4 + 1] != int32_t(last - sorted.want.begin()) ? 1 : 0;
    }
    EXPECT_EQ(wrong, 0u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: points drawn with additive blending into an array's texture are what a kernel then gathers
//   Given an array of 16 floats in a texture, and a framebuffer round that texture
//   When a raster pass draws 100 points of 0.5, point i on element i mod 16, adding them up
//   And a kernel then gathers the array and doubles it
//   Then the array holds 3.5 in its first four elements and 3 in the others, and the kernel twice that
TEST_F(Checks, PointsAddedIntoAnArraysTextureAreWhatAKernelGathers) {
    // Given
    ASSERT_TRUE(dev_.profile().floatTargets);
    ASSERT_TRUE(dev_.caps().floatBlend);
    const uint32_t cells = 16, points = 100;
    const glcb::kernel::Type f32{Scalar::F32, 1};
    std::string why;
    const glcb::ArrayId grid = dev_.createArray(f32, cells, nullptr, Home::Texture, &why);
    const glcb::ArrayId twice = dev_.createArray(f32, cells, nullptr, Home::Texture, &why);
    ASSERT_TRUE(grid && twice) << why;
    GLuint onGrid = 0;
    glGenFramebuffers(1, &onGrid);
    glBindFramebuffer(GL_FRAMEBUFFER, onGrid);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dev_.texture(grid), 0);
    ASSERT_EQ(glCheckFramebufferStatus(GL_FRAMEBUFFER), GLenum(GL_FRAMEBUFFER_COMPLETE));
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glcb::ProgramDesc desc;
    desc.vertex = "#version 300 es\n"
                  "void main() {\n"
                  "  float cell = float(gl_VertexID % 16);\n"
                  "  gl_Position = vec4((cell + 0.5) / 16.0 * 2.0 - 1.0, 0.0, 0.0, 1.0);\n"
                  "  gl_PointSize = 1.0;\n"
                  "}\n";
    desc.fragment = "#version 300 es\nprecision highp float;\nout vec4 o;\nvoid main() { o = vec4(0.5); }\n";
    glcb::Pipeline adding;
    adding.program = dev_.program(desc, &why);
    ASSERT_NE(adding.program, 0u) << why;
    adding.topology = GL_POINTS;
    adding.depthTest = adding.depthWrite = false;
    adding.blend = true;
    adding.blendFunc = {{GL_ONE, GL_ONE, GL_ONE, GL_ONE}};
    const glcb::PipelineId scatter = dev_.createPipeline(adding);
    GLuint noAttributes = 0;
    glGenVertexArrays(1, &noAttributes);

    glcb::kernel::Kernel doubling;
    doubling.name = "doubling";
    doubling.out = {{"y", f32}};
    doubling.gather = {{"grid", f32}};
    doubling.body = "s.y = load_grid(gid) * 2.0;";
    const glcb::kernel::Program program{{&doubling}};
    glcb::kernel::Layout layout;
    layout.out = {Home::Texture};
    const glcb::ComputePipelineId pipeline = dev_.createComputePipeline(program, layout, &why);
    const glcb::BindGroupId group = dev_.createBindGroup(pipeline, {}, {{"y", twice}}, {{"grid", grid}}, &why);
    ASSERT_NE(group, 0u) << why;
    // When
    glcb::PassDesc deposit;
    deposit.fbo = onGrid;
    deposit.width = int32_t(cells);
    deposit.height = 1;
    deposit.color[3] = 0.0f;
    glcb::CommandBuffer draw(dev_.caps().uboAlign);
    draw.setPipeline(scatter);
    draw.setVertexArray(noAttributes);
    draw.draw(int32_t(points));
    dev_.submit(deposit, draw);
    glcb::PassDesc compute;
    compute.raster = false;
    glcb::CommandBuffer cb(dev_.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(cells, 1);
    dev_.submit(compute, cb);
    const std::vector<float> added = texels<float>(dev_, grid, cells), doubled = texels<float>(dev_, twice, cells);
    // Then
    for (uint32_t c = 0; c < cells; ++c) {
        EXPECT_EQ(added[size_t(c) * 4], c < 4 ? 3.5f : 3.0f) << "element " << c;
        EXPECT_EQ(doubled[size_t(c) * 4], c < 4 ? 7.0f : 6.0f) << "element " << c;
    }
    EXPECT_EQ(dev_.gatherCopies(), 0u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    glDeleteVertexArrays(1, &noAttributes);
    glDeleteFramebuffers(1, &onGrid);
}

}  // namespace
