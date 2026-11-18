// Feature: what the case studies under demo/studies took from reading alone,
// run on a real driver (headless ANGLE with WebGL2's validation on).
#include "demo/sort.h"
#include "demo/sort_run.h"
#include "glcb/angle.h"
#include "glcb/glcb.h"
#include "glcb/kernel.h"
#include "test/real_gl/headless.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

using glcb::kernel::Home;
using glcb::kernel::Scalar;
using sorting::Sorted;
using sorting::texels;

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
    // When
    std::string why;
    const int64_t wrong = sorting::rangesWrong(dev_, sorted, keys, &why);
    // Then
    ASSERT_GE(wrong, 0) << why;
    EXPECT_EQ(wrong, 0);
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

// Scenario: a sum folded down to one element is a scalar the next kernel gathers
//   Given 256 floats, element i being i, in a texture
//   When a kernel with no input gathers the array under two names and sums 16 products per element, over 16 elements
//   And a second sums those 16 into an array of one element, by a launch of one
//   And a third scales the 256 by that one element, gathered at index 0
//   Then the one element is the sum of the squares, 5559680, and element i is i times that
//   And no gathered array was copied, and the driver raised no error
TEST_F(Checks, ASumFoldedDownToOneElementIsAScalarTheNextKernelGathers) {
    // Given
    const uint32_t n = 256, window = 16;
    const glcb::kernel::Type f32{Scalar::F32, 1};
    std::vector<float> start(n);
    for (uint32_t i = 0; i < n; ++i) start[i] = float(i);
    std::string why;
    const glcb::ArrayId x = dev_.createArray(f32, n, start.data(), Home::Texture, &why);
    const glcb::ArrayId y = dev_.createArray(f32, n, nullptr, Home::Texture, &why);
    const glcb::ArrayId parts = dev_.createArray(f32, n / window, nullptr, Home::Texture, &why);
    const glcb::ArrayId sum = dev_.createArray(f32, 1, nullptr, Home::Texture, &why);
    ASSERT_TRUE(x && y && parts && sum) << why;

    glcb::kernel::Kernel products;  // the first stage: the terms are products
    products.name = "products";
    products.out = {{"acc", f32}};
    products.gather = {{"a", f32}, {"b", f32}};
    products.body = "s.acc = 0.0;\nfor (int k = 0; k < 16; ++k) { int i = gid * 16 + k; if (i < size_a()) s.acc += load_a(i) * load_b(i); }";
    glcb::kernel::Kernel sums;  // every later stage
    sums.name = "sums";
    sums.out = {{"acc", f32}};
    sums.gather = {{"part", f32}};
    sums.body = "s.acc = 0.0;\nfor (int k = 0; k < 16; ++k) { int i = gid * 16 + k; if (i < size_part()) s.acc += load_part(i); }";
    glcb::kernel::Kernel scale;
    scale.name = "scale";
    scale.in = {{"x", f32}};
    scale.out = {{"y", f32}};
    scale.gather = {{"alpha", f32}};
    scale.body = "s.y = s.x * load_alpha(0);";
    glcb::kernel::Layout outOnly, inAndOut;
    outOnly.out = {Home::Texture};
    inAndOut.in = inAndOut.out = {Home::Texture};
    const glcb::ComputePipelineId first = dev_.createComputePipeline(glcb::kernel::Program{{&products}}, outOnly, &why);
    const glcb::ComputePipelineId later = dev_.createComputePipeline(glcb::kernel::Program{{&sums}}, outOnly, &why);
    const glcb::ComputePipelineId scaling = dev_.createComputePipeline(glcb::kernel::Program{{&scale}}, inAndOut, &why);
    ASSERT_TRUE(first && later && scaling) << why;
    const glcb::BindGroupId toParts = dev_.createBindGroup(first, {}, {{"acc", parts}}, {{"a", x}, {"b", x}}, &why);
    const glcb::BindGroupId toSum = dev_.createBindGroup(later, {}, {{"acc", sum}}, {{"part", parts}}, &why);
    const glcb::BindGroupId toY = dev_.createBindGroup(scaling, {{"x", x}}, {{"y", y}}, {{"alpha", sum}}, &why);
    ASSERT_TRUE(toParts && toSum && toY) << why;
    // When
    glcb::PassDesc pass;
    pass.raster = false;
    glcb::CommandBuffer cb(dev_.caps().uboAlign);
    cb.setComputePipeline(first);
    cb.setBindGroup(toParts);
    cb.dispatch(n / window, 1);
    cb.setComputePipeline(later);
    cb.setBindGroup(toSum);
    cb.dispatch(1, 1);
    cb.setComputePipeline(scaling);
    cb.setBindGroup(toY);
    cb.dispatch(n, 1);
    dev_.submit(pass, cb);
    const std::vector<float> scalar = texels<float>(dev_, sum, 1), scaled = texels<float>(dev_, y, n);
    // Then
    EXPECT_EQ(scalar[0], 5559680.0f);
    uint32_t wrong = 0;
    for (uint32_t i = 0; i < n; ++i) wrong += scaled[size_t(i) * 4] != float(i) * 5559680.0f ? 1 : 0;
    EXPECT_EQ(wrong, 0u);
    EXPECT_EQ(dev_.gatherCopies(), 0u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

}  // namespace
