// Feature: a sum the device folds (Device::createReduction) on a real GLES 3.0
// driver with WebGL2's rules on: it is the sum the CPU folds, to the bit, and
// the one element it ends in is a scalar a later kernel gathers.
#include "glcb/angle.h"
#include "glcb/glcb.h"
#include "glcb/kernel.h"
#include "glcb/reduce.h"
#include "test/real_gl/headless.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using glcb::kernel::Home;
using glcb::kernel::Scalar;
using glcb::kernel::Type;

const Type f32{Scalar::F32, 1}, u32{Scalar::U32, 1};

// Floats in no pattern, of both signs and many magnitudes: a sum of them
// depends on the order they are added in.
std::vector<float> floatsInNoPattern(uint32_t n, uint32_t seed) {
    std::vector<float> x(n);
    uint32_t s = seed;
    for (uint32_t i = 0; i < n; ++i) {
        s ^= s << 13, s ^= s >> 17, s ^= s << 5;
        const float unit = float(s >> 8) / 16777216.0f - 0.5f;  // in [-0.5, 0.5)
        x[i] = unit * float(1u << (s % 20));
    }
    return x;
}

// The texel at (x, y) of the texture of an array of one lane.
template <class T>
T texelOf(const glcb::Device& dev, glcb::ArrayId array, GLint x, GLint y) {
    T lanes[4] = {};
    GLuint f = 0;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dev.texture(array), 0);
    const bool floats = std::is_floating_point<T>::value;
    glReadPixels(x, y, 1, 1, floats ? GL_RGBA : GL_RGBA_INTEGER, floats ? GL_FLOAT : GL_UNSIGNED_INT, lanes);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &f);
    return lanes[0];
}

// The first element of an array of one lane that lives in a texture.
template <class T>
T firstOf(const glcb::Device& dev, glcb::ArrayId array) {
    return texelOf<T>(dev, array, 0, 0);
}

class ReduceTest : public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_TRUE(context_.ok()) << context_.error();
        ASSERT_TRUE(dev_.profile().floatTargets);
    }
    void run(const glcb::Reduction& sum) {
        glcb::PassDesc pass;
        pass.raster = false;
        glcb::CommandBuffer cb(dev_.caps().uboAlign);
        cb.reduce(sum);
        dev_.submit(pass, cb);
    }
    realgl::Headless context_{/*webglCompatible=*/true, 64, 64};
    glcb::Device dev_{glcb::angle::api([](const char* name) { return eglGetProcAddress(name); })};
};

// Scenario: floats summed on the device are the floats folded on the CPU, to the bit
//   Given 100000 floats in no pattern, in a texture of 25 rows, and a window of 64
//   When their reduction, of three stages, is submitted: 8 by 8 blocks of those rows, then runs
//   Then the one element has the bits of the CPU's fold of the same floats
//   And those are not the bits a plain loop over them gives: the order is what is being compared
//   And no gathered array was copied, and the driver raised no error
TEST_F(ReduceTest, FloatsSummedOnTheDeviceAreTheFloatsFoldedOnTheCpu) {
    // Given
    const uint32_t n = 100000, window = 64;
    const std::vector<float> x = floatsInNoPattern(n, 2463534242u);
    std::string why;
    const glcb::ArrayId array = dev_.createArray(f32, n, x.data(), Home::Texture, &why);
    ASSERT_NE(array, 0u) << why;
    const glcb::Reduction sum = dev_.createReduction(f32, window, {{"x", f32}}, "load_x(i)", {{"x", array}}, &why);
    ASSERT_EQ(sum.stages.size(), 3u) << why;
    // When
    run(sum);
    const float got = firstOf<float>(dev_, sum.result);
    // Then
    const float want = glcb::reduce::folded<float>(n, window, [&](uint32_t i) { return x[i]; }, dev_.caps().textureSize);
    float plain = 0.0f;
    for (const float v : x) plain += v;
    EXPECT_EQ(std::memcmp(&got, &want, sizeof got), 0) << got << " on the device, " << want << " on the CPU";
    EXPECT_NE(want, plain);
    EXPECT_EQ(dev_.gatherCopies(), 0u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: a dot product is a sum whose first stage multiplies
//   Given two arrays of 5000 floats in no pattern and a window of 16
//   When a reduction whose term is their product is submitted
//   Then the one element is the CPU's fold of the products, each rounded to a float before it is added
TEST_F(ReduceTest, ADotProductIsASumWhoseFirstStageMultiplies) {
    // Given
    const uint32_t n = 5000, window = 16;
    const std::vector<float> a = floatsInNoPattern(n, 7u), b = floatsInNoPattern(n, 99u);
    std::string why;
    const glcb::ArrayId arrayA = dev_.createArray(f32, n, a.data(), Home::Texture, &why);
    const glcb::ArrayId arrayB = dev_.createArray(f32, n, b.data(), Home::Texture, &why);
    ASSERT_TRUE(arrayA && arrayB) << why;
    const glcb::Reduction dot = dev_.createReduction(f32, window, {{"a", f32}, {"b", f32}}, "load_a(i) * load_b(i)",
                                                     {{"a", arrayA}, {"b", arrayB}}, &why);
    ASSERT_NE(dot.result, 0u) << why;
    // When
    run(dot);
    const float got = firstOf<float>(dev_, dot.result);
    // Then
    const float want = glcb::reduce::folded<float>(n, window, [&](uint32_t i) {
        const volatile float product = a[i] * b[i];  // rounded here, not carried into the addition
        return float(product);
    });
    EXPECT_EQ(std::memcmp(&got, &want, sizeof got), 0) << got << " on the device, " << want << " on the CPU";
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: floats in rows are summed block by block, which is not the sum of runs
//   Given 100000 floats in no pattern, in a texture of 25 rows, whose fold in blocks and whose fold in runs of
//     64 along the index differ on the CPU, and a window of 64
//   When their reduction is submitted
//   Then the first stage leaves 2048 elements, a block of 8 by 8 texels each, where runs would leave 1563
//   And the one element has the bits of the fold in blocks, not of the fold in runs
TEST_F(ReduceTest, FloatsInRowsAreSummedBlockByBlock) {
    // Given
    const uint32_t n = 100000, window = 64;
    const std::vector<float> x = floatsInNoPattern(n, 7u);
    std::vector<float> runs((n + window - 1) / window, 0.0f);
    for (uint32_t i = 0; i < n; ++i) runs[i / window] += x[i];
    const float inRuns = glcb::reduce::folded<float>(uint32_t(runs.size()), window, [&](uint32_t i) { return runs[i]; });
    const float inBlocks = glcb::reduce::folded<float>(n, window, [&](uint32_t i) { return x[i]; }, dev_.caps().textureSize);
    ASSERT_NE(std::memcmp(&inBlocks, &inRuns, sizeof inRuns), 0) << "these floats do not tell the two orders apart";
    std::string why;
    const glcb::ArrayId array = dev_.createArray(f32, n, x.data(), Home::Texture, &why);
    ASSERT_NE(array, 0u) << why;
    const glcb::Reduction sum = dev_.createReduction(f32, window, {{"x", f32}}, "load_x(i)", {{"x", array}}, &why);
    ASSERT_EQ(sum.stages.size(), 3u) << why;
    // When
    run(sum);
    const float got = firstOf<float>(dev_, sum.result);
    // Then
    EXPECT_EQ(sum.stages[0].count, 2048u);
    EXPECT_EQ(runs.size(), 1563u);
    EXPECT_EQ(std::memcmp(&got, &inBlocks, sizeof got), 0) << got << " on the device, " << inBlocks << " in blocks";
    EXPECT_NE(std::memcmp(&got, &inRuns, sizeof got), 0) << got << " on the device is the sum of runs";
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: a dot product over rows multiplies in the first stage's blocks
//   Given two arrays of 40000 floats in no pattern: 9 rows of 4096 and part of a tenth, and a window of 64
//   When a reduction whose term is their product is submitted
//   Then the first stage leaves 1024 elements: the blocks of the last two rows are short
//   And the one element is the CPU's fold of the products, each rounded to a float before it is added
TEST_F(ReduceTest, ADotProductOverRowsMultipliesInBlocks) {
    // Given
    const uint32_t n = 40000, window = 64;
    const std::vector<float> a = floatsInNoPattern(n, 7u), b = floatsInNoPattern(n, 99u);
    std::string why;
    const glcb::ArrayId arrayA = dev_.createArray(f32, n, a.data(), Home::Texture, &why);
    const glcb::ArrayId arrayB = dev_.createArray(f32, n, b.data(), Home::Texture, &why);
    ASSERT_TRUE(arrayA && arrayB) << why;
    const glcb::Reduction dot = dev_.createReduction(f32, window, {{"a", f32}, {"b", f32}}, "load_a(i) * load_b(i)",
                                                     {{"a", arrayA}, {"b", arrayB}}, &why);
    ASSERT_NE(dot.result, 0u) << why;
    // When
    run(dot);
    const float got = firstOf<float>(dev_, dot.result);
    // Then
    const auto rounded = [&](uint32_t i) {
        const volatile float product = a[i] * b[i];  // rounded here, not carried into the addition
        return float(product);
    };
    const float want = glcb::reduce::folded<float>(n, window, rounded, dev_.caps().textureSize);
    EXPECT_EQ(dot.stages[0].count, 1024u);
    EXPECT_EQ(std::memcmp(&got, &want, sizeof got), 0) << got << " on the device, " << want << " on the CPU";
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: a sum whose first stage leaves rows is blocks twice
//   Given 2101251 floats in no pattern: 512 rows of 4096, and 4099 more, and a window of 64
//   When their reduction is submitted
//   Then it has four stages, of 33280, 1024, 16 and 1 elements: the first leaves 9 rows, which the second sums
//     in blocks too
//   And the one element has the bits of the CPU's fold of the same floats
TEST_F(ReduceTest, ASumWhoseFirstStageLeavesRowsIsBlocksTwice) {
    // Given
    const uint32_t n = (1u << 21) + 4099, window = 64;
    const std::vector<float> x = floatsInNoPattern(n, 362436069u);
    std::string why;
    const glcb::ArrayId array = dev_.createArray(f32, n, x.data(), Home::Texture, &why);
    ASSERT_NE(array, 0u) << why;
    const glcb::Reduction sum = dev_.createReduction(f32, window, {{"x", f32}}, "load_x(i)", {{"x", array}}, &why);
    ASSERT_EQ(sum.stages.size(), 4u) << why;
    // When
    run(sum);
    const float got = firstOf<float>(dev_, sum.result);
    // Then
    const float want = glcb::reduce::folded<float>(n, window, [&](uint32_t i) { return x[i]; }, dev_.caps().textureSize);
    EXPECT_EQ(sum.stages[0].count, 33280u);
    EXPECT_EQ(sum.stages[1].count, 1024u);
    EXPECT_EQ(sum.stages[2].count, 16u);
    EXPECT_EQ(std::memcmp(&got, &want, sizeof got), 0) << got << " on the device, " << want << " on the CPU";
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: unsigned terms are summed exactly, wrapping round
//   Given 1048579 unsigned numbers in no pattern, which is three more than a multiple of every window
//   When they are summed with a window of 64
//   Then the one element is their sum modulo 2^32
TEST_F(ReduceTest, UnsignedTermsAreSummedExactly) {
    // Given
    const uint32_t n = (1u << 20) + 3, window = 64;
    std::vector<uint32_t> x(n);
    uint32_t s = 88172645u, want = 0;
    for (uint32_t i = 0; i < n; ++i) {
        s ^= s << 13, s ^= s >> 17, s ^= s << 5;
        x[i] = s;
        want += s;
    }
    std::string why;
    const glcb::ArrayId array = dev_.createArray(u32, n, x.data(), Home::Texture, &why);
    ASSERT_NE(array, 0u) << why;
    const glcb::Reduction sum = dev_.createReduction(u32, window, {{"x", u32}}, "load_x(i)", {{"x", array}}, &why);
    ASSERT_NE(sum.result, 0u) << why;
    // When
    run(sum);
    const uint32_t got = firstOf<uint32_t>(dev_, sum.result);
    // Then
    EXPECT_EQ(got, want);
    EXPECT_EQ(got, glcb::reduce::folded<uint32_t>(n, window, [&](uint32_t i) { return x[i]; }, dev_.caps().textureSize));
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: a sum leaves out the texels after the last element of its array
//   Given an array of 40000 unsigned numbers and one of 5000, whose textures hold 3 in every texel, also in the
//     ones after the last element: what a driver that does not clear a new texture may leave there
//   When each is summed with a window of 64, the first in blocks of its ten rows and the second in runs
//   Then the sums are 120000 and 15000: three times the elements, and no texel after them
TEST_F(ReduceTest, ASumLeavesOutTheTexelsAfterTheLastElement) {
    // Given
    const uint32_t counts[2] = {40000, 5000}, window = 64;
    std::string why;
    glcb::Reduction sums[2];
    for (int i = 0; i < 2; ++i) {
        const glcb::ArrayId array = dev_.createArray(u32, counts[i], nullptr, Home::Texture, &why);
        ASSERT_NE(array, 0u) << why;
        const glcb::kernel::Fold lies = glcb::kernel::fold(counts[i], dev_.caps().textureSize);
        const std::vector<uint32_t> threes(size_t(lies.width) * lies.rows, 3u);
        ASSERT_GT(threes.size(), counts[i]);
        glBindTexture(GL_TEXTURE_2D, dev_.texture(array));
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, GLsizei(lies.width), GLsizei(lies.rows), GL_RED_INTEGER, GL_UNSIGNED_INT,
                        threes.data());
        sums[i] = dev_.createReduction(u32, window, {{"x", u32}}, "load_x(i)", {{"x", array}}, &why);
        ASSERT_NE(sums[i].result, 0u) << why;
    }
    dev_.invalidate();  // a texture was bound behind the device's back
    ASSERT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    ASSERT_EQ(glcb::reduce::windows(counts[0], window, dev_.caps().textureSize).side, 8u);
    ASSERT_EQ(glcb::reduce::windows(counts[1], window, dev_.caps().textureSize).side, 0u);
    // When
    run(sums[0]);
    run(sums[1]);
    // Then
    EXPECT_EQ(firstOf<uint32_t>(dev_, sums[0].result), 120000u);
    EXPECT_EQ(firstOf<uint32_t>(dev_, sums[1].result), 15000u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: a block that lacks only its last texel is summed without that texel
//   Given unsigned numbers that fill seven rows of their texture and 807 texels of the eighth, so that the
//     block of 8 by 8 that ends there has 63 of them and one texel after the last; every texel holds 3
//   When they are summed with a window of 64
//   Then the sum is three times the elements: the stage asks whether a block is whole about its last texel,
//     and that block is not
TEST_F(ReduceTest, ABlockThatLacksOnlyItsLastTexelIsSummedWithoutIt) {
    // Given
    const uint32_t row = glcb::kernel::fold(1u << 22, dev_.caps().textureSize).width, count = 7 * row + 807, window = 64;
    std::string why;
    const glcb::ArrayId array = dev_.createArray(u32, count, nullptr, Home::Texture, &why);
    ASSERT_NE(array, 0u) << why;
    const std::vector<uint32_t> threes(size_t(row) * 8, 3u);
    glBindTexture(GL_TEXTURE_2D, dev_.texture(array));
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, GLsizei(row), 8, GL_RED_INTEGER, GL_UNSIGNED_INT, threes.data());
    dev_.invalidate();  // a texture was bound behind the device's back
    ASSERT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    const glcb::Reduction sum = dev_.createReduction(u32, window, {{"x", u32}}, "load_x(i)", {{"x", array}}, &why);
    ASSERT_NE(sum.result, 0u) << why;
    const glcb::reduce::Windows blocks = glcb::reduce::windows(count, window, dev_.caps().textureSize);
    ASSERT_EQ(blocks.side, 8u);
    ASSERT_EQ(blocks.row, row);
    ASSERT_EQ((count - 7 * row) % 8, 7u);  // the last element is the block's last but one
    // When
    run(sum);
    // Then
    EXPECT_EQ(firstOf<uint32_t>(dev_, sum.result), 3u * count);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: an array too large for rows of 4096 is summed in blocks of its rows of 8192
//   Given a device held to textures of 8192 a side, and 33554433 floats in no pattern: one more than 8192 rows of
//     4096 hold, so they lie in 4097 rows of 8192
//   When they are summed with a window of 64
//   Then the sum has the bits of the CPU's fold for textures of 8192 a side
//   And not those of the fold where a texture may be 16384 tall and the rows stay 4096, which the CPU shows to
//     be other bits
//   And the last texel of the texture's second row is element 16383: the rows are 8192 long on the driver too
TEST_F(ReduceTest, AnArrayTooLargeForRowsOf4096IsSummedInItsRowsOf8192) {
    // Given
    const uint32_t side = 8192, n = 4096u * side + 1, window = 64;
    glcb::Device held(glcb::angle::api([](const char* name) { return eglGetProcAddress(name); }), side);
    ASSERT_EQ(held.caps().textureSize, side) << "this context's textures are smaller than the case needs";
    ASSERT_EQ(glcb::kernel::fold(n, side).width, 8192u);
    ASSERT_EQ(glcb::kernel::fold(n, side).rows, 4097u);
    const std::vector<float> x = floatsInNoPattern(n, 3);
    const float want = glcb::reduce::folded<float>(n, window, [&](uint32_t i) { return x[i]; }, side);
    const float inRowsOf4096 = glcb::reduce::folded<float>(n, window, [&](uint32_t i) { return x[i]; }, 16384);
    ASSERT_NE(std::memcmp(&want, &inRowsOf4096, sizeof want), 0) << "these floats do not tell the two orders apart";
    std::string why;
    const glcb::ArrayId array = held.createArray(f32, n, x.data(), Home::Texture, &why);
    ASSERT_NE(array, 0u) << why;
    const glcb::Reduction sum = held.createReduction(f32, window, {{"x", f32}}, "load_x(i)", {{"x", array}}, &why);
    ASSERT_NE(sum.result, 0u) << why;
    // When
    glcb::PassDesc pass;
    pass.raster = false;
    glcb::CommandBuffer cb(held.caps().uboAlign);
    cb.reduce(sum);
    held.submit(pass, cb);
    // Then
    const float got = firstOf<float>(held, sum.result);
    EXPECT_EQ(std::memcmp(&got, &want, sizeof got), 0) << got << " against " << want;
    EXPECT_EQ(texelOf<float>(held, array, 8191, 1), x[16383]);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: the one element a sum ends in is a scalar the next kernel gathers
//   Given 300 floats, element i being i + 1, and their sum on the device, 45150
//   When a kernel divides every element by that sum, gathered at index 0, in the same pass as the stages
//   Then element i is (i + 1) / 45150 as the CPU divides it, and nothing came back to the CPU in between
TEST_F(ReduceTest, TheOneElementASumEndsInIsAScalarTheNextKernelGathers) {
    // Given
    const uint32_t n = 300, window = 64;
    std::vector<float> x(n);
    for (uint32_t i = 0; i < n; ++i) x[i] = float(i + 1);
    std::string why;
    const glcb::ArrayId array = dev_.createArray(f32, n, x.data(), Home::Texture, &why);
    const glcb::ArrayId shares = dev_.createArray(f32, n, nullptr, Home::Texture, &why);
    ASSERT_TRUE(array && shares) << why;
    const glcb::Reduction sum = dev_.createReduction(f32, window, {{"x", f32}}, "load_x(i)", {{"x", array}}, &why);
    ASSERT_NE(sum.result, 0u) << why;
    glcb::kernel::Kernel share;
    share.name = "share";
    share.in = {{"x", f32}};
    share.out = {{"y", f32}};
    share.gather = {{"total", f32}};
    share.body = "s.y = s.x / load_total(0);";
    glcb::kernel::Layout layout;
    layout.in = layout.out = {Home::Texture};
    const glcb::ComputePipelineId pipeline = dev_.createComputePipeline(glcb::kernel::Program{{&share}}, layout, &why);
    const glcb::BindGroupId group = dev_.createBindGroup(pipeline, {{"x", array}}, {{"y", shares}}, {{"total", sum.result}}, &why);
    ASSERT_NE(group, 0u) << why;
    // When
    glcb::PassDesc pass;
    pass.raster = false;
    glcb::CommandBuffer cb(dev_.caps().uboAlign);
    cb.reduce(sum);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(n, 1);
    dev_.submit(pass, cb);
    // Then
    EXPECT_EQ(firstOf<float>(dev_, sum.result), 45150.0f);
    EXPECT_EQ(firstOf<float>(dev_, shares), 1.0f / 45150.0f);
    EXPECT_EQ(dev_.gatherCopies(), 0u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: what a kernel over buffers just wrote is summed in the same pass
//   Given 1000 uints in a buffer, a kernel that numbers them 3 * gid + 5, and a reduction of that buffer
//   When the kernel and then the reduction are submitted in one pass, and then once more
//   Then the sum is 1503500 both times
//   And the buffer was copied into its texture once a pass: it was written before each sum
TEST_F(ReduceTest, WhatAKernelOverBuffersJustWroteIsSummedInTheSamePass) {
    // Given
    const uint32_t n = 1000;
    std::string why;
    const glcb::ArrayId ids = dev_.createArray(u32, n, nullptr, Home::Buffer, &why);
    glcb::kernel::Kernel number;
    number.name = "number";
    number.out = {{"id", u32}};
    number.body = "s.id = uint(gid) * 3u + 5u;";
    glcb::kernel::Layout layout;
    layout.out = {Home::Buffer};
    const glcb::ComputePipelineId pipeline = dev_.createComputePipeline(glcb::kernel::Program{{&number}}, layout, &why);
    const glcb::BindGroupId group = dev_.createBindGroup(pipeline, {}, {{"id", ids}}, &why);
    ASSERT_NE(group, 0u) << why;
    const glcb::Reduction sum = dev_.createReduction(u32, 16, {{"id", u32}}, "load_id(i)", {{"id", ids}}, &why);
    ASSERT_EQ(sum.stages.size(), 3u) << why;
    glcb::PassDesc pass;
    pass.raster = false;
    glcb::CommandBuffer cb(dev_.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(n, 1);
    cb.reduce(sum);
    // When
    dev_.submit(pass, cb);
    const uint32_t first = firstOf<uint32_t>(dev_, sum.result);
    dev_.submit(pass, cb);
    const uint32_t second = firstOf<uint32_t>(dev_, sum.result);
    // Then
    EXPECT_EQ(first, 1503500u);
    EXPECT_EQ(second, 1503500u);
    EXPECT_EQ(dev_.gatherCopies(), 2u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: a reduction recorded twice sums the terms as they are each time
//   Given 100 floats, element i being i + 1, a reduction of them, and a kernel that doubles them into a second array
//     and a reduction of that one
//   When one pass records the first sum, the doubling and the second sum
//   Then the first result is 5050 and the second 10100
TEST_F(ReduceTest, TwoReductionsInAPassEachSumTheirOwnTerms) {
    // Given
    const uint32_t n = 100;
    std::vector<float> x(n);
    for (uint32_t i = 0; i < n; ++i) x[i] = float(i + 1);
    std::string why;
    const glcb::ArrayId once = dev_.createArray(f32, n, x.data(), Home::Texture, &why);
    const glcb::ArrayId twice = dev_.createArray(f32, n, nullptr, Home::Texture, &why);
    ASSERT_TRUE(once && twice) << why;
    glcb::kernel::Kernel dbl;
    dbl.name = "dbl";
    dbl.in = {{"x", f32}};
    dbl.out = {{"y", f32}};
    dbl.body = "s.y = s.x * 2.0;";
    glcb::kernel::Layout layout;
    layout.in = layout.out = {Home::Texture};
    const glcb::ComputePipelineId pipeline = dev_.createComputePipeline(glcb::kernel::Program{{&dbl}}, layout, &why);
    const glcb::BindGroupId group = dev_.createBindGroup(pipeline, {{"x", once}}, {{"y", twice}}, &why);
    ASSERT_NE(group, 0u) << why;
    const glcb::Reduction sumOnce = dev_.createReduction(f32, 8, {{"x", f32}}, "load_x(i)", {{"x", once}}, &why);
    const glcb::Reduction sumTwice = dev_.createReduction(f32, 8, {{"x", f32}}, "load_x(i)", {{"x", twice}}, &why);
    ASSERT_TRUE(sumOnce.result && sumTwice.result) << why;
    // When
    glcb::PassDesc pass;
    pass.raster = false;
    glcb::CommandBuffer cb(dev_.caps().uboAlign);
    cb.reduce(sumOnce);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(n, 1);
    cb.reduce(sumTwice);
    dev_.submit(pass, cb);
    // Then
    EXPECT_EQ(firstOf<float>(dev_, sumOnce.result), 5050.0f);
    EXPECT_EQ(firstOf<float>(dev_, sumTwice.result), 10100.0f);
    EXPECT_EQ(dev_.gatherCopies(), 0u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

}  // namespace
