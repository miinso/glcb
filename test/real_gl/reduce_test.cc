// Feature: the stages of glcb/reduce.h on a real GLES 3.0 driver with WebGL2's
// rules on: a sum taken on the device, stage after stage, is the one the CPU
// folds, and the one element it ends in is a scalar a later kernel gathers.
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

// The first element of an array of one lane that lives in a texture.
template <class T>
T firstOf(const glcb::Device& dev, glcb::ArrayId array) {
    T lanes[4] = {};
    GLuint f = 0;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dev.texture(array), 0);
    const bool floats = std::is_floating_point<T>::value;
    glReadPixels(0, 0, 1, 1, floats ? GL_RGBA : GL_RGBA_INTEGER, floats ? GL_FLOAT : GL_UNSIGNED_INT, lanes);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &f);
    return lanes[0];
}

// A sum on the device: the first stage takes `term` over the gathered arrays,
// every later stage sums the one before. All its arrays live in textures.
struct Sum {
    Sum(glcb::Device& dev, Type type, uint32_t count, uint32_t window, const std::vector<glcb::kernel::Var>& gather,
        const std::string& term, const std::vector<glcb::Bind>& from) {
        const glcb::kernel::Kernel first = glcb::reduce::stage("first", type, gather, term, window);
        const glcb::kernel::Kernel later = glcb::reduce::sumStage("later", type, window);
        glcb::kernel::Layout layout;
        layout.out = {Home::Texture};
        pipelines = {dev.createComputePipeline(glcb::kernel::Program{{&first}}, layout, &why),
                     dev.createComputePipeline(glcb::kernel::Program{{&later}}, layout, &why)};
        sizes = glcb::reduce::stages(count, window);
        for (size_t s = 0; s < sizes.size(); ++s) {
            arrays.push_back(dev.createArray(type, sizes[s], nullptr, Home::Texture, &why));
            const std::vector<glcb::Bind> part{{"part", s == 0 ? 0u : arrays[s - 1]}};
            groups.push_back(dev.createBindGroup(pipelines[s == 0 ? 0 : 1], {}, {{"sum", arrays[s]}}, s == 0 ? from : part, &why));
            if (!groups.back()) return;
        }
        ok = true;
    }
    // One dispatch per stage.
    void record(glcb::CommandBuffer& cb) const {
        for (size_t s = 0; s < sizes.size(); ++s) {
            cb.setComputePipeline(pipelines[s == 0 ? 0 : 1]);
            cb.setBindGroup(groups[s]);
            cb.dispatch(sizes[s], 1);
        }
    }
    glcb::ArrayId result() const { return arrays.back(); }

    bool ok = false;
    std::string why;
    std::vector<glcb::ComputePipelineId> pipelines;
    std::vector<uint32_t> sizes;
    std::vector<glcb::ArrayId> arrays;
    std::vector<glcb::BindGroupId> groups;
};

class ReduceTest : public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_TRUE(context_.ok()) << context_.error();
        ASSERT_TRUE(dev_.profile().floatTargets);
    }
    void run(const Sum& sum) {
        glcb::PassDesc pass;
        pass.raster = false;
        glcb::CommandBuffer cb(dev_.caps().uboAlign);
        sum.record(cb);
        dev_.submit(pass, cb);
    }
    realgl::Headless context_{/*webglCompatible=*/true, 64, 64};
    glcb::Device dev_{glcb::angle::api([](const char* name) { return eglGetProcAddress(name); })};
};

// Scenario: floats summed on the device are the floats folded on the CPU, to the bit
//   Given 100000 floats in no pattern, in a texture of many rows, and a window of 64
//   When the three stages are dispatched, leaving 1563, 25 and 1 elements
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
    const Sum sum(dev_, f32, n, window, {{"x", f32}}, "load_x(i)", {{"x", array}});
    ASSERT_TRUE(sum.ok) << sum.why;
    ASSERT_EQ(sum.sizes, (std::vector<uint32_t>{1563, 25, 1}));
    // When
    run(sum);
    const float got = firstOf<float>(dev_, sum.result());
    // Then
    const float want = glcb::reduce::folded<float>(n, window, [&](uint32_t i) { return x[i]; });
    float plain = 0.0f;
    for (const float v : x) plain += v;
    EXPECT_EQ(std::memcmp(&got, &want, sizeof got), 0) << got << " on the device, " << want << " on the CPU";
    EXPECT_NE(want, plain);
    EXPECT_EQ(dev_.gatherCopies(), 0u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: a dot product is a sum whose first stage multiplies
//   Given two arrays of 5000 floats in no pattern and a window of 16
//   When a sum whose terms are their products is dispatched
//   Then the one element is the CPU's fold of the products, each rounded to a float before it is added
TEST_F(ReduceTest, ADotProductIsASumWhoseFirstStageMultiplies) {
    // Given
    const uint32_t n = 5000, window = 16;
    const std::vector<float> a = floatsInNoPattern(n, 7u), b = floatsInNoPattern(n, 99u);
    std::string why;
    const glcb::ArrayId arrayA = dev_.createArray(f32, n, a.data(), Home::Texture, &why);
    const glcb::ArrayId arrayB = dev_.createArray(f32, n, b.data(), Home::Texture, &why);
    ASSERT_TRUE(arrayA && arrayB) << why;
    const Sum dot(dev_, f32, n, window, {{"a", f32}, {"b", f32}}, "load_a(i) * load_b(i)", {{"a", arrayA}, {"b", arrayB}});
    ASSERT_TRUE(dot.ok) << dot.why;
    // When
    run(dot);
    const float got = firstOf<float>(dev_, dot.result());
    // Then
    const float want = glcb::reduce::folded<float>(n, window, [&](uint32_t i) {
        const volatile float product = a[i] * b[i];  // rounded here, not carried into the addition
        return float(product);
    });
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
    const Sum sum(dev_, u32, n, window, {{"x", u32}}, "load_x(i)", {{"x", array}});
    ASSERT_TRUE(sum.ok) << sum.why;
    // When
    run(sum);
    const uint32_t got = firstOf<uint32_t>(dev_, sum.result());
    // Then
    EXPECT_EQ(got, want);
    EXPECT_EQ(got, glcb::reduce::folded<uint32_t>(n, window, [&](uint32_t i) { return x[i]; }));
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
    const Sum sum(dev_, f32, n, window, {{"x", f32}}, "load_x(i)", {{"x", array}});
    ASSERT_TRUE(sum.ok) << sum.why;
    glcb::kernel::Kernel share;
    share.name = "share";
    share.in = {{"x", f32}};
    share.out = {{"y", f32}};
    share.gather = {{"total", f32}};
    share.body = "s.y = s.x / load_total(0);";
    glcb::kernel::Layout layout;
    layout.in = layout.out = {Home::Texture};
    const glcb::ComputePipelineId pipeline = dev_.createComputePipeline(glcb::kernel::Program{{&share}}, layout, &why);
    const glcb::BindGroupId group = dev_.createBindGroup(pipeline, {{"x", array}}, {{"y", shares}}, {{"total", sum.result()}}, &why);
    ASSERT_NE(group, 0u) << why;
    // When
    glcb::PassDesc pass;
    pass.raster = false;
    glcb::CommandBuffer cb(dev_.caps().uboAlign);
    sum.record(cb);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(n, 1);
    dev_.submit(pass, cb);
    // Then
    EXPECT_EQ(firstOf<float>(dev_, sum.result()), 45150.0f);
    EXPECT_EQ(firstOf<float>(dev_, shares), 1.0f / 45150.0f);
    EXPECT_EQ(dev_.gatherCopies(), 0u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

}  // namespace
