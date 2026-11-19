// Feature: a sum the device folds on its own. Device::createReduction makes
// the stages of glcb/reduce.h, an array and a bind group for each, and
// CommandBuffer::reduce records them: a draw per stage, nothing uploaded and
// nothing read back.
#include "glcb/glcb.h"

#include "test/gl_test.h"

#include <cstdint>
#include <string>
#include <vector>

namespace {

using glcb::kernel::Home;
using glcb::kernel::Scalar;
using glcb::kernel::Type;
using gltest::calls;
using gltest::inOrder;
using gltest::js;
using gltest::trace;
using gltest::uploaded;

const Type f32{Scalar::F32, 1}, u32{Scalar::U32, 1};

// The uint that starts at byte `at` of an upload.
uint32_t uintAt(const std::vector<int>& bytes, size_t at) {
    if (at + 4 > bytes.size()) return ~0u;
    return uint32_t(bytes[at]) | uint32_t(bytes[at + 1]) << 8 | uint32_t(bytes[at + 2]) << 16 | uint32_t(bytes[at + 3]) << 24;
}

class ReductionTest : public gltest::GlTest {
protected:
    glcb::PassDesc compute() {
        glcb::PassDesc d;
        d.raster = false;
        return d;
    }
};

// Scenario: a reduction owns an array and a bind group for every stage
//   Given 100000 floats in a texture, which are 49 rows of 2048
//   When a reduction of them is created with a window of 64
//   Then it has three stages, of 1792, 28 and 1 elements: 256 blocks of 8 by 8 for every 8 rows, then runs
//   And each stage's array is a new float texture of that many texels, with a framebuffer over it
//   And the result is the last of them: one float that lives in a texture
//   And two programs were built: the first stage's, and the one the later stages share
TEST_F(ReductionTest, AReductionOwnsAnArrayAndABindGroupForEveryStage) {
    // Given
    glcb::Device dev;
    const glcb::ArrayId x = dev.createArray(f32, 100000, nullptr, Home::Texture);
    const size_t from = g_log.size();
    std::string why;

    // When
    const glcb::Reduction sum = dev.createReduction(f32, 64, {{"x", f32}}, "load_x(i)", {{"x", x}}, &why);

    // Then
    ASSERT_EQ(sum.stages.size(), 3u) << why;
    EXPECT_EQ(sum.stages[0].count, 1792u);
    EXPECT_EQ(sum.stages[1].count, 28u);
    EXPECT_EQ(sum.stages[2].count, 1u);
    EXPECT_TRUE(inOrder({
        js("gl.texStorage2D", GL_TEXTURE_2D, 1, GL_R32F, 2048, 1),
        js("gl.framebufferTexture2D", GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, "T[81]", 0),
        js("gl.texStorage2D", GL_TEXTURE_2D, 1, GL_R32F, 32, 1),
        js("gl.framebufferTexture2D", GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, "T[82]", 0),
        js("gl.texStorage2D", GL_TEXTURE_2D, 1, GL_R32F, 1, 1),
        js("gl.framebufferTexture2D", GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, "T[83]", 0),
    }, from)) << trace(from);
    EXPECT_EQ(calls("gl.texStorage2D", from), 3) << trace(from);
    EXPECT_EQ(calls("F[", from), 3) << trace(from);
    EXPECT_EQ(dev.home(sum.result), Home::Texture);
    EXPECT_EQ(dev.texture(sum.result), 83u);
    EXPECT_EQ(dev.bytes(sum.result), 4u);
    EXPECT_EQ(calls("gl.linkProgram", from), 2) << trace(from);
    EXPECT_EQ(sum.stages[1].pipeline, sum.stages[2].pipeline);
    EXPECT_NE(sum.stages[0].pipeline, sum.stages[1].pipeline);
}

// Scenario: the stages are built with the window and the term that were asked for
//   Given 100000 floats in a texture, which are 49 rows of 2048
//   When a reduction of twice each of them is created with a window of 64
//   Then one shader folds the 64 terms of a block of 8 by 8 of those rows, twice a float each, guarded by how
//     many floats there are
//   And another folds a run of 64 elements of the stage before, which left one row
TEST_F(ReductionTest, TheStagesAreBuiltWithTheWindowAndTheTermAskedFor) {
    // Given
    glcb::Device dev;
    const glcb::ArrayId x = dev.createArray(f32, 100000, nullptr, Home::Texture);
    std::string why;

    // When
    const glcb::Reduction sum = dev.createReduction(f32, 64, {{"x", f32}}, "load_x(i) * 2.0", {{"x", x}}, &why);

    // Then
    ASSERT_NE(sum.result, 0u) << why;
    const auto shadersWith = [](const std::string& text) {
        int n = 0;
        for (const std::string& source : g_gl.sources) n += source.find(text) != std::string::npos;
        return n;
    };
    EXPECT_EQ(shadersWith("int bx = gid & 255, by = gid >> 8;"), 1);
    EXPECT_EQ(shadersWith("int i = ((by * 8 + dy) << 11) + bx * 8 + dx;"), 1);
    EXPECT_EQ(shadersWith("for (int k = 0; k < 64; ++k)"), 1);
    EXPECT_EQ(shadersWith("int i = gid * 64 + k;"), 1);
    EXPECT_EQ(shadersWith("if (i < size_x()) s.sum += load_x(i) * 2.0;"), 1);
    EXPECT_EQ(shadersWith("if (i < size_part()) s.sum += load_part(i);"), 1);
}

// Scenario: a sum over many rows is blocks while the stages leave rows, and runs after
//   Given 4194304 floats in a texture, which are 2048 rows of 2048
//   When a reduction of them is created with a window of 64
//   Then it has four stages, of 65536, 1024, 16 and 1 elements
//   And three programs were built: the first stage's blocks of the floats, the second's blocks of the 32 rows
//     the first left, and the runs the last two share
//   And each of the block programs asks once whether its block is whole, of the last texel of the block
//   And the stages' arrays are 32 rows of 2048, then one row each
TEST_F(ReductionTest, ASumOverManyRowsIsBlocksWhileTheStagesLeaveRows) {
    // Given
    glcb::Device dev;
    const glcb::ArrayId x = dev.createArray(f32, 1u << 22, nullptr, Home::Texture);
    const size_t from = g_log.size();
    const size_t shaders = g_gl.sources.size();
    std::string why;

    // When
    const glcb::Reduction sum = dev.createReduction(f32, 64, {{"x", f32}}, "load_x(i)", {{"x", x}}, &why);

    // Then
    ASSERT_EQ(sum.stages.size(), 4u) << why;
    EXPECT_EQ(sum.stages[0].count, 65536u);
    EXPECT_EQ(sum.stages[1].count, 1024u);
    EXPECT_EQ(sum.stages[2].count, 16u);
    EXPECT_EQ(sum.stages[3].count, 1u);
    EXPECT_EQ(calls("gl.linkProgram", from), 3) << trace(from);
    EXPECT_NE(sum.stages[0].pipeline, sum.stages[1].pipeline);
    EXPECT_NE(sum.stages[1].pipeline, sum.stages[2].pipeline);
    EXPECT_EQ(sum.stages[2].pipeline, sum.stages[3].pipeline);
    const auto shadersWith = [&](const std::string& text, const std::string& too) {
        int n = 0;
        for (size_t i = shaders; i < g_gl.sources.size(); ++i)
            n += g_gl.sources[i].find(text) != std::string::npos && g_gl.sources[i].find(too) != std::string::npos;
        return n;
    };
    const std::string block = "int i = ((by * 8 + dy) << 11) + bx * 8 + dx;", run = "int i = gid * 64 + k;";
    EXPECT_EQ(shadersWith(block, "if (i < size_x()) s.sum += load_x(i);"), 1);
    EXPECT_EQ(shadersWith(block, "if (i < size_part()) s.sum += load_part(i);"), 1);
    EXPECT_EQ(shadersWith(block, "if (((by * 8 + 7) << 11) + bx * 8 + 7 < size_x()) {"), 1);
    EXPECT_EQ(shadersWith(block, "if (((by * 8 + 7) << 11) + bx * 8 + 7 < size_part()) {"), 1);
    EXPECT_EQ(shadersWith(run, "bx * 8 + 7 <"), 0);
    EXPECT_EQ(shadersWith(run, "if (i < size_part()) s.sum += load_part(i);"), 1);
    EXPECT_EQ(shadersWith(run, "load_x(i)"), 0);
    EXPECT_TRUE(inOrder({
        js("gl.texStorage2D", GL_TEXTURE_2D, 1, GL_R32F, 2048, 32),
        js("gl.texStorage2D", GL_TEXTURE_2D, 1, GL_R32F, 1024, 1),
        js("gl.texStorage2D", GL_TEXTURE_2D, 1, GL_R32F, 16, 1),
        js("gl.texStorage2D", GL_TEXTURE_2D, 1, GL_R32F, 1, 1),
    }, from)) << trace(from);
}

// Scenario: reducing is a draw per stage, each sampling what the stage before drew
//   Given a reduction of 100000 floats in a texture, with a window of 64
//   When it is recorded and submitted in a compute pass
//   Then the first stage's program draws a triangle into the first stage's framebuffer, sampling the floats
//   And the later stages' program draws into the second sampling the first, and into the third sampling the second
//   And those are all the draws, and the canvas is bound again when the pass ends
TEST_F(ReductionTest, ReducingIsADrawPerStageEachSamplingTheStageBefore) {
    // Given
    glcb::Device dev;
    const glcb::ArrayId x = dev.createArray(f32, 100000, nullptr, Home::Texture);
    const glcb::Reduction sum = dev.createReduction(f32, 64, {{"x", f32}}, "load_x(i)", {{"x", x}});
    ASSERT_EQ(sum.stages.size(), 3u);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.reduce(sum);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        "gl.useProgram(P[100]);",
        js("gl.bindTexture", GL_TEXTURE_2D, "T[80]"),
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[60]"),
        "gl.viewport(0,0,2048,1);",
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
        "gl.useProgram(P[101]);",
        js("gl.bindTexture", GL_TEXTURE_2D, "T[81]"),
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[61]"),
        "gl.viewport(0,0,32,1);",
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
        js("gl.bindTexture", GL_TEXTURE_2D, "T[82]"),
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[62]"),
        "gl.viewport(0,0,1,1);",
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[0]"),
    }, from)) << trace(from);
    EXPECT_EQ(calls("gl.drawArrays", from), 3) << trace(from);
    EXPECT_EQ(calls("gl.useProgram", from), 2) << trace(from);
}

// Scenario: each stage is launched over the elements it leaves
//   Given a reduction of 100000 floats with a window of 64
//   When it is submitted
//   Then the frame's uniforms hold three launches, of 1792, 28 and 1 elements, each as one row of that many
TEST_F(ReductionTest, EachStageIsLaunchedOverTheElementsItLeaves) {
    // Given
    glcb::Device dev;
    const glcb::ArrayId x = dev.createArray(f32, 100000, nullptr, Home::Texture);
    const glcb::Reduction sum = dev.createReduction(f32, 64, {{"x", f32}}, "load_x(i)", {{"x", x}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.reduce(sum);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    const std::vector<int> bytes = uploaded(from);
    const size_t step = size_t(dev.caps().uboAlign);
    EXPECT_EQ(uintAt(bytes, 0), 1792u);
    EXPECT_EQ(uintAt(bytes, 8), 1792u);
    EXPECT_EQ(uintAt(bytes, step), 28u);
    EXPECT_EQ(uintAt(bytes, step + 8), 28u);
    EXPECT_EQ(uintAt(bytes, 2 * step), 1u);
    EXPECT_EQ(uintAt(bytes, 2 * step + 8), 1u);
}

// Scenario: a sum on the device moves no numbers between the CPU and the driver
//   Given a reduction of floats that live in a texture
//   When it is submitted twice
//   Then no texture was uploaded to, no pixel was read, and no gathered array was copied
TEST_F(ReductionTest, ASumOnTheDeviceMovesNoNumbersBetweenTheCpuAndTheDriver) {
    // Given
    glcb::Device dev;
    const glcb::ArrayId x = dev.createArray(f32, 100000, nullptr, Home::Texture);
    const glcb::Reduction sum = dev.createReduction(f32, 64, {{"x", f32}}, "load_x(i)", {{"x", x}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.reduce(sum);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);
    dev.submit(compute(), cb);

    // Then
    EXPECT_EQ(calls("gl.drawArrays", from), 6) << trace(from);
    EXPECT_EQ(calls("gl.texSubImage2D", from), 0) << trace(from);
    EXPECT_EQ(calls("gl.texImage2D", from), 0) << trace(from);
    EXPECT_EQ(calls("gl.readPixels", from), 0) << trace(from);
    EXPECT_EQ(calls("gl.getBufferSubData", from), 0) << trace(from);
    EXPECT_EQ(dev.gatherCopies(), 0u);
}

// Scenario: a stage of a reduction is a dispatch the device drew
//   Given a sum of 100000 floats in windows of 64, which takes three stages
//   When it is submitted twice
//   Then the device has drawn six dispatches
TEST_F(ReductionTest, AStageOfAReductionIsADispatchTheDeviceDrew) {
    // Given
    glcb::Device dev;
    const glcb::ArrayId x = dev.createArray(f32, 100000, nullptr, Home::Texture);
    const glcb::Reduction sum = dev.createReduction(f32, 64, {{"x", f32}}, "load_x(i)", {{"x", x}});
    ASSERT_EQ(sum.stages.size(), 3u);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.reduce(sum);

    // When
    dev.submit(compute(), cb);
    dev.submit(compute(), cb);

    // Then
    EXPECT_EQ(dev.dispatches(), 6u);
}

// Scenario: terms that live in a buffer are copied into their texture when they were written
//   Given a reduction of 100 uints that live in a buffer
//   When it is submitted twice, the buffer is said to have been written, and it is submitted again
//   Then the device has copied the buffer twice: before the first sum and after the write
TEST_F(ReductionTest, TermsInABufferAreCopiedWhenTheyWereWritten) {
    // Given
    glcb::Device dev;
    const glcb::ArrayId x = dev.createArray(u32, 100);
    std::string why;
    const glcb::Reduction sum = dev.createReduction(u32, 16, {{"x", u32}}, "load_x(i)", {{"x", x}}, &why);
    ASSERT_EQ(sum.stages.size(), 2u) << why;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.reduce(sum);

    // When
    dev.submit(compute(), cb);
    dev.submit(compute(), cb);
    dev.wrote(x);
    dev.submit(compute(), cb);

    // Then
    EXPECT_EQ(dev.gatherCopies(), 2u);
}

// Scenario: a term of two arrays is counted by the first of them
//   Given 100 floats and 7 floats, both in textures
//   When a reduction whose term multiplies them is created with a window of 4, first with x named first and then y
//   Then the first has stages of 25, 7, 2 and 1 elements: it runs over the 100
//   And the second has stages of 2 and 1: it runs over the 7
//   And the first stage's draw samples both arrays, on units 0 and 1
TEST_F(ReductionTest, ATermOfTwoArraysIsCountedByTheFirstOfThem) {
    // Given
    glcb::Device dev;
    const glcb::ArrayId x = dev.createArray(f32, 100, nullptr, Home::Texture);
    const glcb::ArrayId y = dev.createArray(f32, 7, nullptr, Home::Texture);
    std::string why;

    // When
    const glcb::Reduction overX =
        dev.createReduction(f32, 4, {{"x", f32}, {"y", f32}}, "load_x(i) * load_y(i % 7)", {{"y", y}, {"x", x}}, &why);
    const glcb::Reduction overY =
        dev.createReduction(f32, 4, {{"y", f32}, {"x", f32}}, "load_x(i) * load_y(i)", {{"y", y}, {"x", x}}, &why);

    // Then
    ASSERT_EQ(overX.stages.size(), 4u) << why;
    EXPECT_EQ(overX.stages[0].count, 25u);
    EXPECT_EQ(overX.stages[1].count, 7u);
    EXPECT_EQ(overX.stages[2].count, 2u);
    EXPECT_EQ(overX.stages[3].count, 1u);
    ASSERT_EQ(overY.stages.size(), 2u) << why;
    EXPECT_EQ(overY.stages[0].count, 2u);
    EXPECT_EQ(overY.stages[1].count, 1u);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.reduce(overX);
    const size_t from = g_log.size();
    dev.submit(compute(), cb);
    EXPECT_TRUE(inOrder({
        js("gl.bindTexture", GL_TEXTURE_2D, "T[80]"),
        js("gl.activeTexture", GL_TEXTURE0 + 1),
        js("gl.bindTexture", GL_TEXTURE_2D, "T[81]"),
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
    }, from)) << trace(from);
}

// Scenario: no more terms than a window are summed in one stage
//   Given 64 uints in a texture, and then none at all in a buffer
//   When a reduction of each is created with a window of 64
//   Then each has one stage of one element, which is its result
//   And only the first stage's program was built: no later stage needs one
TEST_F(ReductionTest, NoMoreTermsThanAWindowAreSummedInOneStage) {
    // Given
    glcb::Device dev;
    const glcb::ArrayId window = dev.createArray(u32, 64, nullptr, Home::Texture);
    const glcb::ArrayId nothing = dev.createArray(u32, 0);
    const size_t from = g_log.size();
    std::string why;

    // When
    const glcb::Reduction one = dev.createReduction(u32, 64, {{"x", u32}}, "load_x(i)", {{"x", window}}, &why);
    const glcb::Reduction none = dev.createReduction(u32, 64, {{"x", u32}}, "load_x(i)", {{"x", nothing}}, &why);

    // Then
    ASSERT_EQ(one.stages.size(), 1u) << why;
    ASSERT_EQ(none.stages.size(), 1u) << why;
    EXPECT_EQ(one.stages[0].count, 1u);
    EXPECT_EQ(none.stages[0].count, 1u);
    EXPECT_NE(one.result, 0u);
    EXPECT_NE(none.result, 0u);
    EXPECT_NE(one.result, none.result);
    EXPECT_EQ(dev.bytes(one.result), 4u);
    EXPECT_EQ(calls("gl.linkProgram", from), 1) << trace(from);
}

// Scenario: a reduction leaves its last stage set, and what is recorded after it is not disturbed
//   Given a reduction of two stages, and a kernel that divides an array by the result
//   When the reduction and then that kernel's pipeline, group and dispatch are recorded and submitted
//   Then the kernel's draw comes after the two of the reduction, sampling the result's texture
TEST_F(ReductionTest, AKernelRecordedAfterAReductionGathersItsResult) {
    // Given
    glcb::Device dev;
    const glcb::ArrayId x = dev.createArray(f32, 300, nullptr, Home::Texture);
    const glcb::ArrayId y = dev.createArray(f32, 300, nullptr, Home::Texture);
    const glcb::Reduction sum = dev.createReduction(f32, 64, {{"x", f32}}, "load_x(i)", {{"x", x}});
    ASSERT_EQ(sum.stages.size(), 2u);
    glcb::kernel::Kernel k;
    k.name = "share";
    k.in = {{"x", f32}};
    k.gather = {{"total", f32}};
    k.out = {{"y", f32}};
    k.body = "s.y = s.x / load_total(0);";
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(glcb::kernel::Program{{&k}}, glcb::kernel::Layout{});
    std::string why;
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {{"x", x}}, {{"y", y}}, {{"total", sum.result}}, &why);
    ASSERT_NE(group, 0u) << why;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.reduce(sum);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(300, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
        "gl.useProgram(P[102]);",
        js("gl.bindTexture", GL_TEXTURE_2D, "T[" + std::to_string(dev.texture(sum.result)) + "]"),
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
    }, from)) << trace(from);
    EXPECT_EQ(calls("gl.drawArrays", from), 3) << trace(from);
}

// Scenario: a sum of floats is refused where floats cannot be drawn into
//   Given a context without EXT_color_buffer_float
//   When a reduction of floats is created, and one of uints
//   Then the first has no stages and no result, the reason names what is missing, and nothing was made for it
//   And the second is made
TEST_F(ReductionTest, ASumOfFloatsIsRefusedWhereFloatsCannotBeDrawnInto) {
    // Given
    g_gl.colorBufferFloat = false;
    glcb::Device dev;
    const glcb::ArrayId x = dev.createArray(f32, 100);
    const glcb::ArrayId n = dev.createArray(u32, 100);
    const size_t from = g_log.size();
    std::string why;

    // When
    const glcb::Reduction floats = dev.createReduction(f32, 16, {{"x", f32}}, "load_x(i)", {{"x", x}}, &why);
    const size_t afterFloats = g_log.size();
    const glcb::Reduction silent = dev.createReduction(f32, 16, {{"x", f32}}, "load_x(i)", {{"x", x}});
    const glcb::Reduction uints = dev.createReduction(u32, 16, {{"n", u32}}, "load_n(i)", {{"n", n}});

    // Then
    EXPECT_TRUE(floats.stages.empty());
    EXPECT_EQ(floats.result, 0u);
    EXPECT_TRUE(silent.stages.empty());
    EXPECT_NE(why.find("EXT_color_buffer_float"), std::string::npos) << why;
    EXPECT_EQ(afterFloats, from) << trace(from);
    EXPECT_EQ(uints.stages.size(), 2u);
    EXPECT_NE(uints.result, 0u);
}

// Scenario: a reduction is refused unless every array of its term is bound, to an array of its type
//   Given 100 floats and 100 uints
//   When a reduction of a term over x and y is created with y left out, with a name the term does not have,
//     with x bound to no array, and with y bound to the uints
//   Then each is refused with its reason, and nothing was made for any of them
TEST_F(ReductionTest, AReductionIsRefusedUnlessEveryArrayOfItsTermIsBound) {
    // Given
    glcb::Device dev;
    const glcb::ArrayId x = dev.createArray(f32, 100, nullptr, Home::Texture);
    const glcb::ArrayId n = dev.createArray(u32, 100, nullptr, Home::Texture);
    const std::vector<glcb::kernel::Var> xy{{"x", f32}, {"y", f32}};
    const std::string term = "load_x(i) * load_y(i)";
    const size_t from = g_log.size();
    std::string leftOut, unknown, none, mistyped;

    // When
    const glcb::Reduction a = dev.createReduction(f32, 16, xy, term, {{"x", x}}, &leftOut);
    const glcb::Reduction b = dev.createReduction(f32, 16, xy, term, {{"x", x}, {"y", x}, {"z", x}}, &unknown);
    const glcb::Reduction c = dev.createReduction(f32, 16, xy, term, {{"x", 0}, {"y", x}}, &none);
    const glcb::Reduction d = dev.createReduction(f32, 16, xy, term, {{"x", x}, {"y", n}}, &mistyped);

    // Then
    EXPECT_EQ(leftOut, "no array is bound to y, which the program gathers");
    EXPECT_EQ(unknown, "z is not an array the program gathers");
    EXPECT_EQ(none, "x is bound to no array");
    EXPECT_EQ(mistyped, "y is float in the program and the array bound to it holds uint");
    for (const glcb::Reduction* r : {&a, &b, &c, &d}) {
        EXPECT_TRUE(r->stages.empty());
        EXPECT_EQ(r->result, 0u);
    }
    EXPECT_EQ(g_log.size(), from) << trace(from);
}

// Scenario: terms too many for a texture of the context are refused by name
//   Given a context whose textures are 4 texels a side, and 17 uints in a buffer
//   When a reduction of them is created
//   Then it is refused: x is bound to an array of 17 elements and a texture holds 16
//   And nothing was made for it
TEST_F(ReductionTest, TermsTooManyForATextureAreRefusedByName) {
    // Given
    g_gl.maxTextureSize = 4;
    glcb::Device dev;
    const glcb::ArrayId x = dev.createArray(u32, 17);
    const size_t from = g_log.size();
    std::string why;

    // When
    const glcb::Reduction sum = dev.createReduction(u32, 2, {{"x", u32}}, "load_x(i)", {{"x", x}}, &why);

    // Then
    EXPECT_TRUE(sum.stages.empty());
    EXPECT_EQ(sum.result, 0u);
    EXPECT_EQ(why, "x is bound to an array of 17 elements and a texture of this context holds 16");
    EXPECT_EQ(g_log.size(), from) << trace(from);
}

// Scenario: a term that does not compile refuses the reduction with the compiler's words
//   Given a compiler that fails on a shader that says "bogus"
//   When a reduction whose term says it is created
//   Then it is refused with the compiler's log, and no array was made for it
TEST_F(ReductionTest, ATermThatDoesNotCompileRefusesTheReduction) {
    // Given
    g_gl.compileErrorIfContains = "bogus";
    glcb::Device dev;
    const glcb::ArrayId x = dev.createArray(u32, 100, nullptr, Home::Texture);
    const size_t from = g_log.size();
    std::string why;

    // When
    const glcb::Reduction sum = dev.createReduction(u32, 16, {{"x", u32}}, "bogus(i)", {{"x", x}}, &why);

    // Then
    EXPECT_TRUE(sum.stages.empty());
    EXPECT_EQ(sum.result, 0u);
    EXPECT_FALSE(why.empty());
    EXPECT_EQ(calls("gl.texStorage2D", from), 0) << trace(from);
}

// Scenario: a later stage that cannot be built refuses the whole reduction
//   Given a compiler that fails on a shader that loads a part, which only the later stages do
//   When a reduction of two stages is created, and one of a single stage
//   Then the first is refused with the compiler's log: it has no stages and no result
//   And the second, which needs no later stage, is made
TEST_F(ReductionTest, ALaterStageThatCannotBeBuiltRefusesTheWholeReduction) {
    // Given
    g_gl.compileErrorIfContains = "load_part(i)";
    glcb::Device dev;
    const glcb::ArrayId x = dev.createArray(u32, 100, nullptr, Home::Texture);
    std::string why, whyNot;

    // When
    const glcb::Reduction two = dev.createReduction(u32, 16, {{"x", u32}}, "load_x(i)", {{"x", x}}, &why);
    const glcb::Reduction one = dev.createReduction(u32, 128, {{"x", u32}}, "load_x(i)", {{"x", x}}, &whyNot);

    // Then
    EXPECT_TRUE(two.stages.empty());
    EXPECT_EQ(two.result, 0u);
    EXPECT_FALSE(why.empty());
    EXPECT_EQ(one.stages.size(), 1u) << whyNot;
    EXPECT_NE(one.result, 0u);
}

// Scenario: a stage the context will not draw into refuses the reduction
//   Given a context whose framebuffers over uint textures are not complete
//   When a reduction of uints is created
//   Then it is refused, with no stages and no result, and the reason gives the framebuffer's status
TEST_F(ReductionTest, AStageTheContextWillNotDrawIntoRefusesTheReduction) {
    // Given
    g_gl.framebufferStatus = GL_FRAMEBUFFER_UNSUPPORTED;
    glcb::Device dev;
    const glcb::ArrayId x = dev.createArray(u32, 100, nullptr, Home::Texture);
    std::string why;

    // When
    const glcb::Reduction sum = dev.createReduction(u32, 16, {{"x", u32}}, "load_x(i)", {{"x", x}}, &why);

    // Then
    EXPECT_TRUE(sum.stages.empty());
    EXPECT_EQ(sum.result, 0u);
    EXPECT_NE(why.find("status 0x8cdd"), std::string::npos) << why;
}

// Scenario: recording a refused reduction records nothing
//   Given a reduction that was refused
//   When it is recorded and submitted
//   Then nothing is drawn
TEST_F(ReductionTest, RecordingARefusedReductionRecordsNothing) {
    // Given
    glcb::Device dev;
    const glcb::Reduction refused = dev.createReduction(u32, 16, {{"x", u32}}, "load_x(i)", {});
    ASSERT_TRUE(refused.stages.empty());
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const size_t from = g_log.size();

    // When
    cb.reduce(refused);
    dev.submit(compute(), cb);

    // Then
    EXPECT_EQ(calls("gl.drawArrays", from), 0) << trace(from);
    EXPECT_EQ(calls("gl.useProgram", from), 0) << trace(from);
}

#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST
// Scenario: a reduction of a term over no array is a contract violation
//   Given a device
//   When a reduction is created whose term gathers nothing, or with a window of one
//   Then the program dies on the contract
TEST_F(ReductionTest, ATermOverNoArrayDies) {
    // Given
    glcb::Device dev;
    const glcb::ArrayId x = dev.createArray(u32, 100, nullptr, Home::Texture);

    // When / Then
    EXPECT_DEATH((void)dev.createReduction(u32, 16, {}, "1u", {}), "a reduction gathers the array its terms come from");
    EXPECT_DEATH((void)dev.createReduction(u32, 1, {{"x", u32}}, "load_x(i)", {{"x", x}}),
                 "a window folds at least two terms into one");
}
#endif

}  // namespace
