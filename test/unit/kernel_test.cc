// Unit: glcb::kernel. A kernel describes one computation over the elements of
// some arrays; plan() turns a program of kernels into the description of a GL
// program that runs it. Nothing here touches GL.
//
// The helper cases (how a type is spelled, how parameters are laid out) come
// first; the planned-program cases build on them.
#include "glcb/kernel.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace {

using glcb::kernel::Scalar;
using glcb::kernel::Type;
using glcb::kernel::Var;
using glcb::kernel::Backend;
using glcb::kernel::Home;
using glcb::kernel::Kernel;
using glcb::kernel::Layout;
using glcb::kernel::Plan;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

const Type f32{Scalar::F32, 1}, vec2{Scalar::F32, 2}, vec3{Scalar::F32, 3}, vec4{Scalar::F32, 4};
const Type u32{Scalar::U32, 1};

// True when the needles appear in `haystack` in the given order.
::testing::AssertionResult inOrder(const std::string& haystack, std::initializer_list<std::string> needles) {
    size_t from = 0;
    for (const std::string& n : needles) {
        const size_t at = haystack.find(n, from);
        if (at == std::string::npos)
            return ::testing::AssertionFailure() << "missing or out of order: \"" << n << "\" in\n" << haystack;
        from = at + n.size();
    }
    return ::testing::AssertionSuccess();
}

// A particle step: reads and writes pos and vel.
Kernel step() {
    Kernel k;
    k.name = "step";
    k.in = {{"pos", vec4}, {"vel", vec4}};
    k.out = {{"pos", vec4}, {"vel", vec4}};
    k.params = {{"g", vec3}, {"dt", f32}, {"damping", f32}};
    k.body = "s.vel.xyz = (s.vel.xyz + P.g * P.dt) * P.damping;\ns.pos.xyz += s.vel.xyz * P.dt;";
    return k;
}

// Every array of the kernel in a buffer.
Layout buffers(const Kernel& k) {
    Layout l;
    l.in.assign(k.in.size(), Home::Buffer);
    l.out.assign(k.out.size(), Home::Buffer);
    return l;
}

}  // namespace

// Scenario: a type is spelled the way GLSL spells it
//   Given float, signed and unsigned types of one to four lanes
//   When each is spelled
//   Then one lane is the scalar's name and more lanes are its vector
TEST(KernelType, IsSpelledTheWayGlslSpellsIt) {
    // Given / When / Then
    EXPECT_EQ(glcb::kernel::glslType({Scalar::F32, 1}), "float");
    EXPECT_EQ(glcb::kernel::glslType({Scalar::F32, 3}), "vec3");
    EXPECT_EQ(glcb::kernel::glslType({Scalar::I32, 1}), "int");
    EXPECT_EQ(glcb::kernel::glslType({Scalar::I32, 2}), "ivec2");
    EXPECT_EQ(glcb::kernel::glslType({Scalar::U32, 1}), "uint");
    EXPECT_EQ(glcb::kernel::glslType({Scalar::U32, 4}), "uvec4");
}

#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST  // googletest has no death tests under node
// Scenario: a type has one to four lanes
//   Given a type with no lanes and one with five
//   When either is spelled
//   Then the contract is violated
TEST(KernelTypeDeathTest, ATypeHasOneToFourLanes) {
    // Given / When / Then
    EXPECT_DEATH((void)glcb::kernel::glslType({Scalar::F32, 0}), "lanes");
    EXPECT_DEATH((void)glcb::kernel::glslType({Scalar::F32, 5}), "lanes");
}
#endif

// Scenario: parameters are laid out as the members of a std140 struct
//   Given a vec3 g, a float dt and a float damping
//   When they are laid out
//   Then dt fills the padding after g, damping follows, and the struct takes 32 bytes
TEST(KernelParams, AFloatFillsThePaddingAfterAVec3) {
    // Given
    const std::vector<Var> params = {{"g", vec3}, {"dt", f32}, {"damping", f32}};

    // When
    const glcb::kernel::Std140 at = glcb::kernel::std140(params);

    // Then
    EXPECT_THAT(at.offsets, ElementsAre(0u, 12u, 16u));
    EXPECT_EQ(at.size, 32u);
}

// Scenario: every vector starts on its own alignment
//   Given a float followed by a vec2, a vec3 and a vec4
//   When they are laid out
//   Then the vec2 starts on a multiple of 8 and the vec3 and vec4 on multiples of 16
TEST(KernelParams, VectorsStartOnTheirAlignment) {
    // Given
    const std::vector<Var> params = {{"a", f32}, {"b", vec2}, {"c", vec3}, {"d", vec4}};

    // When
    const glcb::kernel::Std140 at = glcb::kernel::std140(params);

    // Then
    EXPECT_THAT(at.offsets, ElementsAre(0u, 8u, 16u, 32u));
    EXPECT_EQ(at.size, 48u);
}

// Scenario: a vec3 is aligned like a vec4
//   Given a float followed by a vec3
//   When they are laid out
//   Then the vec3 starts at 16, not at the next multiple of 8
TEST(KernelParams, AVec3StartsOnAMultipleOf16) {
    // Given
    const std::vector<Var> params = {{"a", f32}, {"b", vec3}};

    // When
    const glcb::kernel::Std140 at = glcb::kernel::std140(params);

    // Then
    EXPECT_THAT(at.offsets, ElementsAre(0u, 16u));
    EXPECT_EQ(at.size, 32u);
}

// Scenario: a kernel without parameters
//   Given no parameters
//   When they are laid out
//   Then there are no offsets and the struct takes no bytes
TEST(KernelParams, NoParametersTakeNoBytes) {
    // Given / When
    const glcb::kernel::Std140 at = glcb::kernel::std140({});

    // Then
    EXPECT_THAT(at.offsets, IsEmpty());
    EXPECT_EQ(at.size, 0u);
}

// Scenario: a kernel whose arrays all live in buffers becomes a transform feedback program
//   Given a particle step that reads and writes pos and vel, all four arrays in buffers
//   When it is planned
//   Then the backend is Feedback and nothing is refused
//   And it captures one output per array, in output order
//   And gid counts from the first vertex of the launch
//   And its parameters (vec3 g, float dt, float damping) take 32 bytes
TEST(KernelPlan, ArraysInBuffersPlanToTransformFeedback) {
    // Given
    const Kernel k = step();

    // When
    const Plan p = glcb::kernel::plan({{&k}}, buffers(k));

    // Then
    EXPECT_EQ(p.backend, Backend::Feedback);
    EXPECT_EQ(p.why, "");
    EXPECT_THAT(p.desc.varyings, ElementsAre("glcb_o0", "glcb_o1"));
    EXPECT_THAT(p.desc.vertex, HasSubstr("int gid = gl_VertexID - D.launch.y;"));
    EXPECT_THAT(p.paramSizes, ElementsAre(32u));
}

// Scenario: the planned program is complete
//   Given the planned particle step
//   When its description is read
//   Then the parameter block is fixed to its slot and nothing else is bound by name
//   And the fragment shader is the stub a capture links with
TEST(KernelPlan, TheDescriptionBindsTheParameterBlock) {
    // Given
    const Kernel k = step();

    // When
    const Plan p = glcb::kernel::plan({{&k}}, buffers(k));

    // Then
    ASSERT_EQ(p.desc.blocks.size(), 1u);
    EXPECT_EQ(p.desc.blocks[0].name, "glcb_Params");
    EXPECT_EQ(p.desc.blocks[0].index, glcb::kernel::kParamsSlot);
    EXPECT_THAT(p.desc.samplers, IsEmpty());
    EXPECT_EQ(p.desc.fragment, glcb::shader::fragmentSource());
}

// Scenario: an element travels from the attributes, through the body, to the captured outputs
//   Given the planned particle step
//   When its vertex shader is read
//   Then input i is the attribute at location i
//   And the element is loaded from the attributes, handed to the kernel's function and stored to the outputs
//   And a name that is read and written is one member of the element
TEST(KernelPlan, AnElementGoesFromAttributesThroughTheBodyToTheOutputs) {
    // Given
    const Kernel k = step();

    // When
    const std::string src = glcb::kernel::plan({{&k}}, buffers(k)).desc.vertex;

    // Then
    EXPECT_TRUE(inOrder(src, {
        "#version 300 es\n",
        "layout(location = 0) in vec4 glcb_i0;\n",
        "layout(location = 1) in vec4 glcb_i1;\n",
        "out vec4 glcb_o0;\n",
        "out vec4 glcb_o1;\n",
        "struct State {\n  vec4 pos;\n  vec4 vel;\n};\n",
        "void k0_step(inout State s, int gid) {\n" + k.body + "\n}\n",
        "void main() {\n",
        "  State s;\n  s.pos = glcb_i0;\n  s.vel = glcb_i1;\n",
        "  k0_step(s, gid);\n",
        "  glcb_o0 = s.pos;\n  glcb_o1 = s.vel;\n",
        "  gl_Position = vec4(0.0);\n}\n",
    }));
}

// Scenario: the body reads its parameters through P
//   Given the planned particle step
//   When its vertex shader is read
//   Then the parameters are a struct, a member of the block after the launch
//   And P stands for that member while the kernel's function is defined, and not after
TEST(KernelPlan, ParametersAreAStructInTheBlockAndPNamesIt) {
    // Given
    const Kernel k = step();

    // When
    const std::string src = glcb::kernel::plan({{&k}}, buffers(k)).desc.vertex;

    // Then
    EXPECT_TRUE(inOrder(src, {
        "struct P_step {\n  vec3 g;\n  float dt;\n  float damping;\n};\n",
        "layout(std140) uniform glcb_Params {\n  ivec4 launch;\n  P_step k0;\n} D;\n",
        "#define P D.k0\n",
        "void k0_step(",
        "#undef P\n",
        "void main() {",
    }));
}

// Scenario: a kernel without parameters
//   Given a kernel that doubles x and takes no parameters
//   When it is planned
//   Then the block holds only the launch, there is no parameter struct and no P
//   And its parameters take no bytes
TEST(KernelPlan, AKernelWithoutParametersHasNoStructAndNoP) {
    // Given
    Kernel k;
    k.name = "twice";
    k.in = {{"x", f32}};
    k.out = {{"x", f32}};
    k.body = "s.x *= 2.0;";

    // When
    const Plan p = glcb::kernel::plan({{&k}}, buffers(k));

    // Then
    EXPECT_EQ(p.backend, Backend::Feedback);
    EXPECT_THAT(p.desc.vertex, HasSubstr("uniform glcb_Params {\n  ivec4 launch;\n} D;\n"));
    EXPECT_THAT(p.desc.vertex, Not(HasSubstr("struct P_")));
    EXPECT_THAT(p.desc.vertex, Not(HasSubstr("#define P")));
    EXPECT_THAT(p.desc.vertex, Not(HasSubstr("#undef P")));
    EXPECT_THAT(p.paramSizes, ElementsAre(0u));
}

// Scenario: what is not read from an array starts at zero
//   Given a kernel that reads x, writes y and keeps a temporary t
//   When it is planned
//   Then x is loaded from its attribute
//   And y and t are members of the element that start at zero
//   And only y is captured
TEST(KernelPlan, OutputsAndTemporariesThatAreNotReadStartAtZero) {
    // Given
    Kernel k;
    k.name = "square";
    k.in = {{"x", f32}};
    k.out = {{"y", vec2}};
    k.temps = {{"t", f32}};
    k.body = "s.t = s.x * s.x; s.y = vec2(s.t);";

    // When
    const Plan p = glcb::kernel::plan({{&k}}, buffers(k));

    // Then
    EXPECT_TRUE(inOrder(p.desc.vertex, {
        "struct State {\n  float x;\n  vec2 y;\n  float t;\n};\n",
        "  State s;\n  s.x = glcb_i0;\n  s.y = vec2(0);\n  s.t = float(0);\n",
        "  glcb_o0 = s.y;\n",
    }));
    EXPECT_THAT(p.desc.varyings, ElementsAre("glcb_o0"));
}

// Scenario: an integer output is captured flat
//   (GLSL ES 3.00 refuses an integer vertex output that is not flat)
//   Given a kernel with no inputs that writes an unsigned hash of gid and a float
//   When it is planned
//   Then the hash leaves the shader flat and the float does not
//   And nothing is declared as an attribute, and both members start at zero
TEST(KernelPlan, IntegerOutputsAreCapturedFlat) {
    // Given
    Kernel k;
    k.name = "hash";
    k.out = {{"h", u32}, {"x", f32}};
    k.body = "s.h = uint(gid) * 747796405u; s.x = float(s.h >> 8u);";

    // When
    const Plan p = glcb::kernel::plan({{&k}}, buffers(k));

    // Then
    EXPECT_EQ(p.backend, Backend::Feedback);
    EXPECT_THAT(p.desc.vertex, HasSubstr("\nflat out uint glcb_o0;\nout float glcb_o1;\n"));
    EXPECT_THAT(p.desc.vertex, Not(HasSubstr(" in ")));
    EXPECT_THAT(p.desc.vertex, HasSubstr("  State s;\n  s.h = uint(0);\n  s.x = float(0);\n"));
}

// Scenario: a program with no kernels
//   Given an empty program
//   When it is planned
//   Then nothing is planned and the reason says so
TEST(KernelPlan, AnEmptyProgramIsRefused) {
    // Given / When
    const Plan p = glcb::kernel::plan({}, {});

    // Then
    EXPECT_EQ(p.backend, Backend::None);
    EXPECT_EQ(p.why, "the program has no kernels");
    EXPECT_EQ(p.desc.vertex, "");
}

// Scenario: fusion is not planned yet
//   Given a program of two kernels
//   When it is planned
//   Then nothing is planned and the reason names both kernels
TEST(KernelPlan, TwoKernelsAreRefusedForNow) {
    // Given
    const Kernel a = step();
    Kernel b = step();
    b.name = "again";

    // When
    const Plan p = glcb::kernel::plan({{&a, &b}}, buffers(a));

    // Then
    EXPECT_EQ(p.backend, Backend::None);
    EXPECT_EQ(p.why, "kernels step and again: fusing kernels is not planned yet");
}

// Scenario: a kernel that writes nothing
//   Given a kernel with an input and no outputs
//   When it is planned
//   Then nothing is planned and the reason names the kernel
TEST(KernelPlan, AKernelThatWritesNothingIsRefused) {
    // Given
    Kernel k;
    k.name = "idle";
    k.in = {{"x", f32}};

    // When
    const Plan p = glcb::kernel::plan({{&k}}, buffers(k));

    // Then
    EXPECT_EQ(p.backend, Backend::None);
    EXPECT_EQ(p.why, "kernel idle writes no array");
}

// Scenario: arrays in textures are not planned yet
//   Given the particle step with no layout, with an input in a texture, and with an output in a texture
//   When each is planned
//   Then nothing is planned and the reason names the kernel
TEST(KernelPlan, ArraysInTexturesAreRefusedForNow) {
    // Given
    const Kernel k = step();
    Layout inputInTexture = buffers(k);
    inputInTexture.in[1] = Home::Texture;
    Layout outputInTexture = buffers(k);
    outputInTexture.out[0] = Home::Texture;

    // When
    const Plan byDefault = glcb::kernel::plan({{&k}}, {});
    const Plan input = glcb::kernel::plan({{&k}}, inputInTexture);
    const Plan output = glcb::kernel::plan({{&k}}, outputInTexture);

    // Then
    for (const Plan* p : {&byDefault, &input, &output}) {
        EXPECT_EQ(p->backend, Backend::None);
        EXPECT_EQ(p->why, "kernel step: only arrays in buffers are planned so far");
    }
}

#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST  // googletest has no death tests under node
// Scenario: a layout names every array of a side, or none
//   Given the particle step and layouts that name one of its two inputs, or one of its two outputs
//   When either is planned
//   Then the contract is violated
TEST(KernelPlanDeathTest, ALayoutNamesEveryArrayOfASideOrNone) {
    // Given
    const Kernel k = step();
    Layout oneInput = buffers(k);
    oneInput.in.pop_back();
    Layout oneOutput = buffers(k);
    oneOutput.out.pop_back();

    // When / Then
    EXPECT_DEATH((void)glcb::kernel::plan({{&k}}, oneInput), "every input or none");
    EXPECT_DEATH((void)glcb::kernel::plan({{&k}}, oneOutput), "every output or none");
}
#endif
