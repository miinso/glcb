// Unit: glcb::kernel. A kernel describes one computation over the elements of
// some arrays; plan() turns a program of kernels into the description of a GL
// program that runs it. Nothing here touches GL.
//
// The helper cases (how a type is spelled, how parameters are laid out) come
// first; the planned-program cases build on them.
#include "glcb/kernel.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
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

// Every array of the program in a buffer.
Layout buffers(const glcb::kernel::Program& program) {
    const glcb::kernel::Arrays arrays = glcb::kernel::arrays(program);
    Layout l;
    l.in.assign(arrays.in.size(), Home::Buffer);
    l.out.assign(arrays.out.size(), Home::Buffer);
    return l;
}

// The particle step as two kernels: accelerate changes vel, move changes pos by it.
Kernel accelerate() {
    Kernel k;
    k.name = "accelerate";
    k.in = {{"vel", vec4}};
    k.out = {{"vel", vec4}};
    k.params = {{"g", vec3}, {"dt", f32}};
    k.body = "s.vel.xyz += P.g * P.dt;";
    return k;
}
Kernel move() {
    Kernel k;
    k.name = "move";
    k.in = {{"pos", vec4}, {"vel", vec4}};
    k.out = {{"pos", vec4}};
    k.params = {{"dt", f32}};
    k.body = "s.pos.xyz += s.vel.xyz * P.dt;";
    return k;
}

std::vector<std::string> names(const std::vector<Var>& vars) {
    std::vector<std::string> n;
    for (const Var& v : vars) n.push_back(v.name);
    return n;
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
        "void k0_step(inout State s, int gid, int iter) {\n" + k.body + "\n}\n",
        "void main() {\n",
        "  State s;\n  s.pos = glcb_i0;\n  s.vel = glcb_i1;\n",
        "  k0_step(s, gid, D.launch.w);\n",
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
        "struct P0_step {\n  vec3 g;\n  float dt;\n  float damping;\n};\n",
        "layout(std140) uniform glcb_Params {\n  ivec4 launch;\n  P0_step k0;\n} D;\n",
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
    EXPECT_THAT(p.desc.vertex, Not(HasSubstr("struct P")));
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

// Scenario: a program that writes nothing
//   Given a kernel with an input and no outputs
//   When it is planned alone
//   Then nothing is planned and the reason says so
TEST(KernelPlan, AProgramThatWritesNothingIsRefused) {
    // Given
    Kernel k;
    k.name = "idle";
    k.in = {{"x", f32}};

    // When
    const Plan p = glcb::kernel::plan({{&k}}, buffers(k));

    // Then
    EXPECT_EQ(p.backend, Backend::None);
    EXPECT_EQ(p.why, "no kernel of the program writes an array");
}

// Scenario: a program's arrays are all in buffers or all in textures
//   Given the particle step with one input in a texture, and with one output in a texture
//   When each is planned
//   Then nothing is planned and the reason says the homes are mixed
TEST(KernelPlan, ArraysInBuffersAndInTexturesDoNotMixYet) {
    // Given
    const Kernel k = step();
    Layout inputInTexture = buffers(k);
    inputInTexture.in[1] = Home::Texture;
    Layout outputInTexture = buffers(k);
    outputInTexture.out[0] = Home::Texture;
    Layout onlyOutputsInTextures = buffers(k);
    onlyOutputsInTextures.out.assign(2, Home::Texture);
    Layout onlyInputsInTextures = buffers(k);
    onlyInputsInTextures.in.assign(2, Home::Texture);

    // When
    const Plan plans[] = {
        glcb::kernel::plan({{&k}}, inputInTexture),
        glcb::kernel::plan({{&k}}, outputInTexture),
        glcb::kernel::plan({{&k}}, onlyOutputsInTextures),
        glcb::kernel::plan({{&k}}, onlyInputsInTextures),
    };

    // Then
    for (const Plan& p : plans) {
        EXPECT_EQ(p.backend, Backend::None);
        EXPECT_EQ(p.why, "the arrays of a program are all in buffers or all in textures so far, and this one has both");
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

// Scenario: what an earlier kernel wrote is not read from an array again
//   Given a program where accelerate reads and writes vel, then move reads pos and vel and writes pos
//   When the program's arrays are listed
//   Then it reads vel and pos, each once, in the order the kernels first read them
//   And it writes vel and pos, in the order the kernels first write them
TEST(KernelArrays, AnInputAnEarlierKernelWroteIsNotAnArrayOfTheProgram) {
    // Given
    const Kernel a = accelerate(), m = move();

    // When
    const glcb::kernel::Arrays arrays = glcb::kernel::arrays({{&a, &m}});

    // Then
    EXPECT_THAT(names(arrays.in), ElementsAre("vel", "pos"));
    EXPECT_THAT(names(arrays.out), ElementsAre("vel", "pos"));
}

// Scenario: a temporary carries a value from one kernel to the next
//   Given a kernel that keeps a force in a temporary and a second kernel that reads force and writes vel
//   When the program's arrays are listed
//   Then force is not read from an array and not written to one
TEST(KernelArrays, ATemporaryOfAnEarlierKernelIsNotAnArray) {
    // Given
    Kernel gravity;
    gravity.name = "gravity";
    gravity.in = {{"pos", vec4}};
    gravity.temps = {{"force", vec3}};
    Kernel apply;
    apply.name = "apply";
    apply.in = {{"force", vec3}, {"vel", vec4}};
    apply.out = {{"vel", vec4}};

    // When
    const glcb::kernel::Arrays arrays = glcb::kernel::arrays({{&gravity, &apply}});

    // Then
    EXPECT_THAT(names(arrays.in), ElementsAre("pos", "vel"));
    EXPECT_THAT(names(arrays.out), ElementsAre("vel"));
}

// Scenario: two kernels share an input, and two kernels write the same output
//   Given a kernel that reads x and writes y, and a second that reads x and y and writes y and z
//   When the program's arrays are listed
//   Then x is read once, and y is written once
TEST(KernelArrays, ASharedInputAndARewrittenOutputAreListedOnce) {
    // Given
    Kernel first;
    first.name = "first";
    first.in = {{"x", f32}};
    first.out = {{"y", f32}};
    Kernel second;
    second.name = "second";
    second.in = {{"x", f32}, {"y", f32}};
    second.out = {{"y", f32}, {"z", f32}};

    // When
    const glcb::kernel::Arrays arrays = glcb::kernel::arrays({{&first, &second}});

    // Then
    EXPECT_THAT(names(arrays.in), ElementsAre("x"));
    EXPECT_THAT(names(arrays.out), ElementsAre("y", "z"));
}

// Scenario: two kernels are fused into one main
//   Given a program of accelerate, then move, with every array in a buffer
//   When it is planned
//   Then it is one transform feedback program
//   And each kernel has its own function, called in program order on the same element
//   And move sees the vel accelerate left in the element: vel is loaded from its attribute once
//   And the outputs are stored after the last kernel
TEST(KernelPlan, TwoKernelsAreFusedIntoOneMainInOrder) {
    // Given
    const Kernel a = accelerate(), m = move();
    const glcb::kernel::Program program{{&a, &m}};

    // When
    const Plan p = glcb::kernel::plan(program, buffers(program));

    // Then
    EXPECT_EQ(p.backend, Backend::Feedback);
    EXPECT_EQ(p.why, "");
    EXPECT_TRUE(inOrder(p.desc.vertex, {
        "layout(location = 0) in vec4 glcb_i0;\nlayout(location = 1) in vec4 glcb_i1;\n",
        "out vec4 glcb_o0;\nout vec4 glcb_o1;\n",
        "struct State {\n  vec4 vel;\n  vec4 pos;\n};\n",
        "void k0_accelerate(inout State s, int gid, int iter) {\n" + a.body + "\n}\n",
        "void k1_move(inout State s, int gid, int iter) {\n" + m.body + "\n}\n",
        "void main() {\n",
        "  State s;\n  s.vel = glcb_i0;\n  s.pos = glcb_i1;\n",
        "  k0_accelerate(s, gid, D.launch.w);\n  k1_move(s, gid, D.launch.w);\n",
        "  glcb_o0 = s.vel;\n  glcb_o1 = s.pos;\n",
        "  gl_Position = vec4(0.0);\n}\n",
    }));
    EXPECT_THAT(p.desc.varyings, ElementsAre("glcb_o0", "glcb_o1"));
}

// Scenario: each fused kernel keeps its own parameters
//   Given the planned program of accelerate (vec3 g, float dt) and move (float dt)
//   When its vertex shader is read
//   Then the block holds the launch and then one struct per kernel, in program order
//   And while a kernel's function is defined P stands for that kernel's struct
//   And each struct takes 16 bytes
TEST(KernelPlan, EachFusedKernelReadsItsOwnParametersThroughP) {
    // Given
    const Kernel a = accelerate(), m = move();
    const glcb::kernel::Program program{{&a, &m}};

    // When
    const Plan p = glcb::kernel::plan(program, buffers(program));

    // Then
    EXPECT_TRUE(inOrder(p.desc.vertex, {
        "struct P0_accelerate {\n  vec3 g;\n  float dt;\n};\n",
        "struct P1_move {\n  float dt;\n};\n",
        "uniform glcb_Params {\n  ivec4 launch;\n  P0_accelerate k0;\n  P1_move k1;\n} D;\n",
        "#define P D.k0\nvoid k0_accelerate(",
        "#undef P\n#define P D.k1\nvoid k1_move(",
        "#undef P\nvoid main() {",
    }));
    EXPECT_THAT(p.paramSizes, ElementsAre(16u, 16u));
}

// Scenario: a kernel without parameters between two that have them
//   Given accelerate, a kernel that takes no parameters, and move
//   When the program is planned
//   Then the block has no member for the middle kernel and its parameters take no bytes
//   And the other two keep the member named after their place in the program
TEST(KernelPlan, AFusedKernelWithoutParametersHasNoMemberInTheBlock) {
    // Given
    const Kernel a = accelerate(), m = move();
    Kernel clamp;
    clamp.name = "clamp";
    clamp.in = {{"vel", vec4}};
    clamp.out = {{"vel", vec4}};
    clamp.body = "s.vel = clamp(s.vel, -1.0, 1.0);";
    const glcb::kernel::Program program{{&a, &clamp, &m}};

    // When
    const Plan p = glcb::kernel::plan(program, buffers(program));

    // Then
    EXPECT_THAT(p.desc.vertex, HasSubstr("  ivec4 launch;\n  P0_accelerate k0;\n  P2_move k2;\n} D;\n"));
    EXPECT_THAT(p.desc.vertex, HasSubstr("#undef P\nvoid k1_clamp(inout State s, int gid, int iter) {\n" + clamp.body + "\n}\n#define P D.k2\n"));
    EXPECT_THAT(p.paramSizes, ElementsAre(16u, 0u, 16u));
}

// Scenario: the same kernel twice in a program
//   Given a kernel that doubles x, listed twice
//   When the program is planned
//   Then it has a function per place in the program and calls both: x is doubled twice
//   And x is still one input and one output
TEST(KernelPlan, AKernelListedTwiceRunsTwice) {
    // Given
    Kernel twice;
    twice.name = "twice";
    twice.in = {{"x", f32}};
    twice.out = {{"x", f32}};
    twice.body = "s.x *= 2.0;";
    const glcb::kernel::Program program{{&twice, &twice}};

    // When
    const Plan p = glcb::kernel::plan(program, buffers(program));

    // Then
    EXPECT_EQ(p.backend, Backend::Feedback);
    EXPECT_TRUE(inOrder(p.desc.vertex, {"void k0_twice(", "void k1_twice(", "  k0_twice(s, gid, D.launch.w);\n  k1_twice(s, gid, D.launch.w);\n"}));
    EXPECT_THAT(p.desc.varyings, ElementsAre("glcb_o0"));
    EXPECT_THAT(p.desc.vertex, Not(HasSubstr("glcb_i1")));
}

// Scenario: two kernels disagree about the type of a member
//   Given a kernel "wide" that writes x as a vec4 and a kernel "narrow" that reads x as a vec3
//   When the program is planned
//   Then nothing is planned, and the reason names x, both types and both kernels
TEST(KernelPlan, KernelsThatDisagreeOnATypeAreRefused) {
    // Given
    Kernel wide;
    wide.name = "wide";
    wide.out = {{"x", vec4}};
    Kernel narrow;
    narrow.name = "narrow";
    narrow.in = {{"x", vec3}};
    narrow.out = {{"y", f32}};
    const glcb::kernel::Program program{{&wide, &narrow}};

    // When
    const Plan p = glcb::kernel::plan(program, buffers(program));

    // Then
    EXPECT_EQ(p.backend, Backend::None);
    EXPECT_EQ(p.why, "x is vec4 in kernel wide and vec3 in kernel narrow");
    EXPECT_EQ(p.desc.vertex, "");
}

// Scenario: a disagreement is found wherever the second use is
//   Given kernels whose output, or whose temporary, has another type than an earlier use of the name
//   And a kernel that reads x as an int and writes it as a uint
//   When each program is planned
//   Then each is refused with the name, the types and the kernels
TEST(KernelPlan, ADisagreementIsFoundInOutputsTemporariesAndWithinOneKernel) {
    // Given
    Kernel reads;
    reads.name = "reads";
    reads.in = {{"x", f32}};
    reads.out = {{"y", f32}};
    Kernel writesWider;
    writesWider.name = "writesWider";
    writesWider.out = {{"x", vec2}};
    Kernel keepsWider;
    keepsWider.name = "keepsWider";
    keepsWider.temps = {{"x", vec2}};
    Kernel signs;
    signs.name = "signs";
    signs.in = {{"x", {Scalar::I32, 1}}};
    signs.out = {{"x", u32}};

    // When
    const Plan output = glcb::kernel::plan({{&reads, &writesWider}}, {});
    const Plan temporary = glcb::kernel::plan({{&reads, &keepsWider}}, {});
    const Plan within = glcb::kernel::plan({{&signs}}, {});

    // Then
    EXPECT_EQ(output.why, "x is float in kernel reads and vec2 in kernel writesWider");
    EXPECT_EQ(temporary.why, "x is float in kernel reads and vec2 in kernel keepsWider");
    EXPECT_EQ(within.why, "x is int in kernel signs and uint in kernel signs");
    EXPECT_EQ(within.backend, Backend::None);
}

// Scenario: the first disagreement is the one reported, with the kernel that named the member first
//   Given kernels "first" and "second" that write a and b, and "third" that reads b and then a with other types
//   When the program is planned
//   Then the reason is about b, between "second" and "third"
TEST(KernelPlan, TheFirstDisagreementIsReportedWithTheKernelThatNamedTheMember) {
    // Given
    Kernel first;
    first.name = "first";
    first.out = {{"a", f32}};
    Kernel second;
    second.name = "second";
    second.out = {{"b", vec2}};
    Kernel third;
    third.name = "third";
    third.in = {{"b", vec3}, {"a", vec2}};

    // When
    const Plan p = glcb::kernel::plan({{&first, &second, &third}}, {});

    // Then
    EXPECT_EQ(p.why, "b is vec2 in kernel second and vec3 in kernel third");
}

// Scenario: a member an earlier kernel made is not loaded from an attribute
//   Given a kernel with no inputs that writes a hash h, and a second that reads h and x and writes x
//   When the program is planned
//   Then x is the program's only input, at location 0
//   And h starts at zero while x is loaded from the attribute
TEST(KernelPlan, AMemberAnEarlierKernelMadeIsNotLoadedFromAnAttribute) {
    // Given
    Kernel seed;
    seed.name = "seed";
    seed.out = {{"h", u32}};
    seed.body = "s.h = uint(gid) * 747796405u;";
    Kernel mix;
    mix.name = "mix";
    mix.in = {{"h", u32}, {"x", f32}};
    mix.out = {{"x", f32}};
    mix.body = "s.x += float(s.h >> 8u);";
    const glcb::kernel::Program program{{&seed, &mix}};

    // When
    const Plan p = glcb::kernel::plan(program, buffers(program));

    // Then
    EXPECT_EQ(p.backend, Backend::Feedback);
    EXPECT_THAT(p.desc.vertex, HasSubstr("layout(location = 0) in float glcb_i0;\n"));
    EXPECT_THAT(p.desc.vertex, Not(HasSubstr("glcb_i1")));
    EXPECT_THAT(p.desc.vertex, HasSubstr("  State s;\n  s.h = uint(0);\n  s.x = glcb_i0;\n"));
    EXPECT_THAT(p.desc.varyings, ElementsAre("glcb_o0", "glcb_o1"));
}

// Scenario: without a profile, plan() assumes what every GLES 3.0 context has
//   Given a default profile
//   When its limits are read
//   Then a capture holds 4 arrays, a draw reads 16 attributes and a uniform block holds 16384 bytes
//   And a framebuffer has 4 colour attachments, none of them float, and a fragment shader samples 16 units
TEST(KernelProfile, DefaultsToTheMinimaOfGles30) {
    // Given / When
    const glcb::kernel::Profile profile;

    // Then
    EXPECT_EQ(profile.captures, 4u);
    EXPECT_EQ(profile.attributes, 16u);
    EXPECT_EQ(profile.blockBytes, 16384u);
    EXPECT_EQ(profile.drawBuffers, 4u);
    EXPECT_FALSE(profile.floatTargets);
    EXPECT_EQ(profile.fragmentUnits, 16u);
}

// Scenario: a program with more outputs than a capture can hold is refused
//   Given a kernel that writes five arrays, all in buffers
//   When it is planned for a context whose captures hold four, and for one whose captures hold five
//   Then the first plans to nothing and the reason gives both numbers
//   And the second is a transform feedback program
TEST(KernelPlan, MoreOutputsThanACaptureHoldsAreRefused) {
    // Given
    Kernel five;
    five.name = "five";
    five.out = {{"a", f32}, {"b", f32}, {"c", f32}, {"d", f32}, {"e", f32}};
    glcb::kernel::Profile four, room;
    four.captures = 4;
    room.captures = 5;

    // When
    const Plan refused = glcb::kernel::plan({{&five}}, buffers(five), four);
    const Plan planned = glcb::kernel::plan({{&five}}, buffers(five), room);

    // Then
    EXPECT_EQ(refused.backend, Backend::None);
    EXPECT_EQ(refused.why, "the program writes 5 arrays and a capture holds 4");
    EXPECT_EQ(planned.backend, Backend::Feedback);
}

// Scenario: a program with more inputs than a draw has attributes is refused
//   Given a kernel that reads three arrays and writes one, all in buffers
//   When it is planned for a context with two vertex attributes, and for one with three
//   Then the first plans to nothing and the reason gives both numbers
//   And the second is a transform feedback program
TEST(KernelPlan, MoreInputsThanADrawHasAttributesAreRefused) {
    // Given
    Kernel sum;
    sum.name = "sum";
    sum.in = {{"a", f32}, {"b", f32}, {"c", f32}};
    sum.out = {{"a", f32}};
    glcb::kernel::Profile two, three;
    two.attributes = 2;
    three.attributes = 3;

    // When
    const Plan refused = glcb::kernel::plan({{&sum}}, buffers(sum), two);
    const Plan planned = glcb::kernel::plan({{&sum}}, buffers(sum), three);

    // Then
    EXPECT_EQ(refused.backend, Backend::None);
    EXPECT_EQ(refused.why, "the program reads 3 arrays and a draw has 2 attributes");
    EXPECT_EQ(planned.backend, Backend::Feedback);
}

// Scenario: parameters that do not fit a uniform block are refused
//   Given the particle step, whose block is the 16-byte launch and 32 bytes of parameters
//   When it is planned for a context whose uniform blocks hold 47 bytes, and for one whose blocks hold 48
//   Then the first plans to nothing and the reason gives both numbers
//   And the second is a transform feedback program
TEST(KernelPlan, ParametersThatDoNotFitAUniformBlockAreRefused) {
    // Given
    const Kernel k = step();
    glcb::kernel::Profile tight, exact;
    tight.blockBytes = 47;
    exact.blockBytes = 48;

    // When
    const Plan refused = glcb::kernel::plan({{&k}}, buffers(k), tight);
    const Plan planned = glcb::kernel::plan({{&k}}, buffers(k), exact);

    // Then
    EXPECT_EQ(refused.backend, Backend::None);
    EXPECT_EQ(refused.why, "the launch and the parameters take 48 bytes and a uniform block holds 47");
    EXPECT_THAT(refused.paramSizes, IsEmpty());
    EXPECT_EQ(planned.backend, Backend::Feedback);
}

// Scenario: a plan says what a bind group has to supply
//   Given the fused program of accelerate and move
//   When it is planned
//   Then the plan lists the arrays it reads and the arrays it writes, with their types
//   And it gives the bytes of its uniform block: the launch and each kernel's parameters
TEST(KernelPlan, APlanListsItsArraysAndTheBytesOfItsBlock) {
    // Given
    const Kernel a = accelerate(), m = move();
    const glcb::kernel::Program program{{&a, &m}};

    // When
    const Plan p = glcb::kernel::plan(program, buffers(program));

    // Then
    ASSERT_EQ(p.arrays.in.size(), 2u);
    EXPECT_EQ(p.arrays.in[0].name, "vel");
    EXPECT_EQ(p.arrays.in[1].name, "pos");
    EXPECT_EQ(p.arrays.in[1].type.lanes, 4);
    ASSERT_EQ(p.arrays.out.size(), 2u);
    EXPECT_EQ(p.arrays.out[0].name, "vel");
    EXPECT_EQ(p.arrays.out[1].name, "pos");
    EXPECT_EQ(p.blockBytes, 16u + p.paramSizes[0] + p.paramSizes[1]);
}

// Scenario: each fused kernel's parameters follow the launch record
//   Given a block that starts with the launch of 1000 elements in rows of 1000
//   When parameter structs of 12 and of 8 bytes are appended
//   Then the block is 48 bytes
//   And it starts with the launch (1000, 0, 1000, 0)
//   And the first struct starts at 16 and the second at 32, with zeros in between
TEST(KernelBlock, EachKernelsParametersFollowTheLaunchOnAMultipleOf16) {
    // Given
    std::vector<uint8_t> block{0xAA, 0xBB};  // left over from the dispatch before
    glcb::kernel::Launch launch;
    launch.count = 1000;
    launch.width = 1000;
    glcb::kernel::beginBlock(block, launch);
    const float g[3] = {0.0f, -9.8f, 0.5f};
    const float dt[2] = {0.25f, 4.0f};

    // When
    glcb::kernel::appendParams(block, g, sizeof g);
    glcb::kernel::appendParams(block, dt, sizeof dt);

    // Then
    ASSERT_EQ(block.size(), 48u);
    int32_t head[4];
    std::memcpy(head, block.data(), sizeof head);
    EXPECT_THAT(head, ElementsAre(1000, 0, 1000, 0));
    EXPECT_EQ(std::memcmp(block.data() + 16, g, sizeof g), 0);
    EXPECT_EQ(std::memcmp(block.data() + 32, dt, sizeof dt), 0);
    EXPECT_THAT(std::vector<uint8_t>(block.begin() + 28, block.begin() + 32), ElementsAre(0, 0, 0, 0));
    EXPECT_THAT(std::vector<uint8_t>(block.begin() + 40, block.end()), ElementsAre(0, 0, 0, 0, 0, 0, 0, 0));
}

// Scenario: a kernel without parameters adds nothing to the block
//   Given a block that holds only a launch
//   When no bytes are appended for a kernel
//   Then the block is still the 16 bytes of the launch
TEST(KernelBlock, NoParametersAddNothing) {
    // Given
    std::vector<uint8_t> block;
    glcb::kernel::beginBlock(block, glcb::kernel::Launch{});

    // When
    glcb::kernel::appendParams(block, nullptr, 0);

    // Then
    EXPECT_EQ(block.size(), 16u);
}

namespace {
// The force on a body from every body: reads its own pos, gathers all of them.
Kernel gravity() {
    Kernel k;
    k.name = "gravity";
    k.in = {{"pos", vec4}};
    k.gather = {{"bodies", vec4}};
    k.temps = {{"acc", vec3}};
    k.body = "s.acc = vec3(0.0);\nfor (int j = 0; j < size_bodies(); ++j) s.acc += load_bodies(j).xyz - s.pos.xyz;";
    return k;
}
}  // namespace

// Scenario: a gathered array gets one load and one size function
//   Given a kernel that gathers bodies as vec4, fused with a second kernel that gathers bodies too
//   When the program is planned with its element arrays in buffers
//   Then the plan lists bodies once as a gather, and not among the arrays read as attributes
//   And the vertex source declares one sampler for it and defines load_bodies and size_bodies once
//   And an index is split into column and row with the shape's mask and shift
//   And the sampler is fixed to unit 0 and the shape block to its slot
TEST(KernelGather, AGatheredArrayGetsOneLoadAndOneSizeFunction) {
    // Given
    const Kernel g = gravity();
    Kernel drift;
    drift.name = "drift";
    drift.in = drift.out = {{"pos", vec4}};
    drift.gather = {{"bodies", vec4}};
    drift.body = "s.pos.xyz += s.acc * 0.01 + load_bodies(gid).xyz * 0.0;";
    const glcb::kernel::Program program{{&g, &drift}};

    // When
    const Plan p = glcb::kernel::plan(program, buffers(program));

    // Then
    ASSERT_EQ(p.backend, Backend::Feedback) << p.why;
    EXPECT_THAT(names(p.gathers), ElementsAre("bodies"));
    EXPECT_THAT(names(p.arrays.in), ElementsAre("pos"));
    const std::string& src = p.desc.vertex;
    const auto count = [&](const std::string& needle) {
        size_t n = 0;
        for (size_t at = src.find(needle); at != std::string::npos; at = src.find(needle, at + 1)) ++n;
        return n;
    };
    EXPECT_EQ(count("uniform sampler2D glcb_t0;"), 1u) << src;
    EXPECT_EQ(count("vec4 load_bodies(int i) {"), 1u) << src;
    EXPECT_EQ(count("int size_bodies() {"), 1u) << src;
    EXPECT_TRUE(inOrder(src, {
        "precision highp sampler2D;\n",
        "layout(std140) uniform glcb_Shape {\n  ivec4 arr[1];\n} S;\n",
        "uniform sampler2D glcb_t0;\n",
        "vec4 load_bodies(int i) { return texelFetch(glcb_t0, ivec2(i & S.arr[0].x, i >> S.arr[0].z), 0); }\n",
        "int size_bodies() { return S.arr[0].y; }\n",
        "struct State {",
        "void k0_gravity(",
    }));
    ASSERT_EQ(p.desc.samplers.size(), 1u);
    EXPECT_EQ(p.desc.samplers[0].name, "glcb_t0");
    EXPECT_EQ(p.desc.samplers[0].index, 0u);
    ASSERT_EQ(p.desc.blocks.size(), 2u);
    EXPECT_EQ(p.desc.blocks[1].name, "glcb_Shape");
    EXPECT_EQ(p.desc.blocks[1].index, glcb::kernel::kShapeSlot);
}

// Scenario: each gathered array has its own unit, sampler kind and lanes
//   Given a kernel that gathers a vec3 array, a uint array and an ivec2 array
//   When it is planned
//   Then the arrays take units 0, 1 and 2, with a float, an unsigned and a signed sampler
//   And each load returns as many lanes as its array has
//   And the shape block holds three entries
TEST(KernelGather, EachGatheredArrayHasItsOwnUnitSamplerKindAndLanes) {
    // Given
    Kernel k;
    k.name = "mix";
    k.out = {{"sum", f32}};
    k.gather = {{"normals", vec3}, {"cells", u32}, {"links", {Scalar::I32, 2}}};
    k.body = "s.sum = load_normals(gid).x + float(load_cells(gid)) + float(load_links(gid).y);";

    // When
    const Plan p = glcb::kernel::plan({{&k}}, buffers(k));

    // Then
    ASSERT_EQ(p.backend, Backend::Feedback) << p.why;
    EXPECT_TRUE(inOrder(p.desc.vertex, {
        "precision highp sampler2D;\n",
        "precision highp isampler2D;\n",
        "precision highp usampler2D;\n",
        "  ivec4 arr[3];\n",
        "uniform sampler2D glcb_t0;\n",
        "uniform usampler2D glcb_t1;\n",
        "uniform isampler2D glcb_t2;\n",
        "vec3 load_normals(int i) { return texelFetch(glcb_t0, ivec2(i & S.arr[0].x, i >> S.arr[0].z), 0).xyz; }\n",
        "int size_normals() { return S.arr[0].y; }\n",
        "uint load_cells(int i) { return texelFetch(glcb_t1, ivec2(i & S.arr[1].x, i >> S.arr[1].z), 0).x; }\n",
        "ivec2 load_links(int i) { return texelFetch(glcb_t2, ivec2(i & S.arr[2].x, i >> S.arr[2].z), 0).xy; }\n",
        "int size_links() { return S.arr[2].y; }\n",
    }));
    ASSERT_EQ(p.desc.samplers.size(), 3u);
    EXPECT_EQ(p.desc.samplers[2].name, "glcb_t2");
    EXPECT_EQ(p.desc.samplers[2].index, 2u);
}

// Scenario: a program that gathers nothing has no sampler and no shape block
//   Given the particle step, which gathers nothing
//   When it is planned
//   Then its source names no sampler and no shape block
//   And only the parameter block is bound
TEST(KernelGather, AProgramThatGathersNothingHasNoSamplerAndNoShapeBlock) {
    // Given
    const Kernel k = step();

    // When
    const Plan p = glcb::kernel::plan({{&k}}, buffers(k));

    // Then
    EXPECT_THAT(p.desc.vertex, Not(HasSubstr("sampler")));
    EXPECT_THAT(p.desc.vertex, Not(HasSubstr("glcb_Shape")));
    EXPECT_THAT(p.gathers, IsEmpty());
    EXPECT_THAT(p.desc.samplers, IsEmpty());
    EXPECT_EQ(p.desc.blocks.size(), 1u);
}

// Scenario: two kernels that gather one name with different types are refused
//   Given a kernel that gathers bodies as vec4 and a kernel that gathers bodies as vec3
//   And a kernel that gathers cells as float and a kernel that gathers cells as uint
//   When each fused program is planned
//   Then it plans to nothing and the reason names the array, both types and both kernels
TEST(KernelGather, ANameGatheredWithTwoTypesIsRefused) {
    // Given
    const Kernel g = gravity();
    Kernel other;
    other.name = "other";
    other.out = {{"sum", f32}};
    other.gather = {{"bodies", vec3}};
    other.body = "s.sum = load_bodies(gid).x;";
    const glcb::kernel::Program program{{&g, &other}};
    Kernel asFloat, asUint;  // the same lanes, another scalar
    asFloat.name = "asFloat";
    asFloat.out = {{"a", f32}};
    asFloat.gather = {{"cells", f32}};
    asUint.name = "asUint";
    asUint.out = {{"b", u32}};
    asUint.gather = {{"cells", u32}};
    const glcb::kernel::Program scalars{{&asFloat, &asUint}};

    // When
    const Plan p = glcb::kernel::plan(program, buffers(program));
    const Plan q = glcb::kernel::plan(scalars, buffers(scalars));

    // Then
    EXPECT_EQ(p.backend, Backend::None);
    EXPECT_EQ(p.why, "bodies is gathered as vec4 in kernel gravity and as vec3 in kernel other");
    EXPECT_EQ(q.backend, Backend::None);
    EXPECT_EQ(q.why, "cells is gathered as float in kernel asFloat and as uint in kernel asUint");
}

// Scenario: a gather cannot see what an earlier kernel of the same program wrote
//   (the written values are in other elements of the same draw, not in the texture)
//   Given a kernel that writes vel, then one that writes pos, fused before a kernel that gathers pos
//   When the program is planned
//   Then it plans to nothing and the reason names the array and both kernels
//   But a kernel that gathers pos and writes pos itself is planned: it gathers the array as it was
TEST(KernelGather, AGatherOfWhatAnEarlierKernelWroteIsRefused) {
    // Given
    const Kernel a = accelerate(), m = move();
    Kernel centre;
    centre.name = "centre";
    centre.out = {{"mean", vec4}};
    centre.gather = {{"pos", vec4}};
    centre.body = "s.mean = load_pos(0);";
    const glcb::kernel::Program fused{{&a, &m, &centre}};
    Kernel relax;
    relax.name = "relax";
    relax.in = relax.out = {{"pos", vec4}};
    relax.gather = {{"pos", vec4}};
    relax.body = "s.pos = 0.5 * (s.pos + load_pos(gid + 1));";

    // When
    const Plan refused = glcb::kernel::plan(fused, buffers(fused));
    const Plan planned = glcb::kernel::plan({{&relax}}, buffers(relax));

    // Then
    EXPECT_EQ(refused.backend, Backend::None);
    EXPECT_EQ(refused.why, "kernel centre gathers pos, which kernel move writes earlier in the same program; "
                           "gather it in a later dispatch");
    EXPECT_EQ(planned.backend, Backend::Feedback) << planned.why;
}

// Scenario: a program that gathers more arrays than the vertex stage has texture units is refused
//   Given a kernel that gathers two arrays
//   When it is planned for a context with one vertex texture unit, and for one with two
//   Then the first plans to nothing and the reason gives both numbers
//   And the second is a transform feedback program
TEST(KernelGather, MoreGathersThanVertexTextureUnitsAreRefused) {
    // Given
    Kernel k;
    k.name = "pair";
    k.out = {{"sum", f32}};
    k.gather = {{"a", f32}, {"b", f32}};
    k.body = "s.sum = load_a(gid) + load_b(gid);";
    glcb::kernel::Profile one, two;
    one.vertexUnits = 1;
    two.vertexUnits = 2;

    // When
    const Plan refused = glcb::kernel::plan({{&k}}, buffers(k), one);
    const Plan planned = glcb::kernel::plan({{&k}}, buffers(k), two);

    // Then
    EXPECT_EQ(refused.backend, Backend::None);
    EXPECT_EQ(refused.why, "the program gathers 2 arrays and a vertex shader has 1 texture units");
    EXPECT_EQ(planned.backend, Backend::Feedback);
    EXPECT_EQ(glcb::kernel::Profile{}.vertexUnits, 16u);
}

#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST  // googletest has no death tests under node
// Scenario: every place in a program holds a kernel
//   Given a program with a null kernel
//   When it is planned, or its arrays are listed
//   Then the contract is violated
TEST(KernelPlanDeathTest, AProgramHoldsNoNullKernel) {
    // Given
    const glcb::kernel::Program program{{nullptr}};

    // When / Then
    EXPECT_DEATH((void)glcb::kernel::plan(program, {}), "null kernel");
    EXPECT_DEATH((void)glcb::kernel::arrays(program), "null kernel");
}
#endif

// Scenario: a small array folds into one row
//   Given 5 elements and a context whose textures may be 2048 texels a side
//   When the array is folded
//   Then it is one row of 8 texels
//   And its shape is mask 7, 5 elements, shift 3
TEST(KernelFold, ASmallArrayIsOneRowOfAPowerOfTwo) {
    // Given
    const uint32_t count = 5;

    // When
    const glcb::kernel::Fold fold = glcb::kernel::fold(count, 2048);
    const glcb::kernel::Shape shape = glcb::kernel::shape(fold, count);

    // Then
    EXPECT_EQ(fold.width, 8u);
    EXPECT_EQ(fold.rows, 1u);
    EXPECT_EQ(shape.mask, 7);
    EXPECT_EQ(shape.count, 5);
    EXPECT_EQ(shape.shift, 3);
}

// Scenario: an array whose size is a power of two fills its row
//   Given 64 elements
//   When the array is folded
//   Then it is one row of exactly 64 texels
TEST(KernelFold, APowerOfTwoFillsItsRow) {
    // Given
    const uint32_t count = 64;

    // When
    const glcb::kernel::Fold fold = glcb::kernel::fold(count, 2048);

    // Then
    EXPECT_EQ(fold.width, 64u);
    EXPECT_EQ(fold.rows, 1u);
}

// Scenario: a single element is a single texel
//   Given 1 element
//   When the array is folded
//   Then it is 1 x 1 and every index maps to texel (i & 0, i >> 0)
TEST(KernelFold, OneElementIsOneTexel) {
    // Given
    const uint32_t count = 1;

    // When
    const glcb::kernel::Fold fold = glcb::kernel::fold(count, 2048);
    const glcb::kernel::Shape shape = glcb::kernel::shape(fold, count);

    // Then
    EXPECT_EQ(fold.width, 1u);
    EXPECT_EQ(fold.rows, 1u);
    EXPECT_EQ(shape.mask, 0);
    EXPECT_EQ(shape.shift, 0);
}

// Scenario: a large array folds into rows of 4096
//   Given 100000 elements and a context whose textures may be 16384 a side
//   When the array is folded
//   Then its rows are 4096 texels long and there are 25 of them
//   And its shape is mask 4095, shift 12
TEST(KernelFold, ALargeArrayHasRowsOf4096) {
    // Given
    const uint32_t count = 100000;

    // When
    const glcb::kernel::Fold fold = glcb::kernel::fold(count, 16384);
    const glcb::kernel::Shape shape = glcb::kernel::shape(fold, count);

    // Then
    EXPECT_EQ(fold.width, 4096u);
    EXPECT_EQ(fold.rows, 25u);
    EXPECT_EQ(shape.mask, 4095);
    EXPECT_EQ(shape.count, 100000);
    EXPECT_EQ(shape.shift, 12);
}

// Scenario: the last row may be exactly full
//   Given 8192 elements
//   When the array is folded
//   Then there are 2 rows of 4096, not 3
TEST(KernelFold, AFullLastRowAddsNoRow) {
    // Given
    const uint32_t count = 8192;

    // When
    const glcb::kernel::Fold fold = glcb::kernel::fold(count, 16384);

    // Then
    EXPECT_EQ(fold.width, 4096u);
    EXPECT_EQ(fold.rows, 2u);
}

// Scenario: a context with small textures gets shorter rows
//   Given 100000 elements and a context whose textures may be 2048 a side
//   When the array is folded
//   Then its rows are 2048 texels long and there are 49 of them
TEST(KernelFold, RowsAreNoLongerThanTheContextsTextures) {
    // Given
    const uint32_t count = 100000;

    // When
    const glcb::kernel::Fold fold = glcb::kernel::fold(count, 2048);

    // Then
    EXPECT_EQ(fold.width, 2048u);
    EXPECT_EQ(fold.rows, 49u);
}

// Scenario: a texture limit that is not a power of two is rounded down for the rows
//   Given 5000 elements and a context whose textures may be 3000 a side
//   When the array is folded
//   Then its rows are 2048 texels long and there are 3 of them
TEST(KernelFold, AnOddTextureLimitRoundsTheRowDown) {
    // Given
    const uint32_t count = 5000;

    // When
    const glcb::kernel::Fold fold = glcb::kernel::fold(count, 3000);

    // Then
    EXPECT_EQ(fold.width, 2048u);
    EXPECT_EQ(fold.rows, 3u);
}

// Scenario: an array that needs more rows than a texture has does not fold
//   Given a context whose textures may be 2048 a side, which is 4194304 texels
//   When 4194304 elements are folded, and then one more
//   Then the first is 2048 rows and the second has no fold
TEST(KernelFold, AnArrayLargerThanATextureDoesNotFold) {
    // Given
    const uint32_t side = 2048;

    // When
    const glcb::kernel::Fold fits = glcb::kernel::fold(side * side, side);
    const glcb::kernel::Fold over = glcb::kernel::fold(side * side + 1, side);

    // Then
    EXPECT_EQ(fits.width, 2048u);
    EXPECT_EQ(fits.rows, 2048u);
    EXPECT_EQ(over.width, 0u);
    EXPECT_EQ(over.rows, 0u);
}

// Scenario: an array too large for rows of 4096 takes longer rows
//   Given 67108864 elements and a context whose textures may be 8192 a side: rows of 4096 would be 16384 of them
//   When the array is folded
//   Then its rows are 8192 texels long and there are 8192 of them
//   And its shape is mask 8191, shift 13
TEST(KernelFold, AnArrayTooLargeForRowsOf4096TakesLongerRows) {
    // Given
    const uint32_t count = 1u << 26;

    // When
    const glcb::kernel::Fold fold = glcb::kernel::fold(count, 8192);
    const glcb::kernel::Shape shape = glcb::kernel::shape(fold, count);

    // Then
    EXPECT_EQ(fold.width, 8192u);
    EXPECT_EQ(fold.rows, 8192u);
    EXPECT_EQ(shape.mask, 8191);
    EXPECT_EQ(shape.shift, 13);
}

// Scenario: rows stay 4096 long wherever the array fits in them
//   Given 67108864 elements where textures may be 16384 a side, and 33554432 where they may be 8192
//   When each is folded
//   Then both have rows of 4096: 16384 of them and 8192 of them, the most their textures hold
//   And one element more than the second takes rows of 8192, and 4097 of them
TEST(KernelFold, RowsStay4096WhereTheArrayFitsInThem) {
    // Given
    const uint32_t tall = 1u << 26, full = 1u << 25;

    // When
    const glcb::kernel::Fold ofTall = glcb::kernel::fold(tall, 16384);
    const glcb::kernel::Fold ofFull = glcb::kernel::fold(full, 8192);
    const glcb::kernel::Fold oneMore = glcb::kernel::fold(full + 1, 8192);

    // Then
    EXPECT_EQ(ofTall.width, 4096u);
    EXPECT_EQ(ofTall.rows, 16384u);
    EXPECT_EQ(ofFull.width, 4096u);
    EXPECT_EQ(ofFull.rows, 8192u);
    EXPECT_EQ(oneMore.width, 8192u);
    EXPECT_EQ(oneMore.rows, 4097u);
}

// Scenario: a texture limit that is not a power of two widens the rows no further than the power below it
//   Given a context whose textures may be 16383 a side, as some report
//   When 67108864 elements are folded, then as many as rows of 8192 hold there, then one more
//   Then the first two have rows of 8192, 8192 and 16383 of them, and the last has no fold
TEST(KernelFold, AnOddTextureLimitWidensToThePowerOfTwoBelowIt) {
    // Given
    const uint32_t side = 16383;

    // When
    const glcb::kernel::Fold fold = glcb::kernel::fold(1u << 26, side);
    const glcb::kernel::Fold most = glcb::kernel::fold(8192u * side, side);
    const glcb::kernel::Fold over = glcb::kernel::fold(8192u * side + 1, side);

    // Then
    EXPECT_EQ(fold.width, 8192u);
    EXPECT_EQ(fold.rows, 8192u);
    EXPECT_EQ(most.width, 8192u);
    EXPECT_EQ(most.rows, 16383u);
    EXPECT_EQ(over.width, 0u);
    EXPECT_EQ(over.rows, 0u);
}

// Scenario: the largest count folds without wrapping round
//   Given 4294967295 elements and a context whose textures may be 65536 a side
//   When the array is folded
//   Then it has 65536 rows of 65536: no sum of the count and a row wrapped past 32 bits
TEST(KernelFold, TheLargestCountFoldsWithoutWrapping) {
    // Given
    const uint32_t count = 0xffffffffu;

    // When
    const glcb::kernel::Fold fold = glcb::kernel::fold(count, 65536);

    // Then
    EXPECT_EQ(fold.width, 65536u);
    EXPECT_EQ(fold.rows, 65536u);
}

// Scenario: an empty array still has a texel to be a texture
//   Given no elements
//   When the array is folded
//   Then it is 1 x 1
TEST(KernelFold, AnEmptyArrayIsOneTexel) {
    // Given
    const uint32_t count = 0;

    // When
    const glcb::kernel::Fold fold = glcb::kernel::fold(count, 2048);

    // Then
    EXPECT_EQ(fold.width, 1u);
    EXPECT_EQ(fold.rows, 1u);
}


namespace {
const Type ivec2{Scalar::I32, 2}, uvec3{Scalar::U32, 3}, i32{Scalar::I32, 1};

// What a context with float colour buffers allows.
glcb::kernel::Profile floatTargets() {
    glcb::kernel::Profile profile;
    profile.floatTargets = true;
    return profile;
}

// Changes vel by the acceleration gravity() left in the element.
Kernel kick() {
    Kernel k;
    k.name = "kick";
    k.in = {{"vel", vec4}};
    k.out = {{"vel", vec4}};
    k.params = {{"dt", f32}};
    k.body = "s.vel.xyz += s.acc * P.dt;";
    return k;
}

// Writes n arrays of uint and reads nothing.
Kernel fan(size_t n) {
    Kernel k;
    k.name = "fan";
    for (size_t j = 0; j < n; ++j) {
        k.out.push_back({"o" + std::to_string(j), u32});
        k.body += "s.o" + std::to_string(j) + " = uint(gid);\n";
    }
    return k;
}
}  // namespace

// Scenario: arrays with no stated home make a fragment grid program
//   Given the N-body program: gravity, then kick, then move, with an empty layout
//   And a context with float colour buffers
//   When it is planned
//   Then the backend is Grid and nothing is captured
//   And the vertex shader is a triangle over the whole target, with no input
//   And vel and pos are vec4 outputs at colour attachments 0 and 1
//   And an element is the fragment's texel: gid is its row, shifted by the row length the last
//     entry of the shape block gives, plus its column
//   And fragments past the launch count are discarded
//   And bodies is gathered through the sampler on unit 0 and entry 0 of the shape block, as in a feedback program
//   And pos and vel are fetched from the fragment's own texel of the samplers on the units after it
TEST(KernelGrid, ArraysWithNoStatedHomeMakeAFragmentGridProgram) {
    // Given
    const Kernel g = gravity(), k = kick(), m = move();
    const glcb::kernel::Program program{{&g, &k, &m}};

    // When
    const Plan p = glcb::kernel::plan(program, {}, floatTargets());

    // Then
    ASSERT_EQ(p.backend, Backend::Grid) << p.why;
    EXPECT_THAT(p.desc.varyings, IsEmpty());
    EXPECT_THAT(names(p.arrays.in), ElementsAre("pos", "vel"));
    EXPECT_THAT(names(p.arrays.out), ElementsAre("vel", "pos"));
    EXPECT_THAT(names(p.gathers), ElementsAre("bodies"));
    EXPECT_THAT(p.desc.vertex, HasSubstr("gl_VertexID"));
    EXPECT_THAT(p.desc.vertex, Not(HasSubstr(" in ")));
    EXPECT_THAT(p.desc.vertex, Not(HasSubstr("uniform")));
    const std::string& f = p.desc.fragment;
    EXPECT_THAT(f, HasSubstr("uniform sampler2D glcb_i0;\nuniform sampler2D glcb_i1;\n"));
    EXPECT_THAT(f, HasSubstr("layout(location = 0) out vec4 glcb_o0;\nlayout(location = 1) out vec4 glcb_o1;\n"));
    EXPECT_THAT(f, HasSubstr("layout(std140) uniform glcb_Shape {\n  ivec4 arr[2];\n} S;\n"));
    EXPECT_THAT(f, HasSubstr("void main() {\n  ivec2 at = ivec2(gl_FragCoord.xy);\n  int gid = (at.y << S.arr[1].z) + at.x;\n"
                             "  if (gid >= D.launch.x) discard;\n  State s;\n"));
    EXPECT_THAT(f, HasSubstr("  s.pos = texelFetch(glcb_i0, at, 0);\n  s.acc = vec3(0);\n  s.vel = texelFetch(glcb_i1, at, 0);\n"));
    EXPECT_THAT(f, HasSubstr("  k0_gravity(s, gid, D.launch.w);\n  k1_kick(s, gid, D.launch.w);\n  k2_move(s, gid, D.launch.w);\n  glcb_o0 = s.vel;\n  glcb_o1 = s.pos;\n}\n"));
    EXPECT_THAT(f, HasSubstr("vec4 load_bodies(int i) { return texelFetch(glcb_t0, ivec2(i & S.arr[0].x, i >> S.arr[0].z), 0); }"));
    EXPECT_THAT(f, Not(HasSubstr("gl_VertexID")));
    ASSERT_EQ(p.desc.samplers.size(), 3u);
    EXPECT_EQ(p.desc.samplers[0].name, "glcb_t0");
    EXPECT_EQ(p.desc.samplers[0].index, 0u);
    EXPECT_EQ(p.desc.samplers[1].name, "glcb_i0");
    EXPECT_EQ(p.desc.samplers[1].index, 1u);
    EXPECT_EQ(p.desc.samplers[2].name, "glcb_i1");
    EXPECT_EQ(p.desc.samplers[2].index, 2u);
    ASSERT_EQ(p.desc.blocks.size(), 2u);
    EXPECT_EQ(p.desc.blocks[0].name, "glcb_Params");
    EXPECT_EQ(p.desc.blocks[0].index, glcb::kernel::kParamsSlot);
    EXPECT_EQ(p.desc.blocks[1].name, "glcb_Shape");
    EXPECT_EQ(p.desc.blocks[1].index, glcb::kernel::kShapeSlot);
}

// Scenario: a layout that puts every array in a texture is the empty layout spelled out
//   Given the particle step, once with an empty layout and once with every array named as a texture
//   When both are planned
//   Then both are the same grid program
TEST(KernelGrid, EveryArrayNamedAsATextureIsTheEmptyLayout) {
    // Given
    const Kernel k = step();
    Layout textures;
    textures.in.assign(2, Home::Texture);
    textures.out.assign(2, Home::Texture);

    // When
    const Plan byDefault = glcb::kernel::plan({{&k}}, {}, floatTargets());
    const Plan named = glcb::kernel::plan({{&k}}, textures, floatTargets());

    // Then
    ASSERT_EQ(byDefault.backend, Backend::Grid) << byDefault.why;
    ASSERT_EQ(named.backend, Backend::Grid) << named.why;
    EXPECT_EQ(glcb::key(named.desc), glcb::key(byDefault.desc));
}

// Scenario: the grid program carries the same parameter block as the feedback program
//   Given accelerate then move, whose parameters are 16 bytes each, in textures and in buffers
//   When both are planned
//   Then both blocks are 48 bytes: the launch and one struct per kernel
//   And the grid's fragment shader declares the block and gives each kernel its own struct as P
//   And its vertex shader has no block
TEST(KernelGrid, TheParameterBlockIsTheSameAsTheFeedbackPrograms) {
    // Given
    const Kernel a = accelerate(), m = move();
    const glcb::kernel::Program program{{&a, &m}};

    // When
    const Plan grid = glcb::kernel::plan(program, {}, floatTargets());
    const Plan feedback = glcb::kernel::plan(program, buffers(program));

    // Then
    ASSERT_EQ(grid.backend, Backend::Grid) << grid.why;
    ASSERT_EQ(feedback.backend, Backend::Feedback) << feedback.why;
    EXPECT_EQ(grid.blockBytes, 48u);
    EXPECT_EQ(grid.blockBytes, feedback.blockBytes);
    EXPECT_EQ(grid.paramSizes, feedback.paramSizes);
    EXPECT_THAT(grid.desc.fragment, HasSubstr("  ivec4 launch;\n  P0_accelerate k0;\n  P1_move k1;\n} D;\n"));
    EXPECT_THAT(grid.desc.fragment, HasSubstr("#define P D.k1\nvoid k1_move(inout State s, int gid, int iter) {\n" + m.body + "\n}\n#undef P\n"));
    EXPECT_THAT(grid.desc.vertex, Not(HasSubstr("glcb_Params")));
}

// Scenario: narrow and integer arrays are fetched and written as their own type
//   Given a kernel that reads a float, a vec3, an ivec2 and a uint and writes an ivec2, a uvec3 and a float
//   And a context with float colour buffers
//   When it is planned with no layout
//   Then each input has the sampler of its kind, and the kinds that have no default precision get one
//   And each fetch keeps the lanes of its type
//   And each output is declared with its own type, with no interpolation qualifier
TEST(KernelGrid, NarrowAndIntegerArraysKeepTheirType) {
    // Given
    Kernel k;
    k.name = "sort";
    k.in = {{"w", f32}, {"n", vec3}, {"cell", ivec2}, {"key", u32}};
    k.out = {{"cell", ivec2}, {"tag", uvec3}, {"w", f32}};
    k.body = "s.tag = uvec3(s.key);";

    // When
    const Plan p = glcb::kernel::plan({{&k}}, {}, floatTargets());

    // Then
    ASSERT_EQ(p.backend, Backend::Grid) << p.why;
    const std::string& f = p.desc.fragment;
    EXPECT_THAT(f, HasSubstr("precision highp sampler2D;\nprecision highp isampler2D;\nprecision highp usampler2D;\n"));
    EXPECT_THAT(f, HasSubstr("uniform sampler2D glcb_i0;\nuniform sampler2D glcb_i1;\nuniform isampler2D glcb_i2;\n"
                             "uniform usampler2D glcb_i3;\n"));
    EXPECT_THAT(f, HasSubstr("  s.w = texelFetch(glcb_i0, at, 0).x;\n  s.n = texelFetch(glcb_i1, at, 0).xyz;\n"
                             "  s.cell = texelFetch(glcb_i2, at, 0).xy;\n  s.key = texelFetch(glcb_i3, at, 0).x;\n"
                             "  s.tag = uvec3(0);\n"));
    EXPECT_THAT(f, HasSubstr("layout(location = 0) out ivec2 glcb_o0;\nlayout(location = 1) out uvec3 glcb_o1;\n"
                             "layout(location = 2) out float glcb_o2;\n"));
    EXPECT_THAT(f, Not(HasSubstr("flat")));
}

// Scenario: a grid program finds its element through the shape block, not the launch
//   Given a kernel that numbers an array and gathers nothing, planned with the array in a texture
//   And the same kernel planned with the array in a buffer
//   When the two plans are compared
//   Then the grid program has a shape block of one entry, bound to its slot: how its own arrays are folded
//   And its gid is the fragment's row shifted by that entry's row length, plus its column
//   And the launch's row length, which is the caller's, is not read
//   And the feedback program has no shape block
TEST(KernelGrid, AGridProgramFindsItsElementThroughTheShapeBlock) {
    // Given
    const Kernel k = fan(1);

    // When
    const Plan grid = glcb::kernel::plan({{&k}}, {});
    const Plan feedback = glcb::kernel::plan({{&k}}, buffers(k));

    // Then
    ASSERT_EQ(grid.backend, Backend::Grid) << grid.why;
    const std::string& f = grid.desc.fragment;
    EXPECT_THAT(f, HasSubstr("layout(std140) uniform glcb_Shape {\n  ivec4 arr[1];\n} S;\n"));
    EXPECT_THAT(f, HasSubstr("  int gid = (at.y << S.arr[0].z) + at.x;\n"));
    EXPECT_THAT(f, Not(HasSubstr("launch.z")));
    ASSERT_EQ(grid.desc.blocks.size(), 2u);
    EXPECT_EQ(grid.desc.blocks[1].name, "glcb_Shape");
    EXPECT_EQ(grid.desc.blocks[1].index, glcb::kernel::kShapeSlot);
    ASSERT_EQ(feedback.backend, Backend::Feedback) << feedback.why;
    EXPECT_EQ(feedback.desc.blocks.size(), 1u);
    EXPECT_THAT(feedback.desc.vertex, Not(HasSubstr("glcb_Shape")));
}

// Scenario: a kernel's body sees which step of a repeated dispatch it runs
//   Given a kernel whose body adds iter to the element
//   When it is planned over buffers, and over textures
//   Then in both programs its function takes iter after gid
//   And main hands it the fourth number of the launch, which is where a dispatch puts its step
TEST(KernelStep, AKernelSeesTheStepOfARepeatedDispatch) {
    // Given
    Kernel k;
    k.name = "tally";
    k.in = k.out = {{"x", {Scalar::U32, 1}}};
    k.body = "s.x += uint(iter);";

    // When
    const Plan feedback = glcb::kernel::plan({{&k}}, buffers(k));
    const Plan grid = glcb::kernel::plan({{&k}}, {});

    // Then
    ASSERT_EQ(feedback.backend, Backend::Feedback) << feedback.why;
    ASSERT_EQ(grid.backend, Backend::Grid) << grid.why;
    for (const std::string* src : {&feedback.desc.vertex, &grid.desc.fragment}) {
        EXPECT_THAT(*src, HasSubstr("void k0_tally(inout State s, int gid, int iter) {\ns.x += uint(iter);\n}\n"));
        EXPECT_THAT(*src, HasSubstr("  k0_tally(s, gid, D.launch.w);\n"));
    }
}

// Scenario: a dispatch draws only the rows its elements take
//   Given a texture folded into 16 rows of 64
//   When dispatches of 0, 1, 64, 65 and 1000 elements ask how many rows they cover
//   Then they cover 0, 1, 1, 2 and 16
TEST(KernelFold, ADispatchDrawsOnlyTheRowsItsElementsTake) {
    // Given
    const glcb::kernel::Fold fold{64, 16};

    // When / Then
    EXPECT_EQ(glcb::kernel::rowsOf(fold, 0), 0u);
    EXPECT_EQ(glcb::kernel::rowsOf(fold, 1), 1u);
    EXPECT_EQ(glcb::kernel::rowsOf(fold, 64), 1u);
    EXPECT_EQ(glcb::kernel::rowsOf(fold, 65), 2u);
    EXPECT_EQ(glcb::kernel::rowsOf(fold, 1000), 16u);
}

// Scenario: a float array in a texture needs a context that can draw into float textures
//   Given a context without float colour buffers, which is what GLES 3.0 promises
//   When a kernel that writes a uint and then a float is planned, and one that writes only a uint
//   Then the first is refused and the reason names the float array
//   And the second is a grid program
TEST(KernelGrid, AFloatArrayInATextureNeedsFloatColourBuffers) {
    // Given
    Kernel mixed;
    mixed.name = "mixed";
    mixed.out = {{"id", u32}, {"x", f32}};
    mixed.body = "s.id = uint(gid);\ns.x = float(gid);";
    const Kernel ids = fan(1);

    // When
    const Plan refused = glcb::kernel::plan({{&mixed}}, {});
    const Plan planned = glcb::kernel::plan({{&ids}}, {});

    // Then
    EXPECT_EQ(refused.backend, Backend::None);
    EXPECT_EQ(refused.why, "x is a float array written into a texture, which this context cannot draw into "
                           "(no EXT_color_buffer_float)");
    EXPECT_EQ(planned.backend, Backend::Grid) << planned.why;
}

// Scenario: a float array that is only read needs no float colour buffers
//   Given a kernel that reads a float array and writes an int, and a context without float colour buffers
//   When it is planned with no layout
//   Then it is a grid program: any GLES 3.0 context samples a float texture
TEST(KernelGrid, AFloatArrayThatIsOnlyReadNeedsNoFloatColourBuffers) {
    // Given
    Kernel k;
    k.name = "bin";
    k.in = {{"x", f32}};
    k.out = {{"cell", i32}};
    k.body = "s.cell = int(floor(s.x));";

    // When
    const Plan p = glcb::kernel::plan({{&k}}, {});

    // Then
    EXPECT_EQ(p.backend, Backend::Grid) << p.why;
}

// Scenario: a program without inputs goes where its outputs live
//   Given a kernel that writes one uint array and reads nothing
//   When it is planned with the output in a buffer, and with no layout
//   Then the first is a feedback program and the second a grid program
TEST(KernelGrid, AProgramWithoutInputsGoesWhereItsOutputsLive) {
    // Given
    const Kernel k = fan(1);

    // When
    const Plan inBuffer = glcb::kernel::plan({{&k}}, buffers(k));
    const Plan inTexture = glcb::kernel::plan({{&k}}, {});

    // Then
    EXPECT_EQ(inBuffer.backend, Backend::Feedback) << inBuffer.why;
    EXPECT_EQ(inTexture.backend, Backend::Grid) << inTexture.why;
    EXPECT_THAT(inTexture.desc.fragment, Not(HasSubstr("sampler")));
}

// Scenario: a grid program writes no more arrays than a framebuffer has colour attachments
//   Given a kernel that writes 5 arrays, and one that writes 4
//   When they are planned for a context with 4 colour attachments, and the first again for one with 8
//   Then the first is refused with both numbers, and the other two are grid programs
TEST(KernelGrid, WritesNoMoreArraysThanAFramebufferHasAttachments) {
    // Given
    const Kernel five = fan(5), four = fan(4);
    glcb::kernel::Profile wide;
    wide.drawBuffers = 8;

    // When
    const Plan refused = glcb::kernel::plan({{&five}}, {});
    const Plan fits = glcb::kernel::plan({{&four}}, {});
    const Plan onWide = glcb::kernel::plan({{&five}}, {}, wide);

    // Then
    EXPECT_EQ(refused.backend, Backend::None);
    EXPECT_EQ(refused.why, "the program writes 5 arrays and a framebuffer has 4 colour attachments");
    EXPECT_EQ(fits.backend, Backend::Grid) << fits.why;
    EXPECT_EQ(onWide.backend, Backend::Grid) << onWide.why;
}

// Scenario: inputs and gathers share the texture units of a fragment shader
//   Given a kernel that reads 3 arrays and gathers 2
//   When it is planned for a context whose fragment shaders sample 4 units, and for one with 5
//   Then the first is refused with the numbers, and the second is a grid program
//   And its gathers sit on the first units and its inputs on the ones after
TEST(KernelGrid, InputsAndGathersShareTheFragmentShadersUnits) {
    // Given
    Kernel k;
    k.name = "join";
    k.in = {{"a", u32}, {"b", u32}, {"c", u32}};
    k.gather = {{"left", u32}, {"right", u32}};
    k.out = {{"sum", u32}};
    k.body = "s.sum = s.a + s.b + s.c + load_left(gid) + load_right(gid);";
    glcb::kernel::Profile four, five;
    four.fragmentUnits = 4;
    five.fragmentUnits = 5;

    // When
    const Plan refused = glcb::kernel::plan({{&k}}, {}, four);
    const Plan planned = glcb::kernel::plan({{&k}}, {}, five);

    // Then
    EXPECT_EQ(refused.backend, Backend::None);
    EXPECT_EQ(refused.why, "the program reads 3 arrays and gathers 2, and a fragment shader has 4 texture units");
    ASSERT_EQ(planned.backend, Backend::Grid) << planned.why;
    ASSERT_EQ(planned.desc.samplers.size(), 5u);
    EXPECT_EQ(planned.desc.samplers[1].name, "glcb_t1");
    EXPECT_EQ(planned.desc.samplers[1].index, 1u);
    EXPECT_EQ(planned.desc.samplers[2].name, "glcb_i0");
    EXPECT_EQ(planned.desc.samplers[2].index, 2u);
    EXPECT_EQ(planned.desc.samplers[4].name, "glcb_i2");
    EXPECT_EQ(planned.desc.samplers[4].index, 4u);
}

// Scenario: the limits of a capture do not bind a grid program
//   Given a kernel that writes 5 arrays, a context that captures 4 and has 8 colour attachments
//   And a kernel that gathers 2 arrays in a context whose vertex shaders sample 1 unit
//   When each is planned with no layout
//   Then both are grid programs
TEST(KernelGrid, TheLimitsOfACaptureDoNotBindAGridProgram) {
    // Given
    const Kernel five = fan(5);
    Kernel k;
    k.name = "join";
    k.gather = {{"left", u32}, {"right", u32}};
    k.out = {{"sum", u32}};
    k.body = "s.sum = load_left(gid) + load_right(gid);";
    glcb::kernel::Profile profile;
    profile.drawBuffers = 8;
    profile.vertexUnits = 1;
    profile.attributes = 0;

    // When
    const Plan wide = glcb::kernel::plan({{&five}}, {}, profile);
    const Plan gathers = glcb::kernel::plan({{&k}}, {}, profile);

    // Then
    EXPECT_EQ(wide.backend, Backend::Grid) << wide.why;
    EXPECT_EQ(gathers.backend, Backend::Grid) << gathers.why;
}

// Scenario: the limits of a framebuffer do not bind a feedback program
//   Given the particle step in buffers, which writes 2 float arrays and reads 2
//   And a context with 1 colour attachment, 1 fragment texture unit and no float colour buffers
//   When it is planned
//   Then it is a feedback program
TEST(KernelGrid, TheLimitsOfAFramebufferDoNotBindAFeedbackProgram) {
    // Given
    const Kernel k = step();
    glcb::kernel::Profile profile;
    profile.drawBuffers = 1;
    profile.fragmentUnits = 1;

    // When
    const Plan p = glcb::kernel::plan({{&k}}, buffers(k), profile);

    // Then
    EXPECT_EQ(p.backend, Backend::Feedback) << p.why;
}

// Scenario: a grid program's parameters fit a uniform block too
//   Given accelerate then move in textures, and a context whose uniform blocks hold 32 bytes
//   When the program is planned
//   Then it is refused: the launch and the two structs take 48
TEST(KernelGrid, AGridProgramsParametersFitAUniformBlock) {
    // Given
    const Kernel a = accelerate(), m = move();
    glcb::kernel::Profile profile = floatTargets();
    profile.blockBytes = 32;

    // When
    const Plan p = glcb::kernel::plan({{&a, &m}}, {}, profile);

    // Then
    EXPECT_EQ(p.backend, Backend::None);
    EXPECT_EQ(p.why, "the launch and the parameters take 48 bytes and a uniform block holds 32");
}

// Scenario: a three-lane array takes four-lane texels
//   Given the four widths an element can have
//   When each is asked how many lanes its texel has
//   Then one, two and four keep theirs and three takes four:
//     GLES 3.0 draws into no three-channel 32-bit format
TEST(KernelTexels, AThreeLaneArrayTakesFourLaneTexels) {
    // Given / When / Then
    EXPECT_EQ(glcb::kernel::texelLanes({Scalar::F32, 1}), 1u);
    EXPECT_EQ(glcb::kernel::texelLanes({Scalar::I32, 2}), 2u);
    EXPECT_EQ(glcb::kernel::texelLanes({Scalar::U32, 3}), 4u);
    EXPECT_EQ(glcb::kernel::texelLanes({Scalar::F32, 4}), 4u);
}

// Scenario: elements are laid out row after row and the rest of the texture is zero
//   Given 5 elements of three uints and a fold of 2 rows of 4
//   When their texels are laid out
//   Then there are 8 texels of 4 lanes
//   And texel i holds element i with a zero in its fourth lane
//   And the 3 texels past the last element are zeros
TEST(KernelTexels, ElementsAreLaidOutRowAfterRowAndTheRestIsZero) {
    // Given
    const uint32_t elements[15] = {10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42, 50, 51, 52};

    // When
    const std::vector<uint32_t> t = glcb::kernel::texels(elements, uvec3, 5, {4, 2});

    // Then
    EXPECT_THAT(t, ElementsAre(10, 11, 12, 0, 20, 21, 22, 0, 30, 31, 32, 0, 40, 41, 42, 0,  // the first row
                               50, 51, 52, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
}

// Scenario: a narrow array keeps its lanes, bit for bit
//   Given 3 pairs of floats, one of them negative zero and a NaN, and a fold of one row of 4
//   When their texels are laid out
//   Then there are 4 texels of 2 lanes, the first 3 holding the bits of the elements
TEST(KernelTexels, ANarrowArrayKeepsItsLanesBitForBit) {
    // Given
    const float elements[6] = {1.5f, -0.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f, -3.25f, 1e-30f};
    uint32_t bits[6];
    std::memcpy(bits, elements, sizeof bits);

    // When
    const std::vector<uint32_t> t = glcb::kernel::texels(elements, {Scalar::F32, 2}, 3, {4, 1});

    // Then
    EXPECT_THAT(t, ElementsAre(bits[0], bits[1], bits[2], bits[3], bits[4], bits[5], 0, 0));
}

// Scenario: an array that fills its texture leaves nothing over
//   Given 4 vec4 elements and a fold of 2 rows of 2
//   When their texels are laid out
//   Then they are the elements' own 16 numbers
TEST(KernelTexels, AnArrayThatFillsItsTextureLeavesNothingOver) {
    // Given
    uint32_t elements[16];
    for (uint32_t i = 0; i < 16; ++i) elements[i] = i * 3 + 1;

    // When
    const std::vector<uint32_t> t = glcb::kernel::texels(elements, {Scalar::I32, 4}, 4, {2, 2});

    // Then
    EXPECT_EQ(t, std::vector<uint32_t>(elements, elements + 16));
}

namespace {

// A kernel that writes one float array called `out`, and what plan() says to it alone, over buffers.
Kernel writes(const std::string& out) {
    Kernel k;
    k.name = "k";
    k.out = {{out, f32}};
    return k;
}
std::string refusal(const Kernel& k) {
    const Plan p = glcb::kernel::plan({{&k}}, buffers(k));
    EXPECT_EQ(p.backend, Backend::None);
    EXPECT_EQ(p.desc.vertex, "");
    return p.why;
}

}  // namespace

// Scenario: an array, a temporary or a parameter named with a word of GLSL is refused
//   Given kernels that read an array called flat, write one called sample, keep a
//     temporary called input and take a parameter called filter
//   When each is planned alone, over buffers and over textures
//   Then nothing is planned, and the reason names the kernel, what was named and the word:
//     the name would be a member of a struct in the shader, which does not compile
TEST(KernelNames, AMemberNamedWithAWordOfGlslIsRefused) {
    // Given
    Kernel reads = writes("x");
    reads.name = "reads";
    reads.in = {{"flat", f32}};
    const Kernel sampled = writes("sample");
    Kernel keeps = writes("x");
    keeps.temps = {{"input", f32}};
    Kernel scales = writes("x");
    scales.name = "scales";
    scales.params = {{"filter", f32}};

    // When
    const std::string read = refusal(reads), written = refusal(sampled), kept = refusal(keeps), taken = refusal(scales);
    const Plan overTextures = glcb::kernel::plan({{&sampled}}, {});

    // Then
    EXPECT_EQ(read, "array 'flat' of kernel reads is a word GLSL ES 3.00 keeps for itself");
    EXPECT_EQ(written, "array 'sample' of kernel k is a word GLSL ES 3.00 keeps for itself");
    EXPECT_EQ(kept, "temporary 'input' of kernel k is a word GLSL ES 3.00 keeps for itself");
    EXPECT_EQ(taken, "parameter 'filter' of kernel scales is a word GLSL ES 3.00 keeps for itself");
    EXPECT_EQ(overTextures.backend, Backend::None);
    EXPECT_EQ(overTextures.why, written);
}

// Scenario: every word in the table of GLSL's words is refused as the name of an array
//   Given the keywords and reserved words of GLSL ES 3.00 the planner knows
//   When a kernel that writes an array called by each is planned
//   Then each is refused as a word GLSL keeps
//   And the table holds the ones a kernel is most likely to meet, each word once
TEST(KernelNames, EveryWordOfGlslIsRefusedAsAnArray) {
    // Given
    std::vector<std::string> words;
    for (const char* word : glcb::kernel::kReservedWords) words.emplace_back(word);

    // When
    std::vector<std::string> planned;
    for (const std::string& word : words)
        if (refusal(writes(word)) != "array '" + word + "' of kernel k is a word GLSL ES 3.00 keeps for itself")
            planned.push_back(word);

    // Then
    EXPECT_THAT(planned, IsEmpty());
    for (const char* likely : {"flat", "sample", "input", "output", "filter", "active", "common", "smooth", "float", "vec3",
                               "uint", "sampler2D", "struct", "in", "out", "true", "discard", "double", "patch", "resource"})
        EXPECT_EQ(std::count(words.begin(), words.end(), likely), 1) << likely;
    std::sort(words.begin(), words.end());
    EXPECT_EQ(std::adjacent_find(words.begin(), words.end()), words.end());
}

// Scenario: a name with a prefix kept for GL is refused
//   Given kernels that write an array called gl_x, keep a temporary called webgl_x
//     and take a parameter called _webgl_x
//   When each is planned
//   Then each is refused with the prefix it starts with: a WebGL2 shader may not declare such a name
TEST(KernelNames, ANameWithAPrefixKeptForGlIsRefused) {
    // Given
    const Kernel gl = writes("gl_x");
    Kernel webgl = writes("x");
    webgl.temps = {{"webgl_x", f32}};
    Kernel underscored = writes("x");
    underscored.params = {{"_webgl_x", f32}};

    // When
    const std::string a = refusal(gl), b = refusal(webgl), c = refusal(underscored);

    // Then
    EXPECT_EQ(a, "array 'gl_x' of kernel k starts with gl_, which a WebGL2 shader may not start a name with");
    EXPECT_EQ(b, "temporary 'webgl_x' of kernel k starts with webgl_, which a WebGL2 shader may not start a name with");
    EXPECT_EQ(c, "parameter '_webgl_x' of kernel k starts with _webgl_, which a WebGL2 shader may not start a name with");
}

// Scenario: two underscores in a row in a name of the shader are refused
//   Given a kernel that writes an array called a__b
//   And a second kernel of a program called _tail, and one that gathers an array called _far:
//     their names follow a prefix and an underscore in the shader
//   When each is planned
//   Then each is refused, the last two with the name of the shader that would hold the two underscores
TEST(KernelNames, TwoUnderscoresInARowAreRefused) {
    // Given
    const Kernel member = writes("a__b");
    const Kernel first = writes("x");
    Kernel second = writes("x");
    second.name = "_tail";
    Kernel inside = writes("x");
    inside.name = "a__b";
    Kernel gathers = writes("x");
    gathers.gather = {{"_far", f32}};
    const glcb::kernel::Program fused{{&first, &second}};

    // When
    const std::string inAMember = refusal(member), inAGather = refusal(gathers), inAName = refusal(inside);
    const Plan inAKernel = glcb::kernel::plan(fused, buffers(first));

    // Then
    EXPECT_EQ(inAMember, "array 'a__b' of kernel k has two underscores in a row, which GLSL keeps for itself");
    EXPECT_EQ(inAKernel.backend, Backend::None);
    EXPECT_EQ(inAKernel.why, "kernel '_tail' puts two underscores in a row into k1__tail, which GLSL keeps for itself");
    EXPECT_EQ(inAName, "kernel 'a__b' puts two underscores in a row into k0_a__b, which GLSL keeps for itself");
    EXPECT_EQ(inAGather,
              "gathered array '_far' of kernel k puts two underscores in a row into load__far, which GLSL keeps for itself");
}

// Scenario: a name that is not an identifier is refused
//   Given kernels that write an array with no name, ones called 2x and 9lives, one called "a b",
//     and ones called pos[0], a|b and by a word that is not ASCII
//   And a kernel called a-b, and one that gathers an array called "a b"
//   When each is planned
//   Then each is refused with what a name is made of
TEST(KernelNames, ANameThatIsNotAnIdentifierIsRefused) {
    // Given
    Kernel dashed = writes("x");
    dashed.name = "a-b";
    Kernel gathers = writes("x");
    gathers.gather = {{"a b", f32}};
    Kernel taken = writes("x");
    taken.params = {{"dt!", f32}};

    // When
    const std::string none = refusal(writes("")), digit = refusal(writes("2x")), spaced = refusal(writes("a b"));
    const std::string kernel = refusal(dashed), gathered = refusal(gathers), parameter = refusal(taken);
    const std::string indexed = refusal(writes("pos[0]")), piped = refusal(writes("a|b")), nine = refusal(writes("9lives"));
    const std::string korean = refusal(writes("\xEC\x9C\x84\xEC\xB9\x98"));

    // Then
    const std::string identifier = " is not an identifier: letters, digits and underscores, the first not a digit";
    EXPECT_EQ(none, "array '' of kernel k" + identifier);
    EXPECT_EQ(digit, "array '2x' of kernel k" + identifier);
    EXPECT_EQ(spaced, "array 'a b' of kernel k" + identifier);
    EXPECT_EQ(parameter, "parameter 'dt!' of kernel k" + identifier);
    EXPECT_EQ(nine, "array '9lives' of kernel k" + identifier);
    EXPECT_EQ(indexed, "array 'pos[0]' of kernel k" + identifier);
    EXPECT_EQ(piped, "array 'a|b' of kernel k" + identifier);
    EXPECT_EQ(korean, "array '\xEC\x9C\x84\xEC\xB9\x98' of kernel k" + identifier);
    EXPECT_EQ(kernel, "kernel 'a-b' is not named with letters, digits and underscores alone");
    EXPECT_EQ(gathered, "gathered array 'a b' of kernel k is not named with letters, digits and underscores alone");
}

// Scenario: a name that only follows a prefix in the shader may be a word of GLSL
//   Given a kernel called flat that takes a parameter and gathers an array called sample,
//     and a kernel called 2x fused after it
//   When the program is planned
//   Then it is planned: the shader spells them k0_flat, P0_flat, load_sample and k1_2x
TEST(KernelNames, ANameThatFollowsAPrefixMayBeAWordOfGlsl) {
    // Given
    Kernel flat = writes("x");
    flat.name = "flat";
    flat.params = {{"k", f32}};
    flat.gather = {{"sample", f32}};
    flat.body = "s.x = load_sample(gid) * P.k;";
    Kernel digits = writes("x");
    digits.name = "2x";
    digits.body = "s.x *= 2.0;";
    const glcb::kernel::Program fused{{&flat, &digits}};

    // When
    const Plan p = glcb::kernel::plan(fused, buffers(fused));

    // Then
    ASSERT_EQ(p.backend, Backend::Feedback) << p.why;
    EXPECT_TRUE(inOrder(p.desc.vertex, {"struct P0_flat {", "float load_sample(int i)", "void k0_flat(", "void k1_2x("}));
}

// Scenario: names next to the rules are planned
//   Given a kernel whose arrays, temporaries and parameters are called flatten, Flat, _a, a_,
//     gl, glx, webgl, x_1 and main, a_gl_x and a_webgl_x with a kept prefix in the middle, and
//     AZaz09_ with the first and last of each kind of character: none a word of GLSL, none
//     starting with a kept prefix, none with two underscores in a row
//   When it is planned
//   Then it is planned
TEST(KernelNames, NamesNextToTheRulesArePlanned) {
    // Given
    Kernel k;
    k.name = "a_";
    k.in = {{"flatten", f32}, {"Flat", f32}, {"_a", f32}};
    k.out = {{"a_", f32}, {"gl", f32}, {"x_1", f32}};
    k.temps = {{"main", f32}, {"webgl", f32}, {"a_gl_x", f32}, {"a_webgl_x", f32}, {"AZaz09_", f32}};
    k.params = {{"glx", f32}, {"_", f32}};
    k.gather = {{"a_", f32}, {"", f32}};

    // When
    const Plan p = glcb::kernel::plan({{&k}}, buffers(k));

    // Then
    EXPECT_EQ(p.backend, Backend::Feedback) << p.why;
    EXPECT_EQ(p.why, "");
}

// Scenario: a kernel with parameters names nothing P
//   Given a kernel that takes a parameter called P, and one with a parameter dt that writes an array called P:
//     in the body of a kernel with parameters P stands for them, so s.P and P.P would not compile
//   And a kernel without parameters that writes an array called P, alone and fused before a kernel
//     with parameters that does not name it
//   When each is planned
//   Then the first two are refused with that reason and the other two are planned
TEST(KernelNames, AKernelWithParametersNamesNothingP) {
    // Given
    Kernel parameter = writes("x");
    parameter.params = {{"P", f32}};
    Kernel member = writes("P");
    member.params = {{"dt", f32}};
    const Kernel free = writes("P");
    Kernel scales = writes("x");
    scales.name = "scales";
    scales.params = {{"dt", f32}};
    const glcb::kernel::Program fused{{&free, &scales}};

    // When
    const std::string asParameter = refusal(parameter), asMember = refusal(member);
    const Plan alone = glcb::kernel::plan({{&free}}, buffers(free));
    const Plan together = glcb::kernel::plan(fused, buffers(fused));

    // Then
    EXPECT_EQ(asParameter, "parameter 'P' of kernel k is what the body of a kernel with parameters calls its parameters");
    EXPECT_EQ(asMember, "array 'P' of kernel k is what the body of a kernel with parameters calls its parameters");
    EXPECT_EQ(alone.backend, Backend::Feedback) << alone.why;
    EXPECT_EQ(together.backend, Backend::Feedback) << together.why;
}

// Scenario: the first name that cannot be is the one reported
//   Given a program whose first kernel reads arrays called flat and vec3, gathers ones called
//     "a b" and "c d", writes one called sample, keeps a temporary called gl_t and takes a
//     parameter called filter, and whose second kernel is called a-b
//   When it is planned, and again with the first kernel's names put right one at a time
//   Then the reasons come in the order a reader meets the names: kernel by kernel, the kernel's
//     own name, what it reads, gathers, writes, keeps and takes
TEST(KernelNames, TheFirstNameThatCannotBeIsTheOneReported) {
    // Given
    Kernel first;
    first.name = "first";
    first.in = {{"flat", f32}, {"vec3", f32}};
    first.gather = {{"a b", f32}, {"c d", f32}};
    first.out = {{"sample", f32}};
    first.temps = {{"gl_t", f32}};
    first.params = {{"filter", f32}};
    Kernel second = writes("x");
    second.name = "a-b";
    const glcb::kernel::Program fused{{&first, &second}};
    const auto why = [&] { return glcb::kernel::plan(fused, {}).why; };

    // When
    std::vector<std::string> reasons;
    reasons.push_back(why());
    first.in = {{"x", f32}};
    reasons.push_back(why());
    first.gather = {};
    reasons.push_back(why());
    first.out = {{"x", f32}};
    reasons.push_back(why());
    first.temps = {};
    reasons.push_back(why());
    first.params = {};
    reasons.push_back(why());

    // Then
    EXPECT_THAT(reasons, ElementsAre(HasSubstr("array 'flat' of kernel first"), HasSubstr("gathered array 'a b' of kernel first"),
                                     HasSubstr("array 'sample' of kernel first"), HasSubstr("temporary 'gl_t' of kernel first"),
                                     HasSubstr("parameter 'filter' of kernel first"), HasSubstr("kernel 'a-b' is not named")));
}
