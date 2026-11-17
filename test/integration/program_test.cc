// Feature: the device builds GL programs from plain descriptions and keeps
// them in a cache keyed by the description.
#include "glcb/glcb.h"
#include "glcb/kernel.h"

#include "test/gl_test.h"

namespace {

using gltest::calls;
using gltest::inOrder;
using gltest::js;
using gltest::trace;
using ::testing::HasSubstr;

glcb::ProgramDesc feedbackDesc() {
    glcb::ProgramDesc d;
    d.vertex = "VERTEX";
    d.fragment = "FRAGMENT";
    d.varyings = {"v_pos", "v_vel"};
    d.blocks = {{"Sim", 1}};
    return d;
}

class BuildProgramTest : public gltest::GlTest {};

// Scenario: everything is issued before anything is asked
//   (a status query forces the driver to finish compiling; asking only after
//    link lets both compiles and the link overlap. tfjs #7577)
//   Given a description with two varyings and one uniform block
//   When the program is built
//   Then both shaders are compiled and attached, the varyings are declared
//       before link, and link status is the first query
//   And the block is bound after link, and the shaders are released
TEST_F(BuildProgramTest, IssuesCompileAndLinkBeforeTheFirstQuery) {
    // Given
    const glcb::ProgramDesc d = feedbackDesc();

    // When
    const GLuint p = glcb::buildProgram(d);

    // Then
    EXPECT_EQ(p, 100u);
    EXPECT_TRUE(inOrder({
        js("SH[1]=gl.createShader", GL_VERTEX_SHADER),
        "gl.shaderSource(SH[1],\"VERTEX\");",
        "gl.compileShader(SH[1]);",
        js("SH[2]=gl.createShader", GL_FRAGMENT_SHADER),
        "gl.shaderSource(SH[2],\"FRAGMENT\");",
        "gl.compileShader(SH[2]);",
        "P[100]=gl.createProgram();",
        "gl.attachShader(P[100],SH[1]);",
        "gl.attachShader(P[100],SH[2]);",
        js("gl.transformFeedbackVaryings", "P[100]", "[\"v_pos\",\"v_vel\"]", GL_SEPARATE_ATTRIBS),
        "gl.linkProgram(P[100]);",
        js("gl.getProgramParameter", "P[100]", GL_LINK_STATUS),
        "gl.deleteShader(SH[1]);",
        "gl.deleteShader(SH[2]);",
        "gl.uniformBlockBinding(P[100],gl.getUniformBlockIndex(P[100],\"Sim\"),1);",
    }));
    EXPECT_LT(gltest::firstIndex("gl.linkProgram"), gltest::firstIndex("gl.get")) << trace();
}

// Scenario: an integer field of a chain reaches the compiler flat
//   Given a chain whose state is an unsigned hash h and a float x
//   When its program is built
//   Then the vertex source handed to the compiler declares h as a flat output
//   And h and x are captured in state order, each into its own buffer
TEST_F(BuildProgramTest, IntegerChainFieldReachesTheCompilerFlat) {
    // Given
    glcb::shader::Chain chain;
    chain.state = {{"uint", "h"}, {"float", "x"}};

    // When
    const GLuint p = glcb::buildProgram(glcb::feedbackProgram(chain));

    // Then
    EXPECT_NE(p, 0u);
    EXPECT_THAT(g_gl.sources[1], HasSubstr("\nflat out uint v_h;\nout float v_x;\n"));
    EXPECT_TRUE(inOrder({
        "gl.compileShader(SH[1]);",
        js("gl.transformFeedbackVaryings", "P[100]", "[\"v_h\",\"v_x\"]", GL_SEPARATE_ATTRIBS),
        "gl.linkProgram(P[100]);",
    }));
}

// Scenario: a planned kernel builds like any other program
//   Given a kernel that reads and writes pos and vel in buffers, planned
//   When the planned description is built
//   Then both outputs are declared for capture before the link, each into its own buffer
//   And the parameter block is bound to its slot after the link
TEST_F(BuildProgramTest, APlannedKernelCapturesItsOutputsAndBindsItsParameters) {
    // Given
    glcb::kernel::Kernel step;
    step.name = "step";
    step.in = step.out = {{"pos", {glcb::kernel::Scalar::F32, 4}}, {"vel", {glcb::kernel::Scalar::F32, 4}}};
    step.params = {{"dt", {glcb::kernel::Scalar::F32, 1}}};
    step.body = "s.pos += s.vel * P.dt;";
    glcb::kernel::Layout buffers;
    buffers.in = buffers.out = {glcb::kernel::Home::Buffer, glcb::kernel::Home::Buffer};
    const glcb::kernel::Plan plan = glcb::kernel::plan({{&step}}, buffers);

    // When
    const GLuint p = glcb::buildProgram(plan.desc);

    // Then
    EXPECT_NE(p, 0u);
    EXPECT_EQ(g_gl.sources[1], plan.desc.vertex);
    EXPECT_TRUE(inOrder({
        js("gl.transformFeedbackVaryings", "P[100]", "[\"glcb_o0\",\"glcb_o1\"]", GL_SEPARATE_ATTRIBS),
        "gl.linkProgram(P[100]);",
        "gl.uniformBlockBinding(P[100],gl.getUniformBlockIndex(P[100],\"glcb_Params\"),6);",
    }));
}

// Scenario: a planned kernel that gathers fixes its sampler and its shape block
//   Given a kernel that reads pos in a buffer and gathers bodies, planned
//   When the planned description is built
//   Then after the link the shape block is bound to its slot and the sampler is set to unit 0
//   And pos is the only attribute the source declares
TEST_F(BuildProgramTest, APlannedGatherFixesItsSamplerAndItsShapeBlock) {
    // Given
    glcb::kernel::Kernel gravity;
    gravity.name = "gravity";
    gravity.in = gravity.out = {{"pos", {glcb::kernel::Scalar::F32, 4}}};
    gravity.gather = {{"bodies", {glcb::kernel::Scalar::F32, 4}}};
    gravity.body = "for (int j = 0; j < size_bodies(); ++j) s.pos.xyz += load_bodies(j).xyz * 1e-3;";
    glcb::kernel::Layout buffers;
    buffers.in = buffers.out = {glcb::kernel::Home::Buffer};
    const glcb::kernel::Plan plan = glcb::kernel::plan({{&gravity}}, buffers);

    // When
    const GLuint p = glcb::buildProgram(plan.desc);

    // Then
    EXPECT_NE(p, 0u);
    EXPECT_TRUE(inOrder({
        "gl.linkProgram(P[100]);",
        "gl.uniformBlockBinding(P[100],gl.getUniformBlockIndex(P[100],\"glcb_Params\"),6);",
        "gl.uniformBlockBinding(P[100],gl.getUniformBlockIndex(P[100],\"glcb_Shape\"),7);",
        "gl.useProgram(P[100]);",
        "gl.uniform1i(gl.getUniformLocation(P[100],\"glcb_t0\"),0);",
    })) << trace();
    EXPECT_THAT(g_gl.sources[1], ::testing::HasSubstr("layout(location = 0) in vec4 glcb_i0;"));
    EXPECT_THAT(g_gl.sources[1], ::testing::Not(::testing::HasSubstr("glcb_i1")));
}

// Scenario: a planned grid program captures nothing and fixes a sampler per array it reads
//   Given a kernel that reads pos, gathers bodies and writes pos, planned with its arrays in textures
//     for a context with float colour buffers
//   When the planned description is built
//   Then the kernel is the fragment shader, and no capture is declared
//   And after the link both blocks are bound to their slots
//   And the gather's sampler is set to unit 0 and the input's to unit 1
TEST_F(BuildProgramTest, APlannedGridProgramCapturesNothingAndFixesItsSamplers) {
    // Given
    glcb::kernel::Kernel gravity;
    gravity.name = "gravity";
    gravity.in = gravity.out = {{"pos", {glcb::kernel::Scalar::F32, 4}}};
    gravity.gather = {{"bodies", {glcb::kernel::Scalar::F32, 4}}};
    gravity.body = "for (int j = 0; j < size_bodies(); ++j) s.pos.xyz += load_bodies(j).xyz * 1e-3;";
    glcb::kernel::Profile profile;
    profile.floatTargets = true;
    const glcb::kernel::Plan plan = glcb::kernel::plan({{&gravity}}, {}, profile);
    ASSERT_EQ(plan.backend, glcb::kernel::Backend::Grid) << plan.why;

    // When
    const GLuint p = glcb::buildProgram(plan.desc);

    // Then
    EXPECT_NE(p, 0u);
    EXPECT_EQ(g_gl.sources[2], plan.desc.fragment);
    EXPECT_THAT(g_gl.sources[2], ::testing::HasSubstr("texelFetch(glcb_i0, at, 0)"));
    EXPECT_EQ(calls("gl.transformFeedbackVaryings"), 0) << trace();
    EXPECT_TRUE(inOrder({
        "gl.linkProgram(P[100]);",
        "gl.uniformBlockBinding(P[100],gl.getUniformBlockIndex(P[100],\"glcb_Params\"),6);",
        "gl.uniformBlockBinding(P[100],gl.getUniformBlockIndex(P[100],\"glcb_Shape\"),7);",
        "gl.useProgram(P[100]);",
        "gl.uniform1i(gl.getUniformLocation(P[100],\"glcb_t0\"),0);",
        "gl.uniform1i(gl.getUniformLocation(P[100],\"glcb_i0\"),1);",
    })) << trace();
}

// Scenario: a successful build asks nothing about the shaders
//   Given a description the compiler and the linker accept
//   When a valid program is built
//   Then no shader status or log is queried
TEST_F(BuildProgramTest, SuccessDoesNotQueryShaders) {
    // Given
    const glcb::ProgramDesc d = feedbackDesc();

    // When
    (void)glcb::buildProgram(d);

    // Then
    EXPECT_EQ(calls("gl.getShaderParameter") + calls("gl.getShaderInfoLog") + calls("gl.getProgramInfoLog"), 0) << trace();
}

// Scenario: a program without feedback outputs
//   Given a description with no varyings
//   When it is built
//   Then transformFeedbackVaryings is not called
TEST_F(BuildProgramTest, NoVaryingsNoFeedbackDeclaration) {
    // Given
    glcb::ProgramDesc d = feedbackDesc();
    d.varyings.clear();

    // When
    (void)glcb::buildProgram(d);

    // Then
    EXPECT_EQ(calls("gl.transformFeedbackVaryings"), 0) << trace();
}

// Scenario: sampler uniforms are fixed to texture units once
//   Given a description with samplers u_a -> unit 0 and u_b -> unit 3
//   When it is built
//   Then the program is made current and each sampler is assigned its unit
TEST_F(BuildProgramTest, SamplersAreAssignedTheirUnits) {
    // Given
    glcb::ProgramDesc d = feedbackDesc();
    d.samplers = {{"u_a", 0}, {"u_b", 3}};

    // When
    (void)glcb::buildProgram(d);

    // Then
    EXPECT_TRUE(inOrder({
        "gl.linkProgram(P[100]);",
        "gl.useProgram(P[100]);",
        "gl.uniform1i(gl.getUniformLocation(P[100],\"u_a\"),0);",
        "gl.uniform1i(gl.getUniformLocation(P[100],\"u_b\"),3);",
    }));
}

// Scenario: a program without samplers is never made current by the build
//   Given a description with no samplers
//   When it is built
//   Then the program is not made current
TEST_F(BuildProgramTest, NoSamplersNoUseProgram) {
    // Given
    const glcb::ProgramDesc d = feedbackDesc();

    // When
    (void)glcb::buildProgram(d);

    // Then
    EXPECT_EQ(calls("gl.useProgram"), 0) << trace();
}

// Scenario: names the linker optimised away are skipped
//   Given a block and a sampler the linked program does not have
//   When the program is built
//   Then no binding call is made for either, and the build still succeeds
TEST_F(BuildProgramTest, UnknownNamesAreSkipped) {
    // Given
    g_gl.missingNames = {"Sim", "u_gone"};
    glcb::ProgramDesc d = feedbackDesc();
    d.samplers = {{"u_gone", 2}};

    // When
    const GLuint p = glcb::buildProgram(d);

    // Then
    EXPECT_NE(p, 0u);
    EXPECT_EQ(calls("gl.uniformBlockBinding") + calls("gl.uniform1i"), 0) << trace();
}

// Scenario: a shader fails to compile
//   Given a fragment shader the compiler rejects
//   When the program is built
//   Then the result is 0 and the error names the fragment shader with its log
//   And the shaders and the program are deleted, and nothing is bound
TEST_F(BuildProgramTest, CompileFailureReportsTheShaderLog) {
    // Given
    g_gl.compileErrorIfContains = "FRAGMENT";
    std::string error;

    // When
    const GLuint p = glcb::buildProgram(feedbackDesc(), &error);

    // Then
    EXPECT_EQ(p, 0u);
    EXPECT_THAT(error, HasSubstr("fragment"));
    EXPECT_THAT(error, HasSubstr("mock compile failure"));
    EXPECT_THAT(error, ::testing::Not(HasSubstr("vertex")));
    EXPECT_EQ(calls("gl.deleteShader"), 2) << trace();
    EXPECT_EQ(calls("gl.deleteProgram(P[100]);"), 1) << trace();
    EXPECT_EQ(calls("gl.uniformBlockBinding"), 0) << trace();
}

// Scenario: the vertex shader is the one that fails
//   Given a vertex shader the compiler rejects
//   When the program is built
//   Then the error names the vertex shader and not the fragment shader
TEST_F(BuildProgramTest, CompileFailureNamesTheVertexShader) {
    // Given
    g_gl.compileErrorIfContains = "VERTEX";
    std::string error;

    // When
    const GLuint p = glcb::buildProgram(feedbackDesc(), &error);

    // Then
    EXPECT_EQ(p, 0u);
    EXPECT_THAT(error, HasSubstr("vertex: "));
    EXPECT_THAT(error, ::testing::Not(HasSubstr("fragment")));
    EXPECT_THAT(error, ::testing::Not(HasSubstr("link: ")));
}

// Scenario: the shaders compile but the program does not link
//   Given shaders the compiler accepts and a linker that rejects the program
//   When the program is built
//   Then the result is 0 and the error carries the program log
TEST_F(BuildProgramTest, LinkFailureReportsTheProgramLog) {
    // Given
    g_gl.linkOk = false;
    std::string error;

    // When
    const GLuint p = glcb::buildProgram(feedbackDesc(), &error);

    // Then
    EXPECT_EQ(p, 0u);
    EXPECT_THAT(error, HasSubstr("mock link failure"));
    EXPECT_EQ(calls("gl.deleteProgram(P[100]);"), 1) << trace();
}

// Scenario: the caller does not want the error text
//   Given a failing build and no error string
//   When the program is built
//   Then the result is still 0 and no log is fetched
TEST_F(BuildProgramTest, FailureWithoutAnErrorSinkFetchesNoLog) {
    // Given
    g_gl.linkOk = false;

    // When
    const GLuint p = glcb::buildProgram(feedbackDesc());

    // Then
    EXPECT_EQ(p, 0u);
    EXPECT_EQ(calls("gl.getProgramInfoLog") + calls("gl.getShaderInfoLog"), 0) << trace();
}

class DeviceProgramTest : public gltest::GlTest {
protected:
    glcb::PassDesc pass() {
        glcb::PassDesc d;
        d.width = d.height = 8;
        return d;
    }
};

// Scenario: the same description is requested twice
//   Given a device that has built no program yet
//   When program() is called twice with equal descriptions
//   Then the program is compiled and linked once and both calls return it
TEST_F(DeviceProgramTest, EqualDescriptionsShareOneProgram) {
    // Given
    glcb::Device dev;

    // When
    const GLuint a = dev.program(feedbackDesc());
    const GLuint b = dev.program(feedbackDesc());

    // Then
    EXPECT_EQ(a, b);
    EXPECT_NE(a, 0u);
    EXPECT_EQ(calls("gl.linkProgram"), 1) << trace();
    EXPECT_EQ(calls("gl.compileShader"), 2) << trace();
}

// Scenario: a fused program is one program, built once
//   Given two kernels, accelerate and move, planned as one program over buffers
//   When the device is asked for the planned description twice
//   Then one program is linked, with one parameter block bound to its slot
//   And the second request makes no GL calls
TEST_F(DeviceProgramTest, AFusedProgramIsLinkedOnceAndFoundAgainForFree) {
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
    glcb::kernel::Layout buffers;
    buffers.in = buffers.out = {glcb::kernel::Home::Buffer, glcb::kernel::Home::Buffer};
    glcb::Device dev;

    // When
    const GLuint first = dev.program(glcb::kernel::plan({{&accelerate, &move}}, buffers).desc);
    const size_t callsAfterFirst = g_log.size();
    const GLuint second = dev.program(glcb::kernel::plan({{&accelerate, &move}}, buffers).desc);

    // Then
    EXPECT_NE(first, 0u);
    EXPECT_EQ(second, first);
    EXPECT_EQ(g_log.size(), callsAfterFirst);
    EXPECT_EQ(calls("gl.linkProgram"), 1);
    EXPECT_EQ(calls("gl.uniformBlockBinding"), 1);
    EXPECT_TRUE(inOrder({
        js("gl.transformFeedbackVaryings", "P[100]", "[\"glcb_o0\",\"glcb_o1\"]", GL_SEPARATE_ATTRIBS),
        "gl.linkProgram(P[100]);",
        "gl.uniformBlockBinding(P[100],gl.getUniformBlockIndex(P[100],\"glcb_Params\"),6);",
    }));
}

// Scenario: a cache hit is free
//   Given a program that is already built
//   When it is requested again
//   Then no GL call is made
TEST_F(DeviceProgramTest, CacheHitMakesNoGlCalls) {
    // Given
    glcb::Device dev;
    dev.program(feedbackDesc());
    g_log.clear();

    // When
    dev.program(feedbackDesc());

    // Then
    EXPECT_TRUE(g_log.empty()) << trace();
}

// Scenario: different descriptions get different programs
//   Given two descriptions that differ only in a block's slot
//   When the device is asked for a program for each
//   Then two programs are linked
TEST_F(DeviceProgramTest, DifferentDescriptionsGetDifferentPrograms) {
    // Given
    glcb::Device dev;
    glcb::ProgramDesc other = feedbackDesc();
    other.blocks[0].index = 2;

    // When / Then
    EXPECT_NE(dev.program(feedbackDesc()), dev.program(other));
    EXPECT_EQ(calls("gl.linkProgram"), 2) << trace();
}

// Scenario: a failed build is tried again
//   Given a description that fails to link
//   When it is requested, the fault goes away, and it is requested again
//   Then the first call returns 0 with an error and the second returns a program
TEST_F(DeviceProgramTest, FailedBuildIsNotCached) {
    // Given
    glcb::Device dev;
    g_gl.linkOk = false;
    std::string error;

    // When / Then
    EXPECT_EQ(dev.program(feedbackDesc(), &error), 0u);
    EXPECT_FALSE(error.empty());
    g_gl.linkOk = true;
    EXPECT_NE(dev.program(feedbackDesc()), 0u);
    EXPECT_EQ(calls("gl.linkProgram"), 2) << trace();
}

// Scenario: building a program must not desynchronise the state filter
//   Given a pipeline that was drawn, so its program is current
//   When a program with samplers is built (which makes that program current)
//   And the first pipeline is drawn again
//   Then its program is bound again
TEST_F(DeviceProgramTest, BuildingWithSamplersInvalidatesTheProgramFilter) {
    // Given
    glcb::Device dev;
    glcb::Pipeline first;
    first.program = 1;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(dev.createPipeline(first));
    cb.draw(3);
    dev.submit(pass(), cb);

    // When
    glcb::ProgramDesc textured = feedbackDesc();
    textured.samplers = {{"u_tex", 0}};
    dev.program(textured);
    dev.submit(pass(), cb);

    // Then
    EXPECT_EQ(calls("gl.useProgram(P[1]);"), 2) << trace();
}

// Scenario: building a program that never becomes current keeps the filter
//   Given a pipeline that was drawn
//   When a program without samplers is built and the pipeline is drawn again
//   Then its program is not bound a second time
TEST_F(DeviceProgramTest, BuildingWithoutSamplersKeepsTheProgramFilter) {
    // Given
    glcb::Device dev;
    glcb::Pipeline first;
    first.program = 1;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(dev.createPipeline(first));
    cb.draw(3);
    dev.submit(pass(), cb);

    // When
    dev.program(feedbackDesc());
    dev.submit(pass(), cb);

    // Then
    EXPECT_EQ(calls("gl.useProgram(P[1]);"), 1) << trace();
}

// Scenario: the device owns the programs it built
//   Given a device that built two programs
//   When it is destroyed
//   Then both programs are deleted
TEST_F(DeviceProgramTest, ProgramsAreDeletedWithTheDevice) {
    // Given
    {
        glcb::Device dev;
        glcb::ProgramDesc other = feedbackDesc();
        other.varyings.clear();
        dev.program(feedbackDesc());
        dev.program(other);
        EXPECT_EQ(calls("gl.deleteProgram"), 0) << trace();
        // When
    }

    // Then
    EXPECT_EQ(calls("gl.deleteProgram(P[100]);") + calls("gl.deleteProgram(P[101]);"), 2) << trace();
}

// Scenario: from a pointwise chain to a captured draw
//   Given a one-stage chain over pos with a Sim uniform block on slot 1
//   When its program is built, wrapped in a pipeline and used for a capture
//   Then the varyings come from the chain, the block is bound to slot 1,
//       and the capture runs with the built program
TEST_F(DeviceProgramTest, ChainProgramDrivesATransformFeedbackPass) {
    // Given
    static const glcb::shader::Snippet move{"move", "s.pos += sim.delta.xyz;"};
    glcb::shader::Chain chain;
    chain.state = {{"vec3", "pos"}};
    chain.stages = {&move};
    chain.uniforms = "uniform Sim { vec4 delta; } sim;";
    glcb::ProgramDesc desc = glcb::feedbackProgram(chain);
    desc.blocks = {{"Sim", 1}};
    glcb::Device dev;

    // When
    glcb::Pipeline integrate;
    integrate.program = dev.program(desc);
    integrate.topology = GL_POINTS;
    integrate.depthTest = false;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{11, 0, 0}};
    cb.beginTransformFeedback(dev.createPipeline(integrate), out, 1);
    cb.draw(4);
    cb.endTransformFeedback();
    glcb::PassDesc compute;
    compute.raster = false;
    dev.submit(compute, cb);

    // Then
    EXPECT_TRUE(inOrder({
        js("gl.transformFeedbackVaryings", "P[100]", "[\"v_pos\"]", GL_SEPARATE_ATTRIBS),
        "gl.linkProgram(P[100]);",
        "gl.uniformBlockBinding(P[100],gl.getUniformBlockIndex(P[100],\"Sim\"),1);",
        "gl.useProgram(P[100]);",
        js("gl.beginTransformFeedback", GL_POINTS),
        js("gl.drawArrays", GL_POINTS, 0, 4),
    }));
}

}  // namespace
