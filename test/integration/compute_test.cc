// Feature: a planned kernel program dispatched through transform feedback.
// The device owns the arrays (buffers), the program, and per bind group a
// vertex array that reads the inputs; a dispatch is one captured draw of
// points with the rasterizer off.
#include "glcb/glcb.h"

#include "test/gl_test.h"

#include <string>
#include <vector>

namespace {

using glcb::kernel::Home;
using glcb::kernel::Kernel;
using glcb::kernel::Layout;
using glcb::kernel::Program;
using glcb::kernel::Scalar;
using glcb::kernel::Type;
using gltest::calls;
using gltest::firstIndex;
using gltest::inOrder;
using gltest::js;
using gltest::trace;
using gltest::uploaded;

const Type f32{Scalar::F32, 1}, vec3{Scalar::F32, 3}, vec4{Scalar::F32, 4};
const Type u32{Scalar::U32, 1}, ivec2{Scalar::I32, 2};

// Writes an id per element and reads nothing.
Kernel number() {
    Kernel k;
    k.name = "number";
    k.out = {{"id", u32}};
    k.body = "s.id = uint(gid) * 3u + 5u;";
    return k;
}

// Moves pos by vel: reads both, writes pos. 16 bytes of parameters.
Kernel move() {
    Kernel k;
    k.name = "move";
    k.in = {{"pos", vec4}, {"vel", vec4}};
    k.out = {{"pos", vec4}};
    k.params = {{"dt", f32}};
    k.body = "s.pos.xyz += s.vel.xyz * P.dt;";
    return k;
}
struct MoveParams {
    float dt, pad[3];
};

// The pull on a body from every body: reads pos, gathers bodies, writes acc.
Kernel pull() {
    Kernel k;
    k.name = "pull";
    k.in = {{"pos", vec4}};
    k.gather = {{"bodies", vec4}};
    k.out = {{"acc", vec3}};
    k.body = "s.acc = vec3(0.0);\nfor (int j = 0; j < size_bodies(); ++j) s.acc += load_bodies(j).xyz - s.pos.xyz;";
    return k;
}

// Moves a body towards the centre of all of them: reads and writes pos, gathers bodies.
Kernel attract() {
    Kernel k;
    k.name = "attract";
    k.in = {{"pos", vec4}};
    k.gather = {{"bodies", vec4}};
    k.out = {{"pos", vec4}};
    k.body = "vec4 sum = vec4(0.0);\nfor (int j = 0; j < size_bodies(); ++j) sum += load_bodies(j);\n"
             "s.pos = mix(s.pos, sum / float(size_bodies()), 0.5);";
    return k;
}

// Writes x back to front: gathers x and writes x, with no input.
Kernel reverse() {
    Kernel k;
    k.name = "reverse";
    k.gather = {{"x", u32}};
    k.out = {{"x", u32}};
    k.body = "s.x = load_x(size_x() - 1 - gid);";
    return k;
}

// Gathers two arrays into one output.
Kernel mix() {
    Kernel k;
    k.name = "mix";
    k.gather = {{"left", f32}, {"right", f32}};
    k.out = {{"y", f32}};
    k.body = "s.y = load_left(gid) + load_right(gid * 4);";
    return k;
}

// Splits x into its low and high halves: reads one array, writes two.
Kernel split() {
    Kernel k;
    k.name = "split";
    k.in = {{"x", u32}};
    k.out = {{"lo", u32}, {"hi", u32}};
    k.body = "s.lo = s.x & 65535u;\ns.hi = s.x >> 16;";
    return k;
}

// Doubles x: reads and writes it.
Kernel twice() {
    Kernel k;
    k.name = "twice";
    k.in = {{"x", u32}};
    k.out = {{"x", u32}};
    k.body = "s.x = s.x * 2u;";
    return k;
}

// The four numbers of the launch that starts at byte `at` of an upload, each from its low byte.
std::vector<int> launchAt(const std::vector<int>& bytes, size_t at) {
    if (at + 16 > bytes.size()) return {};
    return {bytes[at], bytes[at + 4], bytes[at + 8], bytes[at + 12]};
}

// Every array of the program in a buffer.
Layout buffers(const Program& program) {
    const glcb::kernel::Arrays a = glcb::kernel::arrays(program);
    Layout l;
    l.in.assign(a.in.size(), Home::Buffer);
    l.out.assign(a.out.size(), Home::Buffer);
    return l;
}

class ComputeTest : public gltest::GlTest {
protected:
    glcb::PassDesc compute() {
        glcb::PassDesc d;
        d.raster = false;
        return d;
    }
};

// Scenario: an array is a buffer that starts life as vertex data
//   Given a device
//   When an array of 1000 vec3 is created without data, and one of 2 uint with data
//   Then each is a new buffer, bound first as a vertex buffer, sized by its type and count
//   And the generic vertex buffer binding is left empty, so the array can be captured into
TEST_F(ComputeTest, AnArrayIsABufferFirstBoundAsVertexData) {
    // Given
    glcb::Device dev;
    const size_t from = g_log.size();
    const uint32_t ids[2] = {1, 2};

    // When
    const glcb::ArrayId empty = dev.createArray(vec3, 1000);
    const glcb::ArrayId filled = dev.createArray(u32, 2, ids);

    // Then
    EXPECT_EQ(dev.buffer(empty), 100u);
    EXPECT_EQ(dev.buffer(filled), 101u);
    EXPECT_EQ(dev.bytes(empty), 12000u);
    EXPECT_EQ(dev.bytes(filled), 8u);
    EXPECT_TRUE(inOrder({
        "B[100]=gl.createBuffer();",
        js("gl.bindBuffer", GL_ARRAY_BUFFER, "B[100]"),
        js("gl.bufferData", GL_ARRAY_BUFFER, 12000, GL_DYNAMIC_COPY),
        js("gl.bindBuffer", GL_ARRAY_BUFFER, "B[0]"),
        "B[101]=gl.createBuffer();",
        js("gl.bindBuffer", GL_ARRAY_BUFFER, "B[101]"),
        js("gl.bufferData", GL_ARRAY_BUFFER, "new Uint8Array([1,0,0,0,2,0,0,0])", GL_DYNAMIC_COPY),
        js("gl.bindBuffer", GL_ARRAY_BUFFER, "B[0]"),
    })) << trace(from);
}

// Scenario: a dispatch with no inputs is one captured draw of points
//   Given a pipeline for a kernel that only writes, and a bind group with its output array
//   When a dispatch of 1000 elements is submitted in a compute pass
//   Then the launch (1000, 0, 1000, 0) is uploaded and bound as the kernel's block
//   And the output is bound as the capture target, with the group's vertex array
//   And the draw of 1000 points sits inside the capture, with the rasterizer off
//   And the target is unbound afterwards, so the array can be read next
//   And the rasterizer is on again when the pass ends
TEST_F(ComputeTest, ADispatchWithoutInputsIsOneCapturedDrawOfPoints) {
    // Given
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId id = dev.createArray(u32, 1000);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", id}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(1000, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    ASSERT_NE(pipeline, 0u);
    ASSERT_NE(group, 0u);
    EXPECT_TRUE(inOrder({
        js("gl.bufferData", GL_UNIFORM_BUFFER, "new Uint8Array([232,3,0,0,0,0,0,0,232,3,0,0,0,0,0,0])", GL_STREAM_DRAW),
        "gl.useProgram(P[100]);",
        js("gl.bindBufferRange", GL_UNIFORM_BUFFER, glcb::kernel::kParamsSlot, "B[99]", 0, 16),
        "gl.bindVertexArray(V[50]);",
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[100]"),
        js("gl.enable", GL_RASTERIZER_DISCARD),
        js("gl.beginTransformFeedback", GL_POINTS),
        js("gl.drawArrays", GL_POINTS, 0, 1000),
        "gl.endTransformFeedback();",
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[0]"),
        js("gl.disable", GL_RASTERIZER_DISCARD),
    })) << trace(from);
    EXPECT_EQ(calls("gl.bindFramebuffer"), 0) << trace();
}

// Scenario: a dispatch over a grid runs every element of every row
//   Given the pipeline that only writes, and an output array of 12 elements
//   When a dispatch of 4 by 3 is submitted
//   Then the launch says 12 elements in rows of 4
//   And 12 points are drawn
TEST_F(ComputeTest, ADispatchOverAGridRunsEveryRow) {
    // Given
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId id = dev.createArray(u32, 12);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", id}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(4, 3);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        js("gl.bufferData", GL_UNIFORM_BUFFER, "new Uint8Array([12,0,0,0,0,0,0,0,4,0,0,0,0,0,0,0])", GL_STREAM_DRAW),
        js("gl.drawArrays", GL_POINTS, 0, 12),
    })) << trace(from);
}

// Scenario: a bind group's vertex array reads the inputs in the program's order
//   Given a pipeline that reads pos and vel as vec4, and one that reads a pair of ints
//   When a bind group is made for each
//   Then each gets a vertex array of its own
//   And float input i is attribute i through vertexAttribPointer, an integer one through vertexAttribIPointer
//   And neither the generic vertex buffer binding nor the vertex array is left bound
TEST_F(ComputeTest, ABindGroupsVertexArrayReadsTheInputs) {
    // Given
    glcb::Device dev;
    const Kernel m = move();
    Kernel shift;
    shift.name = "shift";
    shift.in = {{"cell", ivec2}};
    shift.out = {{"cell", ivec2}};
    shift.body = "s.cell += ivec2(1, 0);";
    const Program moving{{&m}}, shifting{{&shift}};
    const glcb::ComputePipelineId movePipeline = dev.createComputePipeline(moving, buffers(moving));
    const glcb::ComputePipelineId shiftPipeline = dev.createComputePipeline(shifting, buffers(shifting));
    const glcb::ArrayId pos0 = dev.createArray(vec4, 8), pos1 = dev.createArray(vec4, 8), vel = dev.createArray(vec4, 8);
    const glcb::ArrayId cell0 = dev.createArray(ivec2, 8), cell1 = dev.createArray(ivec2, 8);
    const size_t from = g_log.size();

    // When
    // (the inputs are named in another order than the program reads them)
    const glcb::BindGroupId moveGroup = dev.createBindGroup(movePipeline, {{"vel", vel}, {"pos", pos0}}, {{"pos", pos1}});
    const glcb::BindGroupId shiftGroup = dev.createBindGroup(shiftPipeline, {{"cell", cell0}}, {{"cell", cell1}});

    // Then
    ASSERT_NE(moveGroup, 0u);
    ASSERT_NE(shiftGroup, 0u);
    EXPECT_TRUE(inOrder({
        "V[50]=gl.createVertexArray();",
        "gl.bindVertexArray(V[50]);",
        js("gl.bindBuffer", GL_ARRAY_BUFFER, "B[100]"),
        "gl.enableVertexAttribArray(0);",
        js("gl.vertexAttribPointer", 0, 4, GL_FLOAT, "false", 0, 0),
        js("gl.bindBuffer", GL_ARRAY_BUFFER, "B[102]"),
        "gl.enableVertexAttribArray(1);",
        js("gl.vertexAttribPointer", 1, 4, GL_FLOAT, "false", 0, 0),
        js("gl.bindBuffer", GL_ARRAY_BUFFER, "B[0]"),
        "gl.bindVertexArray(V[0]);",
        "V[51]=gl.createVertexArray();",
        "gl.bindVertexArray(V[51]);",
        js("gl.bindBuffer", GL_ARRAY_BUFFER, "B[103]"),
        "gl.enableVertexAttribArray(0);",
        js("gl.vertexAttribIPointer", 0, 2, GL_INT, 0, 0),
        js("gl.bindBuffer", GL_ARRAY_BUFFER, "B[0]"),
        "gl.bindVertexArray(V[0]);",
    })) << trace(from);
}

// Scenario: an unsigned input is read as unsigned
//   Given a pipeline that reads an array of uint
//   When its bind group is made
//   Then the attribute is set with vertexAttribIPointer and UNSIGNED_INT
TEST_F(ComputeTest, AnUnsignedInputIsReadAsUnsigned) {
    // Given
    glcb::Device dev;
    Kernel next;
    next.name = "next";
    next.in = {{"seed", u32}};
    next.out = {{"seed", u32}};
    next.body = "s.seed = s.seed * 747796405u + 2891336453u;";
    const Program program{{&next}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId a = dev.createArray(u32, 4), b = dev.createArray(u32, 4);

    // When
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {{"seed", a}}, {{"seed", b}});

    // Then
    ASSERT_NE(group, 0u);
    EXPECT_EQ(calls(js("gl.vertexAttribIPointer", 0, 1, GL_UNSIGNED_INT, 0, 0)), 1) << trace();
}

// Scenario: two dispatches ping-pong two arrays, each with its own parameters
//   Given bind groups that read pos from one array and write it to the other, both ways
//   When a stream dispatches through the first with dt 0.5, then through the second with dt 0.25
//   Then each dispatch binds its own block from the frame's uniform buffer
//   And each binds its group's vertex array and captures into its group's output
//   And the program is made current once
TEST_F(ComputeTest, TwoDispatchesPingPongWithTheirOwnParameters) {
    // Given
    glcb::Device dev;
    const Kernel m = move();
    const Program program{{&m}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId pos0 = dev.createArray(vec4, 8), pos1 = dev.createArray(vec4, 8), vel = dev.createArray(vec4, 8);
    const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"pos", pos0}, {"vel", vel}}, {{"pos", pos1}});
    const glcb::BindGroupId back = dev.createBindGroup(pipeline, {{"pos", pos1}, {"vel", vel}}, {{"pos", pos0}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(there);
    cb.dispatch(8, 1, MoveParams{0.5f, {}});
    cb.setBindGroup(back);
    cb.dispatch(8, 1, MoveParams{0.25f, {}});
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        js("gl.bindBufferRange", GL_UNIFORM_BUFFER, glcb::kernel::kParamsSlot, "B[99]", 0, 32),
        "gl.bindVertexArray(V[50]);",
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[101]"),
        js("gl.drawArrays", GL_POINTS, 0, 8),
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[0]"),
        js("gl.bindBufferRange", GL_UNIFORM_BUFFER, glcb::kernel::kParamsSlot, "B[99]", 256, 32),
        "gl.bindVertexArray(V[51]);",
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[100]"),
        js("gl.drawArrays", GL_POINTS, 0, 8),
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[0]"),
    })) << trace(from);
    EXPECT_EQ(calls("gl.useProgram"), 1) << trace(from);
    // dt of the second dispatch, 0.25f, at the start of its struct: 256 + 16.
    const std::ptrdiff_t upload = firstIndex("gl.bufferData(" + std::to_string(GL_UNIFORM_BUFFER) + ",", from);
    ASSERT_GE(upload, 0) << trace(from);
    EXPECT_NE(g_log[size_t(upload)].find(",0,0,128,62,0,0,0,0,0,0,0,0,0,0,0,0])"), std::string::npos) << g_log[size_t(upload)];
}

// Scenario: after foreign GL code, a dispatch clears the generic vertex buffer binding once
//   Given a device that was told its view of GL state is stale
//   When two dispatches are submitted
//   Then the vertex buffer binding is emptied before the first capture, because WebGL2
//        refuses a capture into a buffer that is bound anywhere else
//   And it is not emptied again for the second
TEST_F(ComputeTest, AfterForeignCodeADispatchEmptiesTheVertexBufferBindingOnce) {
    // Given
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId id = dev.createArray(u32, 4);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", id}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(4, 1);
    cb.dispatch(4, 1);
    dev.invalidate();
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        js("gl.bindBuffer", GL_ARRAY_BUFFER, "B[0]"),
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[100]"),
        js("gl.drawArrays", GL_POINTS, 0, 4),
        js("gl.drawArrays", GL_POINTS, 0, 4),
    })) << trace(from);
    EXPECT_EQ(calls(js("gl.bindBuffer", GL_ARRAY_BUFFER, "B[0]")), 2) << trace();  // once at createArray, once here
}

// Scenario: a dispatch after an upload releases the upload's binding
//   Given a stream that updates an array's buffer, then dispatches into it
//   When it is submitted
//   Then COPY_WRITE is emptied before the buffer becomes the capture target
TEST_F(ComputeTest, ADispatchAfterAnUploadReleasesTheUploadsBinding) {
    // Given
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId id = dev.createArray(u32, 4);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", id}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const uint32_t zeros[4] = {};
    cb.updateBuffer(dev.buffer(id), 0, zeros, sizeof zeros);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(4, 1);

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        js("gl.bindBuffer", GL_COPY_WRITE_BUFFER, "B[100]"),
        js("gl.bindBuffer", GL_COPY_WRITE_BUFFER, "B[0]"),
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[100]"),
    }));
}

// Scenario: a raster pipeline is made current again after a dispatch
//   Given a raster pass that draws, dispatches, and sets the same raster pipeline again
//   When it is submitted
//   Then the raster program is made current twice: the dispatch replaced it in between
TEST_F(ComputeTest, ARasterPipelineIsMadeCurrentAgainAfterADispatch) {
    // Given
    glcb::Device dev;
    glcb::Pipeline raster;
    raster.program = 1;
    const glcb::PipelineId draw = dev.createPipeline(raster);
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId id = dev.createArray(u32, 4);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", id}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setPipeline(draw);
    cb.setVertexArray(1);
    cb.draw(3);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(4, 1);
    cb.setPipeline(draw);
    cb.setVertexArray(1);
    cb.draw(3);
    glcb::PassDesc pass;
    pass.width = pass.height = 8;

    // When
    dev.submit(pass, cb);

    // Then
    EXPECT_TRUE(inOrder({
        "gl.useProgram(P[1]);",
        "gl.bindVertexArray(V[1]);",
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
        "gl.useProgram(P[100]);",
        "gl.bindVertexArray(V[50]);",
        js("gl.drawArrays", GL_POINTS, 0, 4),
        "gl.useProgram(P[1]);",
        "gl.bindVertexArray(V[1]);",
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
    }));
}

// Scenario: a program that cannot be planned makes no pipeline
//   Given a program with one array in a buffer and one in a texture
//   When a compute pipeline is asked for
//   Then there is none, the plan's reason comes back, and nothing is compiled
TEST_F(ComputeTest, AProgramThatCannotBePlannedMakesNoPipeline) {
    // Given
    glcb::Device dev;
    const Kernel k = move();
    const Program program{{&k}};
    const Layout mixed{{Home::Buffer, Home::Buffer}, {Home::Texture}};
    std::string why;

    // When
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, mixed, &why);
    const glcb::ComputePipelineId silent = dev.createComputePipeline(program, mixed);

    // Then
    EXPECT_EQ(pipeline, 0u);
    EXPECT_EQ(silent, 0u);
    EXPECT_EQ(why, "the arrays of a program are all in buffers or all in textures so far, and this one has both");
    EXPECT_EQ(calls("gl.compileShader"), 0);
}

// Scenario: a kernel that names an array with a word of GLSL makes no pipeline, and no shader either
//   Given a kernel that writes an array called flat
//   When a compute pipeline is asked for, over buffers and over textures
//   Then there is none either way, with the plan's reason instead of a compiler's log
//   And no shader was created
TEST_F(ComputeTest, AKernelThatNamesAnArrayWithAWordOfGlslMakesNoPipeline) {
    // Given
    glcb::Device dev;
    Kernel k = number();
    k.out = {{"flat", u32}};
    k.body = "s.flat = uint(gid);";
    const Program program{{&k}};
    std::string overBuffers, overTextures;
    const size_t from = g_log.size();

    // When
    const glcb::ComputePipelineId a = dev.createComputePipeline(program, buffers(program), &overBuffers);
    const glcb::ComputePipelineId b = dev.createComputePipeline(program, Layout{}, &overTextures);

    // Then
    EXPECT_EQ(a, 0u);
    EXPECT_EQ(b, 0u);
    EXPECT_EQ(overBuffers, "array 'flat' of kernel number is a word GLSL ES 3.00 keeps for itself");
    EXPECT_EQ(overTextures, overBuffers);
    EXPECT_EQ(calls("SH[", from), 0) << trace(from);
}

// Scenario: a program whose arrays are in textures is built as a draw over a framebuffer
//   Given a kernel that numbers an array, with no layout: the array is in a texture
//   When a compute pipeline is asked for
//   Then there is one, built from a vertex and a fragment shader, and it captures nothing
TEST_F(ComputeTest, AProgramInTexturesIsBuiltAsADrawOverAFramebuffer) {
    // Given
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    std::string why;
    ASSERT_EQ(glcb::kernel::plan(program, Layout{}, dev.profile()).backend, glcb::kernel::Backend::Grid);

    // When
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{}, &why);

    // Then
    EXPECT_NE(pipeline, 0u) << why;
    EXPECT_EQ(calls("gl.compileShader"), 2);
    EXPECT_EQ(calls("gl.transformFeedbackVaryings"), 0) << trace();
}

// Scenario: a program that does not link makes no pipeline
//   Given a context whose linker fails
//   When a compute pipeline is asked for
//   Then there is none and the linker's log comes back
TEST_F(ComputeTest, AProgramThatDoesNotLinkMakesNoPipeline) {
    // Given
    g_gl.linkOk = false;
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    std::string why;

    // When
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program), &why);

    // Then
    EXPECT_EQ(pipeline, 0u);
    EXPECT_FALSE(why.empty());
}

// Scenario: the limits of the context decide what a pipeline may capture
//   Given a context whose captures hold two arrays, and a program that writes three
//   When a compute pipeline is asked for
//   Then there is none, and the reason names both numbers
TEST_F(ComputeTest, APipelineIsPlannedAgainstTheContextsLimits) {
    // Given
    g_gl.maxTfSeparate = 2;
    glcb::Device dev;
    Kernel k;
    k.name = "three";
    k.out = {{"a", f32}, {"b", f32}, {"c", f32}};
    k.body = "s.a = s.b = s.c = 1.0;";
    const Program program{{&k}};
    std::string why;

    // When
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program), &why);

    // Then
    EXPECT_EQ(pipeline, 0u);
    EXPECT_EQ(why, "the program writes 3 arrays and a capture holds 2");
}

// Scenario: a bind group that does not fit its pipeline is refused, with the reason
//   Given the move pipeline (reads pos and vel as vec4, writes pos) and arrays of several types
//   When bind groups are made that name an unknown array, leave one out, bind an array with other
//        lanes or of another scalar, or read and write the same array
//   Then each is refused with a reason that names the array
//   And no vertex array is made for any of them
TEST_F(ComputeTest, ABindGroupThatDoesNotFitIsRefusedWithTheReason) {
    // Given
    glcb::Device dev;
    const Kernel m = move();
    const Program program{{&m}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId pos0 = dev.createArray(vec4, 8), pos1 = dev.createArray(vec4, 8), vel = dev.createArray(vec4, 8);
    const glcb::ArrayId thin = dev.createArray(vec3, 8), ints = dev.createArray({Scalar::I32, 4}, 8);
    std::string unknownIn, unknownOut, missingIn, missingOut, lanes, scalar, outType, aliased, noPipeline;

    // When
    const glcb::BindGroupId groups[] = {
        dev.createBindGroup(pipeline, {{"pos", pos0}, {"vel", vel}, {"mass", vel}}, {{"pos", pos1}}, &unknownIn),
        dev.createBindGroup(pipeline, {{"pos", pos0}, {"vel", vel}}, {{"pos", pos1}, {"vel", vel}}, &unknownOut),
        dev.createBindGroup(pipeline, {{"pos", pos0}}, {{"pos", pos1}}, &missingIn),
        dev.createBindGroup(pipeline, {{"pos", pos0}, {"vel", vel}}, {}, &missingOut),
        dev.createBindGroup(pipeline, {{"pos", pos0}, {"vel", thin}}, {{"pos", pos1}}, &lanes),
        dev.createBindGroup(pipeline, {{"pos", pos0}, {"vel", ints}}, {{"pos", pos1}}, &scalar),
        dev.createBindGroup(pipeline, {{"pos", pos0}, {"vel", vel}}, {{"pos", thin}}, &outType),
        dev.createBindGroup(pipeline, {{"pos", pos0}, {"vel", vel}}, {{"pos", vel}}, &aliased),
        dev.createBindGroup(0, {}, {}, &noPipeline),
        dev.createBindGroup(0, {}, {}),
    };

    // Then
    for (const glcb::BindGroupId g : groups) EXPECT_EQ(g, 0u);
    EXPECT_EQ(unknownIn, "mass is not an array the program reads");
    EXPECT_EQ(unknownOut, "vel is not an array the program writes");
    EXPECT_EQ(missingIn, "no array is bound to vel, which the program reads");
    EXPECT_EQ(missingOut, "no array is bound to pos, which the program writes");
    EXPECT_EQ(lanes, "vel is vec4 in the program and the array bound to it holds vec3");
    EXPECT_EQ(scalar, "vel is vec4 in the program and the array bound to it holds ivec4");
    EXPECT_EQ(outType, "pos is vec4 in the program and the array bound to it holds vec3");
    EXPECT_EQ(aliased, "pos is written into an array the same dispatch reads; write to a second array and swap");
    EXPECT_EQ(noPipeline, "the pipeline was refused");
    EXPECT_EQ(calls("V["), 0) << trace();
}

// Scenario: a dispatch through something that was refused runs nothing
//   Given a refused pipeline, and a good pipeline with a refused bind group
//   When streams dispatch through each
//   Then no program is made current and nothing is drawn
TEST_F(ComputeTest, ADispatchThroughARefusalRunsNothing) {
    // Given
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    glcb::CommandBuffer cbs[] = {glcb::CommandBuffer(dev.caps().uboAlign), glcb::CommandBuffer(dev.caps().uboAlign)};
    cbs[0].setComputePipeline(0);
    cbs[0].setBindGroup(0);
    cbs[0].dispatch(4, 1);
    cbs[1].setComputePipeline(pipeline);
    cbs[1].setBindGroup(0);
    cbs[1].dispatch(4, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cbs, 2);

    // Then
    EXPECT_EQ(calls("gl.drawArrays"), 0) << trace(from);
    EXPECT_EQ(firstIndex("gl.useProgram", from), -1) << trace(from);
}

// Scenario: the device takes its arrays and vertex arrays with it
//   Given a device with two arrays and a bind group
//   When it is destroyed
//   Then both buffers and the vertex array are deleted
TEST_F(ComputeTest, TheDeviceDeletesItsArraysAndVertexArrays) {
    // Given
    {
        glcb::Device dev;
        const Kernel k = number();
        const Program program{{&k}};
        const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
        const glcb::ArrayId a = dev.createArray(u32, 4);
        (void)dev.createArray(u32, 4);
        (void)dev.createBindGroup(pipeline, {}, {{"id", a}});
        // When
    }

    // Then
    EXPECT_EQ(calls("gl.deleteBuffer(B[100]);"), 1) << trace();
    EXPECT_EQ(calls("gl.deleteBuffer(B[101]);"), 1) << trace();
    EXPECT_EQ(calls("gl.deleteVertexArray(V[50]);"), 1) << trace();
}

// Scenario: an array that is gathered gets a texture and the group a shape block
//   Given a pipeline whose kernel reads pos, gathers bodies and writes acc
//   And arrays of 5 elements
//   When a bind group gathers bodies from the array pos is read from
//   Then a texture of one row of 8 RGBA32F texels is made for the array, sampled without filtering
//   And a uniform buffer holds the group's shape block: mask 7, 5 elements, shift 3
//   And the array's buffer is not touched
TEST_F(ComputeTest, AGatheredArrayGetsATextureAndTheGroupAShapeBlock) {
    // Given
    glcb::Device dev;
    const Kernel k = pull();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId pos = dev.createArray(vec4, 5), acc = dev.createArray(vec3, 5);
    const size_t from = g_log.size();

    // When
    std::string why;
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {{"pos", pos}}, {{"acc", acc}}, {{"bodies", pos}}, &why);

    // Then
    ASSERT_NE(pipeline, 0u);
    ASSERT_NE(group, 0u) << why;
    EXPECT_TRUE(inOrder({
        "T[80]=gl.createTexture();",
        js("gl.activeTexture", GL_TEXTURE0),
        js("gl.bindTexture", GL_TEXTURE_2D, "T[80]"),
        js("gl.texStorage2D", GL_TEXTURE_2D, 1, GL_RGBA32F, 8, 1),
        "B[102]=gl.createBuffer();",
        js("gl.bindBuffer", GL_UNIFORM_BUFFER, "B[102]"),
        js("gl.bufferData", GL_UNIFORM_BUFFER, "new Uint8Array([7,0,0,0,5,0,0,0,3,0,0,0,0,0,0,0])", GL_STATIC_DRAW),
    })) << trace(from);
    EXPECT_EQ(calls(js("gl.texParameteri", GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)), 1) << trace(from);
    EXPECT_EQ(calls(js("gl.texParameteri", GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)), 1) << trace(from);
    EXPECT_EQ(calls("gl.texSubImage2D"), 0) << trace(from);
}

// Scenario: a dispatch copies a gathered array into its texture once, and binds it
//   Given a bind group that gathers an array nothing writes
//   When the dispatch is submitted twice
//   Then the first submit copies the array's buffer into the texture, through the pixel unpack binding
//   And leaves that binding empty: the buffer may be a capture target next
//   And binds the texture to unit 0 without a sampler object, and the shape block to its slot
//   And the second submit copies nothing
TEST_F(ComputeTest, ADispatchCopiesAGatheredArrayIntoItsTextureOnce) {
    // Given
    glcb::Device dev;
    const Kernel k = pull();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId pos = dev.createArray(vec4, 5), acc = dev.createArray(vec3, 5);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {{"pos", pos}}, {{"acc", acc}}, {{"bodies", pos}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(5, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);
    const size_t second = g_log.size();
    dev.submit(compute(), cb);

    // Then
    ASSERT_NE(group, 0u);
    EXPECT_TRUE(inOrder({
        js("gl.bindBuffer", GL_PIXEL_UNPACK_BUFFER, "B[100]"),
        js("gl.texSubImage2D", GL_TEXTURE_2D, 0, 0, 0, 5, 1, GL_RGBA, GL_FLOAT, 0),
        js("gl.bindBuffer", GL_PIXEL_UNPACK_BUFFER, "B[0]"),
        js("gl.bindBufferRange", GL_UNIFORM_BUFFER, glcb::kernel::kShapeSlot, "B[102]", 0, 16),
        js("gl.beginTransformFeedback", GL_POINTS),
    })) << trace(from);
    EXPECT_EQ(calls(js("gl.bindSampler", 0, "S[0]")), 1) << trace(from);
    EXPECT_EQ(calls("gl.texSubImage2D"), 1) << trace(from);
    EXPECT_EQ(firstIndex("gl.bindBuffer(" + std::to_string(GL_PIXEL_UNPACK_BUFFER), second), -1) << trace(second);
    EXPECT_NE(firstIndex(js("gl.drawArrays", GL_POINTS, 0, 5), second), -1) << trace(second);
}

// Scenario: an array a dispatch wrote is copied again before it is gathered
//   Given two bind groups that ping-pong an array: each gathers what it reads and writes the other
//   When three dispatches run there, back and there in one submit
//   Then each dispatch copies the array it gathers first: the buffer the dispatch before it captured into
//   And every copy comes before the draw that gathers it
TEST_F(ComputeTest, AnArrayADispatchWroteIsCopiedAgainBeforeItIsGathered) {
    // Given
    glcb::Device dev;
    const Kernel k = attract();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId a = dev.createArray(vec4, 5), b = dev.createArray(vec4, 5);
    const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"pos", a}}, {{"pos", b}}, {{"bodies", a}});
    const glcb::BindGroupId back = dev.createBindGroup(pipeline, {{"pos", b}}, {{"pos", a}}, {{"bodies", b}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    for (const glcb::BindGroupId group : {there, back, there}) {
        cb.setBindGroup(group);
        cb.dispatch(5, 1);
    }
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    ASSERT_NE(there, 0u);
    ASSERT_NE(back, 0u);
    const std::string draw = js("gl.drawArrays", GL_POINTS, 0, 5);
    EXPECT_TRUE(inOrder({
        js("gl.bindBuffer", GL_PIXEL_UNPACK_BUFFER, "B[100]"),
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[101]"),
        draw,
        js("gl.bindBuffer", GL_PIXEL_UNPACK_BUFFER, "B[101]"),
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[100]"),
        draw,
        js("gl.bindBuffer", GL_PIXEL_UNPACK_BUFFER, "B[100]"),
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[101]"),
        draw,
    })) << trace(from);
    EXPECT_EQ(calls("gl.texSubImage2D"), 3) << trace(from);
    EXPECT_EQ(calls("T["), 2) << trace();
}

// Scenario: a kernel may gather the array it writes
//   Given a bind group that gathers an array and writes the same one
//   When it is dispatched twice
//   Then the group is accepted: the texture is the array as it was before the draw
//   And each dispatch copies the array first, because the one before wrote it
TEST_F(ComputeTest, AKernelMayGatherTheArrayItWrites) {
    // Given
    glcb::Device dev;
    const Kernel k = reverse();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId x = dev.createArray(u32, 6);
    std::string why;
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"x", x}}, {{"x", x}}, &why);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(6, 1);
    cb.dispatch(6, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    ASSERT_NE(group, 0u) << why;
    const std::string copy = js("gl.texSubImage2D", GL_TEXTURE_2D, 0, 0, 0, 6, 1, GL_RED_INTEGER, GL_UNSIGNED_INT, 0);
    const std::string draw = js("gl.drawArrays", GL_POINTS, 0, 6);
    EXPECT_TRUE(inOrder({copy, draw, copy, draw})) << trace(from);
}

// Scenario: the device counts the copies a ping-pong over buffers costs
//   Given a new device, which has copied nothing
//   And two bind groups that ping-pong an array: each gathers what it reads and writes the other
//   When three dispatches run there, back and there in one submit, and then four more steps as one repeat
//   Then the device has made three copies after the first submit, and seven after the second:
//     one for every step, because the step before wrote what it gathers
TEST_F(ComputeTest, TheDeviceCountsACopyForEveryStepThatGathersWhatTheLastWrote) {
    // Given
    glcb::Device dev;
    const uint64_t atFirst = dev.gatherCopies();
    const Kernel k = attract();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId a = dev.createArray(vec4, 5), b = dev.createArray(vec4, 5);
    const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"pos", a}}, {{"pos", b}}, {{"bodies", a}});
    const glcb::BindGroupId back = dev.createBindGroup(pipeline, {{"pos", b}}, {{"pos", a}}, {{"bodies", b}});
    ASSERT_NE(there, 0u);
    ASSERT_NE(back, 0u);
    glcb::CommandBuffer dispatches(dev.caps().uboAlign), repeat(dev.caps().uboAlign);
    dispatches.setComputePipeline(pipeline);
    for (const glcb::BindGroupId group : {there, back, there}) {
        dispatches.setBindGroup(group);
        dispatches.dispatch(5, 1);
    }
    repeat.setComputePipeline(pipeline);
    repeat.repeat(4, {back, there}, 5, 1);
    const uint64_t beforeAnyDispatch = dev.gatherCopies();

    // When
    dev.submit(compute(), dispatches);
    const uint64_t afterDispatches = dev.gatherCopies();
    dev.submit(compute(), repeat);

    // Then
    EXPECT_EQ(atFirst, 0u);
    EXPECT_EQ(beforeAnyDispatch, 0u);  // making arrays and groups copies nothing
    EXPECT_EQ(afterDispatches, 3u);
    EXPECT_EQ(dev.gatherCopies(), 7u);
}

// Scenario: an array nothing writes costs one copy, however often it is gathered
//   Given a bind group that gathers an array nothing writes
//   When its dispatch is submitted twice, the array is then said to have been written by other code,
//     and the dispatch is submitted twice more
//   Then the device has made one copy after the first two submits, and two after all four
TEST_F(ComputeTest, AnArrayNothingWritesIsCountedOnceUntilItIsWritten) {
    // Given
    glcb::Device dev;
    const Kernel k = pull();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId pos = dev.createArray(vec4, 5), acc = dev.createArray(vec3, 5);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {{"pos", pos}}, {{"acc", acc}}, {{"bodies", pos}});
    ASSERT_NE(group, 0u);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(5, 1);

    // When
    dev.submit(compute(), cb);
    dev.submit(compute(), cb);
    const uint64_t unwritten = dev.gatherCopies();
    dev.wrote(pos);
    dev.submit(compute(), cb);
    dev.submit(compute(), cb);

    // Then
    EXPECT_EQ(unwritten, 1u);
    EXPECT_EQ(dev.gatherCopies(), 2u);
}

// Scenario: a copy is counted by the array, not by the pieces it is copied in
//   Given a context whose textures may be 2048 a side, and a dispatch that gathers two arrays:
//     one of 10000 floats, copied as its full rows and then the rest, and one of 100
//   When it is submitted
//   Then the device has made two copies
TEST_F(ComputeTest, ACopyIsCountedByTheArrayNotByItsPieces) {
    // Given
    glcb::Device dev;
    const Kernel k = mix();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId left = dev.createArray(f32, 100), right = dev.createArray(f32, 10000);
    const glcb::ArrayId y = dev.createArray(f32, 100);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"y", y}}, {{"left", left}, {"right", right}});
    ASSERT_NE(group, 0u);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(100, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_EQ(calls("gl.texSubImage2D", from), 3) << trace(from);
    EXPECT_EQ(dev.gatherCopies(), 2u);
}

// Scenario: gathering an array that lives in a texture is never counted
//   Given a bind group that gathers an array in a texture and writes one in a buffer
//   When its dispatch is submitted, the array is said to have been written, and it is submitted again
//   Then the device has made no copy
TEST_F(ComputeTest, GatheringAnArrayInATextureIsNeverCounted) {
    // Given
    glcb::Device dev;
    const Kernel k = reverse();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const uint32_t data[6] = {1, 2, 3, 4, 5, 6};
    const glcb::ArrayId table = dev.createArray(u32, 6, data, Home::Texture);
    const glcb::ArrayId out = dev.createArray(u32, 6);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"x", out}}, {{"x", table}});
    ASSERT_NE(group, 0u);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(6, 1);

    // When
    dev.submit(compute(), cb);
    dev.wrote(table);
    dev.submit(compute(), cb);

    // Then
    EXPECT_EQ(dev.gatherCopies(), 0u);
}

// Scenario: a program over textures that gathers an array in a buffer pays for the copy too
//   Given a kernel planned over textures, and a bind group that gathers an array in a buffer
//   When its dispatch is submitted twice
//   Then the device has made one copy: the triangle wrote a texture, not the buffer
TEST_F(ComputeTest, AProgramOverTexturesThatGathersABufferIsCountedToo) {
    // Given
    glcb::Device dev;
    const Kernel k = reverse();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const uint32_t data[6] = {1, 2, 3, 4, 5, 6};
    const glcb::ArrayId table = dev.createArray(u32, 6, data);
    const glcb::ArrayId out = dev.createArray(u32, 6, nullptr, Home::Texture);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"x", out}}, {{"x", table}});
    ASSERT_NE(group, 0u);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(6, 1);

    // When
    dev.submit(compute(), cb);
    dev.submit(compute(), cb);

    // Then
    EXPECT_EQ(dev.gatherCopies(), 1u);
}

// Scenario: the device counts the dispatches it drew, over buffers and over textures
//   Given a dispatch over buffers in one command buffer and one over textures in another
//   When nothing is submitted, then the first, then the second twice
//   Then the device has drawn no dispatch, then one, then three
//   And it drew as many times as it counted
TEST_F(ComputeTest, TheDeviceCountsTheDispatchesItDrew) {
    // Given
    glcb::Device dev;
    const Kernel k = twice();
    const Program program{{&k}};
    const glcb::ComputePipelineId overBuffers = dev.createComputePipeline(program, buffers(program));
    const glcb::ComputePipelineId overTextures = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId a = dev.createArray(u32, 4), b = dev.createArray(u32, 4);
    const glcb::ArrayId c = dev.createArray(u32, 4, nullptr, Home::Texture), d = dev.createArray(u32, 4, nullptr, Home::Texture);
    const glcb::BindGroupId captured = dev.createBindGroup(overBuffers, {{"x", a}}, {{"x", b}});
    const glcb::BindGroupId drawn = dev.createBindGroup(overTextures, {{"x", c}}, {{"x", d}});
    ASSERT_NE(captured, 0u);
    ASSERT_NE(drawn, 0u);
    glcb::CommandBuffer first(dev.caps().uboAlign), second(dev.caps().uboAlign);
    first.setComputePipeline(overBuffers);
    first.setBindGroup(captured);
    first.dispatch(4, 1);
    second.setComputePipeline(overTextures);
    second.setBindGroup(drawn);
    second.dispatch(4, 1);
    const size_t from = g_log.size();

    // When
    const uint64_t atFirst = dev.dispatches();
    dev.submit(compute(), first);
    const uint64_t afterOne = dev.dispatches();
    dev.submit(compute(), second);
    dev.submit(compute(), second);

    // Then
    EXPECT_EQ(atFirst, 0u);
    EXPECT_EQ(afterOne, 1u);
    EXPECT_EQ(dev.dispatches(), 3u);
    EXPECT_EQ(calls("gl.drawArrays", from), 3) << trace(from);
}

// Scenario: every step of a repeat is a dispatch the device drew
//   Given the pipeline that doubles an array, two arrays of 4 in textures and a group each way
//   When a repeat of 5 steps through the two groups is submitted
//   Then the device has drawn five dispatches
TEST_F(ComputeTest, EveryStepOfARepeatIsADispatchTheDeviceDrew) {
    // Given
    glcb::Device dev;
    const Kernel k = twice();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId a = dev.createArray(u32, 4, nullptr, Home::Texture);
    const glcb::ArrayId b = dev.createArray(u32, 4, nullptr, Home::Texture);
    const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"x", a}}, {{"x", b}});
    const glcb::BindGroupId back = dev.createBindGroup(pipeline, {{"x", b}}, {{"x", a}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.repeat(5, {there, back}, 4, 1);

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_EQ(dev.dispatches(), 5u);
}

// Scenario: an array longer than a row is copied as its full rows and then the rest
//   Given a context whose textures may be 2048 a side, and arrays of 10000, 4096 and 100 uint
//   When each is gathered by a dispatch
//   Then the first is a 2048 x 5 texture, copied as 4 rows and then 1808 texels from byte 32768
//   And the second is 2048 x 2, copied in one piece
//   And the third is 128 x 1, of which 100 texels are copied
TEST_F(ComputeTest, ALongArrayIsCopiedAsItsFullRowsAndThenTheRest) {
    // Given
    glcb::Device dev;
    const Kernel k = reverse();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId out = dev.createArray(u32, 10000);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    const size_t from = g_log.size();
    for (const uint32_t count : {10000u, 4096u, 100u}) {
        cb.setBindGroup(dev.createBindGroup(pipeline, {}, {{"x", out}}, {{"x", dev.createArray(u32, count)}}));
        cb.dispatch(count, 1);
    }

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        js("gl.texStorage2D", GL_TEXTURE_2D, 1, GL_R32UI, 2048, 5),
        js("gl.texStorage2D", GL_TEXTURE_2D, 1, GL_R32UI, 2048, 2),
        js("gl.texStorage2D", GL_TEXTURE_2D, 1, GL_R32UI, 128, 1),
        js("gl.texSubImage2D", GL_TEXTURE_2D, 0, 0, 0, 2048, 4, GL_RED_INTEGER, GL_UNSIGNED_INT, 0),
        js("gl.texSubImage2D", GL_TEXTURE_2D, 0, 0, 4, 1808, 1, GL_RED_INTEGER, GL_UNSIGNED_INT, 32768),
        js("gl.texSubImage2D", GL_TEXTURE_2D, 0, 0, 0, 2048, 2, GL_RED_INTEGER, GL_UNSIGNED_INT, 0),
        js("gl.texSubImage2D", GL_TEXTURE_2D, 0, 0, 0, 100, 1, GL_RED_INTEGER, GL_UNSIGNED_INT, 0),
    })) << trace(from);
    EXPECT_EQ(calls("gl.texSubImage2D"), 4) << trace(from);
}

// Scenario: every element type has its texture format
//   Given the twelve element types: float, int and uint, of one to four lanes
//   When an array of each is gathered by a dispatch
//   Then its texture has 32 bits a lane of that kind, and the copy names the matching format and type
TEST_F(ComputeTest, EveryElementTypeHasItsTextureFormat) {
    // Given
    struct Row {
        Type type;
        GLenum internal, format, lane;
    };
    const Row rows[] = {
        {{Scalar::F32, 1}, GL_R32F, GL_RED, GL_FLOAT},
        {{Scalar::F32, 2}, GL_RG32F, GL_RG, GL_FLOAT},
        {{Scalar::F32, 3}, GL_RGB32F, GL_RGB, GL_FLOAT},
        {{Scalar::F32, 4}, GL_RGBA32F, GL_RGBA, GL_FLOAT},
        {{Scalar::I32, 1}, GL_R32I, GL_RED_INTEGER, GL_INT},
        {{Scalar::I32, 2}, GL_RG32I, GL_RG_INTEGER, GL_INT},
        {{Scalar::I32, 3}, GL_RGB32I, GL_RGB_INTEGER, GL_INT},
        {{Scalar::I32, 4}, GL_RGBA32I, GL_RGBA_INTEGER, GL_INT},
        {{Scalar::U32, 1}, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT},
        {{Scalar::U32, 2}, GL_RG32UI, GL_RG_INTEGER, GL_UNSIGNED_INT},
        {{Scalar::U32, 3}, GL_RGB32UI, GL_RGB_INTEGER, GL_UNSIGNED_INT},
        {{Scalar::U32, 4}, GL_RGBA32UI, GL_RGBA_INTEGER, GL_UNSIGNED_INT},
    };
    glcb::Device dev;
    const glcb::ArrayId out = dev.createArray(u32, 4);

    for (const Row& row : rows) {
        Kernel k;
        k.name = "probe";
        k.gather = {{"table", row.type}};
        k.out = {{"n", u32}};
        k.body = "s.n = uint(size_table());";
        const Program program{{&k}};
        const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
        const glcb::BindGroupId group =
            dev.createBindGroup(pipeline, {}, {{"n", out}}, {{"table", dev.createArray(row.type, 4)}});
        glcb::CommandBuffer cb(dev.caps().uboAlign);
        cb.setComputePipeline(pipeline);
        cb.setBindGroup(group);
        cb.dispatch(4, 1);
        const size_t from = g_log.size();

        // When
        dev.submit(compute(), cb);

        // Then
        ASSERT_NE(group, 0u);
        const std::string type = glcb::kernel::glslType(row.type);
        EXPECT_EQ(calls(js("gl.texStorage2D", GL_TEXTURE_2D, 1, row.internal, 4, 1)), 1) << type << trace();
        EXPECT_NE(firstIndex(js("gl.texSubImage2D", GL_TEXTURE_2D, 0, 0, 0, 4, 1, row.format, row.lane, 0), from), -1)
            << type << trace(from);
    }
}

// Scenario: two bind groups that gather one array share its texture
//   Given an array
//   When two bind groups gather it and both are dispatched
//   Then one texture is made, and it is copied into once
TEST_F(ComputeTest, TwoGroupsThatGatherOneArrayShareItsTexture) {
    // Given
    glcb::Device dev;
    const Kernel k = reverse();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId table = dev.createArray(u32, 6), a = dev.createArray(u32, 6), b = dev.createArray(u32, 6);
    const size_t from = g_log.size();

    // When
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    for (const glcb::ArrayId out : {a, b}) {
        cb.setBindGroup(dev.createBindGroup(pipeline, {}, {{"x", out}}, {{"x", table}}));
        cb.dispatch(6, 1);
    }
    dev.submit(compute(), cb);

    // Then
    EXPECT_EQ(calls("T["), 1) << trace(from);
    EXPECT_EQ(calls("gl.texSubImage2D"), 1) << trace(from);
    EXPECT_EQ(calls(js("gl.drawArrays", GL_POINTS, 0, 6)), 2) << trace(from);
}

// Scenario: two gathers sit on two units, and a copy goes to the unit of its texture
//   Given a kernel that gathers two arrays, dispatched once
//   When other code is said to have written the first array, and the dispatch runs again
//   Then the first dispatch copied both, each with its unit active
//   And the second selects unit 0 again before it copies the first array, and copies nothing else
//   And the shape block carries both shapes
TEST_F(ComputeTest, ACopyGoesToTheUnitOfItsTexture) {
    // Given
    glcb::Device dev;
    const Kernel k = mix();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId left = dev.createArray(f32, 4), right = dev.createArray(f32, 16), out = dev.createArray(f32, 4);
    const size_t made = g_log.size();
    const glcb::BindGroupId group =
        dev.createBindGroup(pipeline, {}, {{"y", out}}, {{"right", right}, {"left", left}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(4, 1);
    const size_t first = g_log.size();
    dev.submit(compute(), cb);
    const size_t second = g_log.size();

    // When
    dev.wrote(left);
    dev.submit(compute(), cb);

    // Then
    ASSERT_NE(group, 0u);
    EXPECT_NE(firstIndex(js("gl.bufferData", GL_UNIFORM_BUFFER,
                            "new Uint8Array([3,0,0,0,4,0,0,0,2,0,0,0,0,0,0,0,15,0,0,0,16,0,0,0,4,0,0,0,0,0,0,0])",
                            GL_STATIC_DRAW), made), -1) << trace(made);
    EXPECT_TRUE(inOrder({
        js("gl.activeTexture", GL_TEXTURE0),
        js("gl.bindTexture", GL_TEXTURE_2D, "T[80]"),
        js("gl.texSubImage2D", GL_TEXTURE_2D, 0, 0, 0, 4, 1, GL_RED, GL_FLOAT, 0),
        js("gl.activeTexture", GL_TEXTURE0 + 1),
        js("gl.bindTexture", GL_TEXTURE_2D, "T[81]"),
        js("gl.texSubImage2D", GL_TEXTURE_2D, 0, 0, 0, 16, 1, GL_RED, GL_FLOAT, 0),
        js("gl.bindBufferRange", GL_UNIFORM_BUFFER, glcb::kernel::kShapeSlot, "B[103]", 0, 32),
        js("gl.drawArrays", GL_POINTS, 0, 4),
        js("gl.activeTexture", GL_TEXTURE0),
        js("gl.bindBuffer", GL_PIXEL_UNPACK_BUFFER, "B[100]"),
        js("gl.texSubImage2D", GL_TEXTURE_2D, 0, 0, 0, 4, 1, GL_RED, GL_FLOAT, 0),
        js("gl.drawArrays", GL_POINTS, 0, 4),
    })) << trace(first);
    EXPECT_EQ(firstIndex("gl.bindTexture", second), -1) << trace(second);
    EXPECT_EQ(calls("gl.texSubImage2D"), 3) << trace(first);
}

// Scenario: a gathered unit loses the sampler object an earlier draw left on it
//   Given a raster stream that left a filtering sampler object on unit 0
//   When a dispatch gathers through unit 0
//   Then the unit's sampler object is unbound: an integer texture is incomplete under a filtering one
TEST_F(ComputeTest, AGatheredUnitLosesTheSamplerAnEarlierDrawLeft) {
    // Given
    glcb::Device dev;
    const Kernel k = reverse();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId x = dev.createArray(u32, 6), y = dev.createArray(u32, 6);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"x", y}}, {{"x", x}});
    glcb::CommandBuffer draw(dev.caps().uboAlign);
    draw.setTexture(0, GL_TEXTURE_2D, 7, 3);
    dev.submit(glcb::PassDesc{}, draw);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(6, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        js("gl.bindTexture", GL_TEXTURE_2D, "T[80]"),
        js("gl.bindSampler", 0, "S[0]"),
        js("gl.drawArrays", GL_POINTS, 0, 6),
    })) << trace(from);
}

// Scenario: making a gathered array's texture is known to the device's picture of unit 0
//   Given a draw that left the application's texture on unit 0
//   When a bind group is created, which makes a texture and binds it on unit 0 to give it storage
//   And the same draw is submitted again
//   Then the application's texture is bound again: the device knows unit 0 no longer holds it
TEST_F(ComputeTest, MakingATextureIsKnownToTheDevicesPictureOfUnit0) {
    // Given
    glcb::Device dev;
    const Kernel k = reverse();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId x = dev.createArray(u32, 6);
    glcb::CommandBuffer draw(dev.caps().uboAlign);
    draw.setTexture(0, GL_TEXTURE_2D, 7);
    dev.submit(glcb::PassDesc{}, draw);

    // When
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"x", x}}, {{"x", x}});
    const size_t from = g_log.size();
    dev.submit(glcb::PassDesc{}, draw);

    // Then
    ASSERT_NE(group, 0u);
    EXPECT_NE(firstIndex(js("gl.bindTexture", GL_TEXTURE_2D, "T[7]"), from), -1) << trace(from);
}

// Scenario: a gather binding that does not fit its pipeline is refused, with the reason
//   Given a pipeline that gathers vec4 bodies, in a context whose textures hold 16 texels
//   When bind groups name a gather the program does not have, leave bodies out, bind an array of
//     another type, or bind an array of 17 elements
//   Then each is refused and the reason names the array
//   And an array of 16 elements is accepted
TEST_F(ComputeTest, AGatherBindingThatDoesNotFitIsRefusedWithTheReason) {
    // Given
    g_gl.maxTextureSize = 4;
    glcb::Device dev;
    const Kernel k = pull();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId pos = dev.createArray(vec4, 16), acc = dev.createArray(vec3, 16);
    const glcb::ArrayId thin = dev.createArray(vec3, 16), big = dev.createArray(vec4, 17);

    // When
    std::string unknown, missing, type, large, fits;
    const glcb::BindGroupId refused[] = {
        dev.createBindGroup(pipeline, {{"pos", pos}}, {{"acc", acc}}, {{"bodies", pos}, {"mass", pos}}, &unknown),
        dev.createBindGroup(pipeline, {{"pos", pos}}, {{"acc", acc}}, std::vector<glcb::Bind>{}, &missing),
        dev.createBindGroup(pipeline, {{"pos", pos}}, {{"acc", acc}}, {{"bodies", thin}}, &type),
        dev.createBindGroup(pipeline, {{"pos", pos}}, {{"acc", acc}}, {{"bodies", big}}, &large),
    };
    const size_t from = g_log.size();
    const glcb::BindGroupId accepted = dev.createBindGroup(pipeline, {{"pos", pos}}, {{"acc", acc}}, {{"bodies", pos}}, &fits);

    // Then
    EXPECT_THAT(refused, ::testing::Each(0u));
    EXPECT_EQ(unknown, "mass is not an array the program gathers");
    EXPECT_EQ(missing, "no array is bound to bodies, which the program gathers");
    EXPECT_EQ(type, "bodies is vec4 in the program and the array bound to it holds vec3");
    EXPECT_EQ(large, "bodies is bound to an array of 17 elements and a texture of this context holds 16");
    EXPECT_NE(accepted, 0u) << fits;
    EXPECT_EQ(calls("T["), 1) << trace();
    EXPECT_NE(firstIndex(js("gl.texStorage2D", GL_TEXTURE_2D, 1, GL_RGBA32F, 4, 4), from), -1) << trace(from);
}

// Scenario: the device takes its textures and shape blocks with it
//   Given a device with a bind group that gathers an array
//   When it is destroyed
//   Then the array's texture and the group's shape buffer are deleted
TEST_F(ComputeTest, TheDeviceDeletesItsTexturesAndShapeBlocks) {
    // Given
    {
        glcb::Device dev;
        const Kernel k = reverse();
        const Program program{{&k}};
        const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
        const glcb::ArrayId x = dev.createArray(u32, 6);
        (void)dev.createArray(u32, 6);  // never gathered: no texture to delete
        (void)dev.createBindGroup(pipeline, {}, {{"x", x}}, {{"x", x}});
        // When
    }

    // Then
    EXPECT_EQ(calls("gl.deleteTexture(T[80]);"), 1) << trace();
    EXPECT_EQ(calls("gl.deleteTexture"), 1) << trace();
    EXPECT_EQ(calls("gl.deleteBuffer(B[102]);"), 1) << trace();
}

// Scenario: an array that lives in a texture is a texture and no buffer
//   Given a device
//   When an array of 5 elements of three uints is created in a texture, with data
//   Then no buffer is made
//   And a texture of one row of 8 RGBA32UI texels is, sampled without filtering:
//     a three-lane array takes four-lane texels, which a framebuffer can draw into
//   And the whole row is uploaded once: the elements with a zero fourth lane, then zeros
//   And the device hands out the texture, and no buffer, for the array
TEST_F(ComputeTest, AnArrayInATextureIsATextureAndNoBuffer) {
    // Given
    glcb::Device dev;
    const uint32_t data[15] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const size_t from = g_log.size();

    // When
    const glcb::ArrayId tag = dev.createArray({Scalar::U32, 3}, 5, data, Home::Texture);

    // Then
    ASSERT_NE(tag, 0u);
    EXPECT_EQ(calls("B[", from), 0) << trace(from);
    const std::string texels =
        "new Uint32Array(new Uint8Array([1,0,0,0,2,0,0,0,3,0,0,0,0,0,0,0,4,0,0,0,5,0,0,0,6,0,0,0,0,0,0,0,"
        "7,0,0,0,8,0,0,0,9,0,0,0,0,0,0,0,10,0,0,0,11,0,0,0,12,0,0,0,0,0,0,0,13,0,0,0,14,0,0,0,15,0,0,0,0,0,0,0,"
        "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]).buffer)";
    EXPECT_TRUE(inOrder({
        "T[80]=gl.createTexture();",
        js("gl.activeTexture", GL_TEXTURE0),
        js("gl.bindTexture", GL_TEXTURE_2D, "T[80]"),
        js("gl.texStorage2D", GL_TEXTURE_2D, 1, GL_RGBA32UI, 8, 1),
        js("gl.texSubImage2D", GL_TEXTURE_2D, 0, 0, 0, 8, 1, GL_RGBA_INTEGER, GL_UNSIGNED_INT, texels),
    }, from)) << trace(from);
    EXPECT_EQ(calls(js("gl.texParameteri", GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST), from), 1) << trace(from);
    EXPECT_EQ(calls(js("gl.texParameteri", GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST), from), 1) << trace(from);
    EXPECT_EQ(calls("gl.texSubImage2D", from), 1) << trace(from);
    EXPECT_EQ(dev.texture(tag), 80u);
    EXPECT_EQ(dev.buffer(tag), 0u);
    EXPECT_EQ(dev.home(tag), Home::Texture);
    EXPECT_EQ(dev.bytes(tag), 60u);
}

// Scenario: an array in a buffer has no texture until it is gathered
//   Given a device
//   When an array is created without naming a home
//   Then it lives in a buffer and has no texture
TEST_F(ComputeTest, AnArrayLivesInABufferUnlessToldOtherwise) {
    // Given
    glcb::Device dev;

    // When
    const glcb::ArrayId x = dev.createArray(u32, 4);

    // Then
    EXPECT_EQ(dev.home(x), Home::Buffer);
    EXPECT_EQ(dev.texture(x), 0u);
    EXPECT_NE(dev.buffer(x), 0u);
}

// Scenario: an array in a texture without data is only allocated
//   Given a device
//   When an array of 5000 floats is created in a texture without data
//   Then its texture is 3 rows of 2048 texels, the longest row this context has
//   And nothing is uploaded
TEST_F(ComputeTest, AnArrayInATextureWithoutDataIsOnlyAllocated) {
    // Given
    glcb::Device dev;
    const size_t from = g_log.size();

    // When
    const glcb::ArrayId x = dev.createArray(f32, 5000, nullptr, Home::Texture);

    // Then
    ASSERT_NE(x, 0u);
    EXPECT_EQ(calls(js("gl.texStorage2D", GL_TEXTURE_2D, 1, GL_R32F, 2048, 3), from), 1) << trace(from);
    EXPECT_EQ(calls("gl.texSubImage2D", from), 0) << trace(from);
}

// Scenario: an array of several rows is uploaded whole, in one call
//   Given a context whose textures are 2 texels a side
//   When an array of 3 uints is created in a texture, with data
//   Then both rows of 2 are uploaded at once: the 3 elements, then a zero
TEST_F(ComputeTest, AnArrayOfSeveralRowsIsUploadedWhole) {
    // Given
    g_gl.maxTextureSize = 2;
    glcb::Device dev;
    const uint32_t data[3] = {7, 8, 9};
    const size_t from = g_log.size();

    // When
    const glcb::ArrayId x = dev.createArray(u32, 3, data, Home::Texture);

    // Then
    ASSERT_NE(x, 0u);
    EXPECT_EQ(calls(js("gl.texSubImage2D", GL_TEXTURE_2D, 0, 0, 0, 2, 2, GL_RED_INTEGER, GL_UNSIGNED_INT,
                       "new Uint32Array(new Uint8Array([7,0,0,0,8,0,0,0,9,0,0,0,0,0,0,0]).buffer)"), from), 1)
        << trace(from);
    EXPECT_EQ(calls("gl.texSubImage2D", from), 1) << trace(from);
}

// Scenario: every element type has a texture format a framebuffer can draw into
//   Given the twelve element types: float, int and uint, of one to four lanes
//   When an array of each is created in a texture, with data
//   Then its texture has 32 bits a lane of that kind, with four lanes for a three-lane type
//   And the upload names the matching format and type, and hands over numbers of that kind
TEST_F(ComputeTest, EveryElementTypeHasATextureFormatAFramebufferDrawsInto) {
    // Given
    struct Row {
        Type type;
        GLenum internal, format, lane;
        const char* view;
    };
    const Row rows[] = {
        {{Scalar::F32, 1}, GL_R32F, GL_RED, GL_FLOAT, "new Float32Array("},
        {{Scalar::F32, 2}, GL_RG32F, GL_RG, GL_FLOAT, "new Float32Array("},
        {{Scalar::F32, 3}, GL_RGBA32F, GL_RGBA, GL_FLOAT, "new Float32Array("},
        {{Scalar::F32, 4}, GL_RGBA32F, GL_RGBA, GL_FLOAT, "new Float32Array("},
        {{Scalar::I32, 1}, GL_R32I, GL_RED_INTEGER, GL_INT, "new Int32Array("},
        {{Scalar::I32, 2}, GL_RG32I, GL_RG_INTEGER, GL_INT, "new Int32Array("},
        {{Scalar::I32, 3}, GL_RGBA32I, GL_RGBA_INTEGER, GL_INT, "new Int32Array("},
        {{Scalar::I32, 4}, GL_RGBA32I, GL_RGBA_INTEGER, GL_INT, "new Int32Array("},
        {{Scalar::U32, 1}, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, "new Uint32Array("},
        {{Scalar::U32, 2}, GL_RG32UI, GL_RG_INTEGER, GL_UNSIGNED_INT, "new Uint32Array("},
        {{Scalar::U32, 3}, GL_RGBA32UI, GL_RGBA_INTEGER, GL_UNSIGNED_INT, "new Uint32Array("},
        {{Scalar::U32, 4}, GL_RGBA32UI, GL_RGBA_INTEGER, GL_UNSIGNED_INT, "new Uint32Array("},
    };
    glcb::Device dev;
    const uint32_t zeros[4] = {};

    for (const Row& row : rows) {
        const size_t from = g_log.size();

        // When
        const glcb::ArrayId made = dev.createArray(row.type, 1, zeros, Home::Texture);

        // Then
        const std::string what = glcb::kernel::glslType(row.type) + "\n" + trace(from);
        EXPECT_NE(made, 0u) << what;
        EXPECT_EQ(calls(js("gl.texStorage2D", GL_TEXTURE_2D, 1, row.internal, 1, 1), from), 1) << what;
        const std::string upload = js("gl.texSubImage2D", GL_TEXTURE_2D, 0, 0, 0, 1, 1, row.format, row.lane, row.view);
        EXPECT_EQ(calls(upload.substr(0, upload.size() - 2), from), 1) << what;
    }
}

// Scenario: an array too large for a texture of the context is not made in one
//   Given a context whose textures are 4 texels a side
//   When an array of 17 elements is created in a texture, and one of 16
//   Then the first is refused with both numbers and no texture is made for it
//   And the second is made
//   And an array of 17 elements in a buffer is made as before
TEST_F(ComputeTest, AnArrayTooLargeForATextureIsNotMadeInOne) {
    // Given
    g_gl.maxTextureSize = 4;
    glcb::Device dev;
    std::string why;

    // When
    const glcb::ArrayId tooLarge = dev.createArray(u32, 17, nullptr, Home::Texture, &why);
    const glcb::ArrayId silent = dev.createArray(u32, 17, nullptr, Home::Texture);
    const int textures = calls("T[");
    const glcb::ArrayId fits = dev.createArray(u32, 16, nullptr, Home::Texture);
    const glcb::ArrayId inBuffer = dev.createArray(u32, 17);

    // Then
    EXPECT_EQ(tooLarge, 0u);
    EXPECT_EQ(silent, 0u);
    EXPECT_EQ(why, "an array of 17 elements does not fit a texture of this context, which holds 16");
    EXPECT_EQ(textures, 0);
    EXPECT_NE(fits, 0u);
    EXPECT_EQ(calls(js("gl.texStorage2D", GL_TEXTURE_2D, 1, GL_R32UI, 4, 4)), 1) << trace();
    EXPECT_NE(inBuffer, 0u);
}

// Scenario: an array that lives in a texture is gathered as it is, with no copy
//   Given a kernel that gathers x and writes x reversed, and an array of 6 uints in a texture
//   And a bind group that gathers it and writes an array in a buffer
//   When the dispatch is submitted, the array is said to have been written, other code is said
//     to have changed the bindings, and the dispatch is submitted again
//   Then no second texture was made for it and its shape is the fold of its own texture: mask 7, 6 elements, shift 3
//   And the first dispatch finds the texture on unit 0, where making it left it, and the second binds it again
//   And nothing is ever copied into it
TEST_F(ComputeTest, AnArrayInATextureIsGatheredAsItIs) {
    // Given
    glcb::Device dev;
    const Kernel k = reverse();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const uint32_t data[6] = {1, 2, 3, 4, 5, 6};
    const glcb::ArrayId table = dev.createArray(u32, 6, data, Home::Texture);
    const glcb::ArrayId out = dev.createArray(u32, 6);
    const size_t made = g_log.size();
    std::string why;
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"x", out}}, {{"x", table}}, &why);
    ASSERT_NE(group, 0u) << why;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(6, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);
    dev.wrote(table);
    dev.invalidate();
    dev.submit(compute(), cb);

    // Then
    EXPECT_EQ(calls("T[", made), 0) << trace(made);
    EXPECT_EQ(calls(js("gl.bufferData", GL_UNIFORM_BUFFER, "new Uint8Array([7,0,0,0,6,0,0,0,3,0,0,0,0,0,0,0])", GL_STATIC_DRAW), made), 1)
        << trace(made);
    EXPECT_EQ(calls(js("gl.bindTexture", GL_TEXTURE_2D, "T[80]"), from), 1) << trace(from);
    EXPECT_TRUE(inOrder({
        js("gl.drawArrays", GL_POINTS, 0, 6),
        js("gl.activeTexture", GL_TEXTURE0),
        js("gl.bindTexture", GL_TEXTURE_2D, "T[80]"),
        js("gl.drawArrays", GL_POINTS, 0, 6),
    }, from)) << trace(from);
    EXPECT_EQ(calls("gl.texSubImage2D", from), 0) << trace(from);
    EXPECT_EQ(calls(js("gl.bindBuffer", GL_PIXEL_UNPACK_BUFFER, "B["), from), 0) << trace(from);
    EXPECT_EQ(calls(js("gl.drawArrays", GL_POINTS, 0, 6), from), 2) << trace(from);
}

// Scenario: a program planned over buffers reads and writes no array that lives in a texture
//   Given the move pipeline, planned with its arrays in buffers
//   And arrays in buffers, and one of the same type in a texture
//   When a bind group reads the texture array, and another writes into it
//   Then both are refused, each naming the array and what the program would do with it
TEST_F(ComputeTest, AProgramOverBuffersTakesNoArrayThatLivesInATexture) {
    // Given
    glcb::Device dev;
    const Kernel k = move();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId pos = dev.createArray(vec4, 8), vel = dev.createArray(vec4, 8), next = dev.createArray(vec4, 8);
    const glcb::ArrayId inTexture = dev.createArray(vec4, 8, nullptr, Home::Texture);
    std::string read, written;
    const size_t from = g_log.size();

    // When
    const glcb::BindGroupId reads = dev.createBindGroup(pipeline, {{"pos", pos}, {"vel", inTexture}}, {{"pos", next}}, &read);
    const glcb::BindGroupId writes = dev.createBindGroup(pipeline, {{"pos", pos}, {"vel", vel}}, {{"pos", inTexture}}, &written);

    // Then
    EXPECT_EQ(reads, 0u);
    EXPECT_EQ(read, "vel is bound to an array that lives in a texture, and this program reads its arrays from buffers");
    EXPECT_EQ(writes, 0u);
    EXPECT_EQ(written, "pos is bound to an array that lives in a texture, and this program writes its arrays into buffers");
    EXPECT_EQ(calls("V[", from), 0) << trace(from);
}

// Scenario: a name bound to no array is refused
//   Given a pipeline that numbers an array, and the id an array that was refused came back with
//   When a bind group binds that id
//   Then it is refused and the reason names what was bound to nothing
TEST_F(ComputeTest, ANameBoundToNoArrayIsRefused) {
    // Given
    g_gl.maxTextureSize = 2;
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId refused = dev.createArray(u32, 5, nullptr, Home::Texture);
    std::string why;

    // When
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", refused}}, &why);

    // Then
    EXPECT_EQ(refused, 0u);
    EXPECT_EQ(group, 0u);
    EXPECT_EQ(why, "id is bound to no array");
}

// Scenario: the device takes the texture of an array that lives in one with it
//   Given a device with an array in a texture
//   When it is destroyed
//   Then the texture is deleted
TEST_F(ComputeTest, TheDeviceDeletesTheTextureOfAnArrayThatLivesInOne) {
    // Given
    {
        glcb::Device dev;
        (void)dev.createArray(vec4, 3, nullptr, Home::Texture);
        // When
    }

    // Then
    EXPECT_EQ(calls("gl.deleteTexture(T[80]);"), 1) << trace();
}

// Scenario: a bind group of a program in textures owns a framebuffer over its output
//   Given the pipeline that numbers an array in a texture, and an array of 1000 uints in one
//   When a bind group writes that array
//   Then a framebuffer is made with the array's texture as colour attachment 0, which is its one draw buffer
//   And its completeness is asked, and the canvas is bound again afterwards
//   And the group's shape block holds the fold of its own arrays: mask 1023, 1000 elements, shift 10
TEST_F(ComputeTest, AGroupOverTexturesOwnsAFramebufferOverItsOutput) {
    // Given
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId id = dev.createArray(u32, 1000, nullptr, Home::Texture);
    const size_t from = g_log.size();
    std::string why;

    // When
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", id}}, &why);

    // Then
    ASSERT_NE(group, 0u) << why;
    EXPECT_TRUE(inOrder({
        "F[60]=gl.createFramebuffer();",
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[60]"),
        js("gl.framebufferTexture2D", GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, "T[80]", 0),
        "gl.drawBuffers([" + std::to_string(GL_COLOR_ATTACHMENT0) + "]);",
        js("gl.checkFramebufferStatus", GL_FRAMEBUFFER),
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[0]"),
    }, from)) << trace(from);
    EXPECT_EQ(calls(js("gl.bufferData", GL_UNIFORM_BUFFER, "new Uint8Array([255,3,0,0,232,3,0,0,10,0,0,0,0,0,0,0])", GL_STATIC_DRAW), from), 1)
        << trace(from);
}

// Scenario: every array a program in textures writes is an attachment of the group's framebuffer
//   Given a kernel that reads one array and writes two, all in textures
//   When a bind group binds the three
//   Then the two written textures are colour attachments 0 and 1, in the program's order, and both are draw buffers
//   And the array that is read is attached nowhere
TEST_F(ComputeTest, EveryArrayWrittenIsAnAttachmentOfTheGroupsFramebuffer) {
    // Given
    glcb::Device dev;
    const Kernel k = split();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId x = dev.createArray(u32, 8, nullptr, Home::Texture);
    const glcb::ArrayId lo = dev.createArray(u32, 8, nullptr, Home::Texture);
    const glcb::ArrayId hi = dev.createArray(u32, 8, nullptr, Home::Texture);
    const size_t from = g_log.size();
    std::string why;

    // When
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {{"x", x}}, {{"hi", hi}, {"lo", lo}}, &why);

    // Then
    ASSERT_NE(group, 0u) << why;
    EXPECT_TRUE(inOrder({
        js("gl.framebufferTexture2D", GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, "T[81]", 0),
        js("gl.framebufferTexture2D", GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + 1, GL_TEXTURE_2D, "T[82]", 0),
        "gl.drawBuffers([" + std::to_string(GL_COLOR_ATTACHMENT0) + "," + std::to_string(GL_COLOR_ATTACHMENT0 + 1) + "]);",
    }, from)) << trace(from);
    EXPECT_EQ(calls("gl.framebufferTexture2D", from), 2) << trace(from);
}

// Scenario: a dispatch of a program in textures is one triangle drawn into the group's framebuffer
//   Given the pipeline that numbers an array of 1000 uints in a texture, and its bind group
//   When a dispatch of 1000 elements is submitted in a compute pass
//   Then the launch and the group's shape block are bound, with a vertex array that reads nothing
//   And the group's framebuffer is bound and the viewport is the one row the elements take
//   And three vertices are drawn as a triangle, with nothing captured and the rasterizer left on
//   And the canvas is bound again when the pass ends
TEST_F(ComputeTest, ADispatchOverTexturesIsOneTriangleIntoTheGroupsFramebuffer) {
    // Given
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId id = dev.createArray(u32, 1000, nullptr, Home::Texture);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", id}});
    ASSERT_NE(group, 0u);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(1000, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        "gl.useProgram(P[100]);",
        js("gl.bindBufferRange", GL_UNIFORM_BUFFER, glcb::kernel::kParamsSlot, "B[99]", 0, 16),
        "gl.bindVertexArray(V[50]);",
        js("gl.bindBufferRange", GL_UNIFORM_BUFFER, glcb::kernel::kShapeSlot, "B[100]", 0, 16),
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[60]"),
        "gl.viewport(0,0,1024,1);",
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[0]"),
    }, from)) << trace(from);
    EXPECT_EQ(calls("gl.drawArrays", from), 1) << trace(from);
    EXPECT_EQ(calls("gl.beginTransformFeedback", from), 0) << trace(from);
    EXPECT_EQ(calls(js("gl.enable", GL_RASTERIZER_DISCARD), from), 0) << trace(from);
    EXPECT_EQ(calls("gl.enableVertexAttribArray"), 0) << trace();
}

// Scenario: a dispatch draws only the rows its elements take
//   Given a context whose textures are 4 texels a side, and an array of 14 uints in a texture: 4 rows of 4
//   When a dispatch of 6 elements is submitted, and then one of 14
//   Then the first draws into a viewport of 2 rows and the second into one of 4
TEST_F(ComputeTest, ADispatchOverTexturesDrawsOnlyTheRowsItsElementsTake) {
    // Given
    g_gl.maxTextureSize = 4;
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId id = dev.createArray(u32, 14, nullptr, Home::Texture);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", id}});
    ASSERT_NE(group, 0u);
    glcb::CommandBuffer few(dev.caps().uboAlign), all(dev.caps().uboAlign);
    few.setComputePipeline(pipeline);
    few.setBindGroup(group);
    few.dispatch(6, 1);
    all.setComputePipeline(pipeline);
    all.setBindGroup(group);
    all.dispatch(14, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), few);
    dev.submit(compute(), all);

    // Then
    EXPECT_TRUE(inOrder({
        "gl.viewport(0,0,4,2);",
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
        "gl.viewport(0,0,4,4);",
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
    }, from)) << trace(from);
}

// Scenario: the arrays a program in textures reads are sampled on the units after its gathers
//   Given a kernel that reads pos, gathers bodies and writes pos, with every array in a texture
//   And a bind group over three such arrays, and other code that is said to have changed the bindings
//   When a dispatch is submitted
//   Then the gathered texture is bound on unit 0 and the one that is read on unit 1
//   And the shape block that is bound holds two entries: the gather's and the group's own
TEST_F(ComputeTest, InputsOfAProgramInTexturesAreSampledAfterItsGathers) {
    // Given
    glcb::Device dev;
    const Kernel k = attract();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId pos0 = dev.createArray(vec4, 8, nullptr, Home::Texture);
    const glcb::ArrayId pos1 = dev.createArray(vec4, 8, nullptr, Home::Texture);
    const glcb::ArrayId bodies = dev.createArray(vec4, 3, nullptr, Home::Texture);
    const size_t made = g_log.size();
    std::string why;
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {{"pos", pos0}}, {{"pos", pos1}}, {{"bodies", bodies}}, &why);
    ASSERT_NE(group, 0u) << why;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(8, 1);
    dev.invalidate();
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_EQ(calls(js("gl.bufferData", GL_UNIFORM_BUFFER,
                       "new Uint8Array([3,0,0,0,3,0,0,0,2,0,0,0,0,0,0,0,7,0,0,0,8,0,0,0,3,0,0,0,0,0,0,0])", GL_STATIC_DRAW), made), 1)
        << trace(made);
    EXPECT_TRUE(inOrder({
        js("gl.activeTexture", GL_TEXTURE0),
        js("gl.bindTexture", GL_TEXTURE_2D, "T[82]"),
        js("gl.bindBufferRange", GL_UNIFORM_BUFFER, glcb::kernel::kShapeSlot, "B[100]", 0, 32),
        js("gl.activeTexture", GL_TEXTURE0 + 1),
        js("gl.bindTexture", GL_TEXTURE_2D, "T[80]"),
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[60]"),
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
    }, from)) << trace(from);
    EXPECT_EQ(calls(js("gl.bindTexture", GL_TEXTURE_2D, "T[81]"), from), 0) << trace(from);
}

// Scenario: a program planned over textures reads and writes no array that lives in a buffer
//   Given the pipeline that doubles an array, planned with its arrays in textures
//   And arrays in textures, and one of the same type in a buffer
//   When a bind group reads the buffer array, and another writes into it
//   Then both are refused, each naming the array and what the program would do with it
//   And no framebuffer is made
TEST_F(ComputeTest, AProgramOverTexturesTakesNoArrayThatLivesInABuffer) {
    // Given
    glcb::Device dev;
    const Kernel k = twice();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId a = dev.createArray(u32, 8, nullptr, Home::Texture);
    const glcb::ArrayId b = dev.createArray(u32, 8, nullptr, Home::Texture);
    const glcb::ArrayId buffer = dev.createArray(u32, 8);
    std::string reads, writes;

    // When
    const glcb::BindGroupId read = dev.createBindGroup(pipeline, {{"x", buffer}}, {{"x", b}}, &reads);
    const glcb::BindGroupId written = dev.createBindGroup(pipeline, {{"x", a}}, {{"x", buffer}}, &writes);

    // Then
    EXPECT_EQ(read, 0u);
    EXPECT_EQ(written, 0u);
    EXPECT_EQ(reads, "x is bound to an array that lives in a buffer, and this program reads its arrays from textures");
    EXPECT_EQ(writes, "x is bound to an array that lives in a buffer, and this program writes its arrays into textures");
    EXPECT_EQ(calls("F["), 0) << trace();
}

// Scenario: a texture is not gathered by the dispatch that draws into it
//   Given a kernel that gathers x and writes x, planned over textures, and two arrays in textures
//   When a bind group gathers and writes the same array, and another gathers one and writes the other
//   Then the first is refused, with the advice to write to a second array and swap, and the second is made
TEST_F(ComputeTest, ATextureIsNotGatheredByTheDispatchThatDrawsIntoIt) {
    // Given
    glcb::Device dev;
    const Kernel k = reverse();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId a = dev.createArray(u32, 8, nullptr, Home::Texture);
    const glcb::ArrayId b = dev.createArray(u32, 8, nullptr, Home::Texture);
    std::string same, other;

    // When
    const glcb::BindGroupId loop = dev.createBindGroup(pipeline, {}, {{"x", a}}, {{"x", a}}, &same);
    const glcb::BindGroupId apart = dev.createBindGroup(pipeline, {}, {{"x", b}}, {{"x", a}}, &other);

    // Then
    EXPECT_EQ(loop, 0u);
    EXPECT_EQ(same, "x is written into an array the same dispatch gathers, and a texture is not drawn into and sampled at once; "
                    "write to a second array and swap");
    EXPECT_NE(apart, 0u) << other;
}

// Scenario: a program in textures runs over arrays that are folded alike
//   Given the pipeline that doubles an array, planned over textures
//   And an array of 8 uints, in one row of 8 texels, and one of 100, in a row of 128
//   When a bind group reads the first and writes the second
//   Then it is refused: element i of one is not where element i of the other is
//   And arrays of 1000 and of 1024 elements, both in a row of 1024, are taken
TEST_F(ComputeTest, AProgramInTexturesRunsOverArraysFoldedAlike) {
    // Given
    glcb::Device dev;
    const Kernel k = twice();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId small = dev.createArray(u32, 8, nullptr, Home::Texture);
    const glcb::ArrayId large = dev.createArray(u32, 100, nullptr, Home::Texture);
    const glcb::ArrayId most = dev.createArray(u32, 1000, nullptr, Home::Texture);
    const glcb::ArrayId full = dev.createArray(u32, 1024, nullptr, Home::Texture);
    std::string unlike, alike;

    // When
    const glcb::BindGroupId refused = dev.createBindGroup(pipeline, {{"x", small}}, {{"x", large}}, &unlike);
    const glcb::BindGroupId made = dev.createBindGroup(pipeline, {{"x", most}}, {{"x", full}}, &alike);

    // Then
    EXPECT_EQ(refused, 0u);
    EXPECT_EQ(unlike, "x is read from an array folded into rows of 8 texels and the program draws into rows of 128; "
                      "a program in textures runs over arrays of one row length");
    EXPECT_NE(made, 0u) << alike;
}

// Scenario: a second array written must be folded like the first
//   Given a kernel that reads one array and writes two, planned over textures
//   When a bind group writes an array of 8 elements and one of 100
//   Then it is refused, naming the array that is folded unlike the first one written
TEST_F(ComputeTest, EveryArrayWrittenIsFoldedLikeTheFirst) {
    // Given
    glcb::Device dev;
    const Kernel k = split();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId x = dev.createArray(u32, 8, nullptr, Home::Texture);
    const glcb::ArrayId lo = dev.createArray(u32, 8, nullptr, Home::Texture);
    const glcb::ArrayId hi = dev.createArray(u32, 100, nullptr, Home::Texture);
    std::string why;

    // When
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {{"x", x}}, {{"lo", lo}, {"hi", hi}}, &why);

    // Then
    EXPECT_EQ(group, 0u);
    EXPECT_EQ(why, "hi is written into an array folded into rows of 128 texels and the program draws into rows of 8; "
                   "a program in textures runs over arrays of one row length");
}

// Scenario: a framebuffer the context does not complete makes no bind group
//   Given a context that reports a framebuffer over the output as unsupported
//   When a bind group of a program in textures is asked for
//   Then there is none, and the reason carries the status
//   And the framebuffer is deleted, the canvas is bound again and nothing else was made for the group
TEST_F(ComputeTest, AFramebufferTheContextDoesNotCompleteMakesNoBindGroup) {
    // Given
    g_gl.framebufferStatus = GL_FRAMEBUFFER_UNSUPPORTED;
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId id = dev.createArray(u32, 8, nullptr, Home::Texture);
    const size_t from = g_log.size();
    std::string why;

    // When
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", id}}, &why);
    const glcb::BindGroupId silent = dev.createBindGroup(pipeline, {}, {{"id", id}});

    // Then
    EXPECT_EQ(group, 0u);
    EXPECT_EQ(silent, 0u);
    EXPECT_EQ(why, "this context does not draw into the arrays the program writes: their framebuffer is not complete (status 0x8cdd)");
    EXPECT_TRUE(inOrder({
        js("gl.checkFramebufferStatus", GL_FRAMEBUFFER),
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[0]"),
        "gl.deleteFramebuffer(F[60]);",
    }, from)) << trace(from);
    EXPECT_EQ(calls("B[", from), 0) << trace(from);
    EXPECT_EQ(calls("V[", from), 0) << trace(from);
}

// Scenario: a dispatch over textures clears the state a raster pipeline left, and the next raster pass gets its own back
//   Given a raster pipeline that culls, tests depth, blends and draws lines, drawn in a pass of 8 by 8
//   And a compute pass that dispatches a program in textures over 1000 elements
//   When the raster pass, the compute pass and the raster pass again are submitted
//   Then before the triangle of the dispatch, culling, the depth test and blending are off and polygons are filled
//   And the second raster pass sets its viewport again and turns each of them back on before it draws
TEST_F(ComputeTest, ADispatchOverTexturesClearsTheStateARasterPipelineLeft) {
    // Given
    glcb::Device dev;
    glcb::Pipeline lines;
    lines.program = 1;
    lines.cull = GL_BACK;
    lines.blend = true;
    lines.wireframe = true;
    const glcb::PipelineId draw = dev.createPipeline(lines);
    glcb::CommandBuffer scene(dev.caps().uboAlign);
    scene.setPipeline(draw);
    scene.setVertexArray(1);
    scene.draw(3);
    glcb::PassDesc pass;
    pass.width = pass.height = 8;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId id = dev.createArray(u32, 1000, nullptr, Home::Texture);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", id}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(1000, 1);
    dev.submit(pass, scene);
    const size_t dispatched = g_log.size();

    // When
    dev.submit(compute(), cb);
    const size_t drawn = g_log.size();
    dev.submit(pass, scene);

    // Then
    const std::string triangle = js("gl.drawArrays", GL_TRIANGLES, 0, 3);
    for (const std::string& off : {js("gl.disable", GL_CULL_FACE), js("gl.disable", GL_DEPTH_TEST), js("gl.disable", GL_BLEND),
                                   js("PM.polygonModeWEBGL", GL_FRONT_AND_BACK, GL_FILL_WEBGL)})
        EXPECT_TRUE(inOrder({off, triangle, js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[0]")}, dispatched)) << off << trace(dispatched);
    for (const std::string& on : {js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[0]"), std::string("gl.viewport(0,0,8,8);"),
                                  js("gl.enable", GL_CULL_FACE), js("gl.enable", GL_DEPTH_TEST), js("gl.enable", GL_BLEND),
                                  js("PM.polygonModeWEBGL", GL_FRONT_AND_BACK, GL_LINE_WEBGL), std::string("gl.useProgram(P[1]);"),
                                  std::string("gl.bindVertexArray(V[1]);")})
        EXPECT_TRUE(inOrder({on, triangle}, drawn)) << on << trace(drawn);
}

// Scenario: a second dispatch through the same group changes no state
//   Given a compute pass with two dispatches of one program in textures through one bind group
//   When it is submitted
//   Then two triangles are drawn
//   And the framebuffer, the viewport and the vertex array are bound once, and nothing is switched off twice
TEST_F(ComputeTest, ASecondDispatchThroughAGroupOverTexturesChangesNoState) {
    // Given
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId id = dev.createArray(u32, 1000, nullptr, Home::Texture);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", id}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(1000, 1);
    cb.dispatch(1000, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_EQ(calls(js("gl.drawArrays", GL_TRIANGLES, 0, 3), from), 2) << trace(from);
    EXPECT_EQ(calls(js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[60]"), from), 1) << trace(from);
    EXPECT_EQ(calls(js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[0]"), from), 1) << trace(from);
    EXPECT_EQ(calls("gl.viewport", from), 1) << trace(from);
    EXPECT_EQ(calls("gl.bindVertexArray", from), 1) << trace(from);
    const size_t first = firstIndex(js("gl.drawArrays", GL_TRIANGLES, 0, 3), from);
    EXPECT_EQ(calls("gl.disable", first), 0) << trace(first);
    EXPECT_EQ(calls("PM.polygonModeWEBGL", first), 0) << trace(first);
}

// Scenario: two groups ping-pong between two arrays in textures
//   Given the pipeline that doubles an array, and two arrays a and b in textures
//   And a group that reads a and writes b, and one that reads b and writes a
//   When a pass that dispatches through the first and then the second is submitted
//   Then the first triangle is drawn into b's framebuffer with a on unit 0
//   And the second into a's framebuffer with b on unit 0
//   And both groups draw with the one vertex array, bound once
TEST_F(ComputeTest, TwoGroupsPingPongBetweenTwoTextures) {
    // Given
    glcb::Device dev;
    const Kernel k = twice();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const uint32_t ones[4] = {1, 1, 1, 1};
    const glcb::ArrayId a = dev.createArray(u32, 4, ones, Home::Texture);
    const glcb::ArrayId b = dev.createArray(u32, 4, nullptr, Home::Texture);
    const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"x", a}}, {{"x", b}});
    const glcb::BindGroupId back = dev.createBindGroup(pipeline, {{"x", b}}, {{"x", a}});
    ASSERT_NE(there, 0u);
    ASSERT_NE(back, 0u);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(there);
    cb.dispatch(4, 1);
    cb.setBindGroup(back);
    cb.dispatch(4, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        js("gl.bindTexture", GL_TEXTURE_2D, "T[80]"),
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[60]"),
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
        js("gl.bindTexture", GL_TEXTURE_2D, "T[81]"),
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[61]"),
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[0]"),
    }, from)) << trace(from);
    EXPECT_EQ(calls("V["), 1) << trace();
    EXPECT_EQ(calls("gl.bindVertexArray", from), 1) << trace(from);
    EXPECT_EQ(calls("gl.viewport", from), 1) << trace(from);
}

// Scenario: an array in a buffer that a program in textures gathers is still copied first
//   Given a kernel that gathers x and writes x, planned over textures
//   And a bind group that gathers an array of 6 uints in a buffer and writes one in a texture
//   When a dispatch is submitted
//   Then the gathered array's buffer is copied into its texture before the triangle is drawn
TEST_F(ComputeTest, ABufferGatheredByAProgramInTexturesIsCopiedFirst) {
    // Given
    glcb::Device dev;
    const Kernel k = reverse();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const uint32_t data[6] = {1, 2, 3, 4, 5, 6};
    const glcb::ArrayId table = dev.createArray(u32, 6, data);
    const glcb::ArrayId out = dev.createArray(u32, 6, nullptr, Home::Texture);
    std::string why;
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"x", out}}, {{"x", table}}, &why);
    ASSERT_NE(group, 0u) << why;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(6, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        js("gl.bindBuffer", GL_PIXEL_UNPACK_BUFFER, "B[100]"),
        js("gl.texSubImage2D", GL_TEXTURE_2D, 0, 0, 0, 6, 1, GL_RED_INTEGER, GL_UNSIGNED_INT, 0),
        js("gl.bindBuffer", GL_PIXEL_UNPACK_BUFFER, "B[0]"),
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
    }, from)) << trace(from);
}

// Scenario: a captured dispatch after one over textures does not run under that group's framebuffer
//   Given a pass that numbers an array in a texture, then gathers that array back to front into a buffer
//   When it is submitted
//   Then the canvas is bound again between the triangle and the capture: WebGL2 refuses a draw that
//     samples a texture of the bound framebuffer, with the rasterizer on or off
//   And it is bound once: the end of the pass finds it done
TEST_F(ComputeTest, ACapturedDispatchAfterOneOverTexturesFindsTheCanvasBound) {
    // Given
    glcb::Device dev;
    const Kernel n = number(), r = reverse();
    const Program numbers{{&n}}, reverses{{&r}};
    const glcb::ComputePipelineId grid = dev.createComputePipeline(numbers, Layout{});
    const glcb::ComputePipelineId feedback = dev.createComputePipeline(reverses, buffers(reverses));
    const glcb::ArrayId inTexture = dev.createArray(u32, 8, nullptr, Home::Texture);
    const glcb::ArrayId inBuffer = dev.createArray(u32, 8);
    const glcb::BindGroupId gridGroup = dev.createBindGroup(grid, {}, {{"id", inTexture}});
    std::string why;
    const glcb::BindGroupId feedbackGroup = dev.createBindGroup(feedback, {}, {{"x", inBuffer}}, {{"x", inTexture}}, &why);
    ASSERT_NE(feedbackGroup, 0u) << why;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(grid);
    cb.setBindGroup(gridGroup);
    cb.dispatch(8, 1);
    cb.setComputePipeline(feedback);
    cb.setBindGroup(feedbackGroup);
    cb.dispatch(8, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[60]"),
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[0]"),
        js("gl.beginTransformFeedback", GL_POINTS),
        js("gl.drawArrays", GL_POINTS, 0, 8),
    }, from)) << trace(from);
    EXPECT_EQ(calls(js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[0]"), from), 1) << trace(from);
}

// Scenario: a capture the application records after a dispatch over textures starts with the canvas bound
//   Given a stream with a dispatch over textures and then a transform feedback capture of its own,
//     whose program may sample the array the dispatch drew into
//   When it is submitted in a compute pass
//   Then the canvas is bound before the capture begins
//   And a dispatch over textures after the capture binds its group's framebuffer again
TEST_F(ComputeTest, ACaptureAfterADispatchOverTexturesStartsWithTheCanvasBound) {
    // Given
    glcb::Device dev;
    glcb::Pipeline points;
    points.program = 1;
    points.topology = GL_POINTS;
    points.depthTest = false;
    const glcb::PipelineId capture = dev.createPipeline(points);
    const Kernel n = number();
    const Program numbers{{&n}};
    const glcb::ComputePipelineId grid = dev.createComputePipeline(numbers, Layout{});
    const glcb::ArrayId inTexture = dev.createArray(u32, 8, nullptr, Home::Texture);
    const glcb::BindGroupId gridGroup = dev.createBindGroup(grid, {}, {{"id", inTexture}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(grid);
    cb.setBindGroup(gridGroup);
    cb.dispatch(8, 1);
    const glcb::TfTarget out[] = {{11, 0, 0}};
    cb.beginTransformFeedback(capture, out, 1);
    cb.setVertexArray(1);
    cb.draw(4);
    cb.endTransformFeedback();
    cb.dispatch(8, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[60]"),
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[0]"),
        js("gl.beginTransformFeedback", GL_POINTS),
        js("gl.drawArrays", GL_POINTS, 0, 4),
        "gl.endTransformFeedback();",
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[60]"),
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[0]"),
    }, from)) << trace(from);
}

// Scenario: a compute pass over buffers still touches no framebuffer
//   Given a pass over textures that was submitted, and other code that is said to have changed the bindings
//   When a compute pass that dispatches a program over buffers is submitted
//   Then no framebuffer is bound and no viewport is set
TEST_F(ComputeTest, AComputePassOverBuffersStillTouchesNoFramebuffer) {
    // Given
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId grid = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId inTexture = dev.createArray(u32, 8, nullptr, Home::Texture);
    const glcb::BindGroupId gridGroup = dev.createBindGroup(grid, {}, {{"id", inTexture}});
    const glcb::ComputePipelineId feedback = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId inBuffer = dev.createArray(u32, 8);
    const glcb::BindGroupId feedbackGroup = dev.createBindGroup(feedback, {}, {{"id", inBuffer}});
    glcb::CommandBuffer textures(dev.caps().uboAlign), captured(dev.caps().uboAlign);
    textures.setComputePipeline(grid);
    textures.setBindGroup(gridGroup);
    textures.dispatch(8, 1);
    captured.setComputePipeline(feedback);
    captured.setBindGroup(feedbackGroup);
    captured.dispatch(8, 1);
    dev.submit(compute(), textures);
    dev.invalidate();
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), captured);

    // Then
    EXPECT_EQ(calls(js("gl.drawArrays", GL_POINTS, 0, 8), from), 1) << trace(from);
    EXPECT_EQ(calls("gl.bindFramebuffer", from), 0) << trace(from);
    EXPECT_EQ(calls("gl.viewport", from), 0) << trace(from);
}

// Scenario: the device deletes the framebuffers of its bind groups and its empty vertex array
//   Given a device with two bind groups of a program in textures
//   When the device is destroyed
//   Then both framebuffers are deleted, and the vertex array the groups drew with, once
TEST_F(ComputeTest, TheDeviceDeletesItsFramebuffersAndItsEmptyVertexArray) {
    // Given
    {
        glcb::Device dev;
        const Kernel k = twice();
        const Program program{{&k}};
        const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
        const glcb::ArrayId a = dev.createArray(u32, 4, nullptr, Home::Texture);
        const glcb::ArrayId b = dev.createArray(u32, 4, nullptr, Home::Texture);
        ASSERT_NE(dev.createBindGroup(pipeline, {{"x", a}}, {{"x", b}}), 0u);
        ASSERT_NE(dev.createBindGroup(pipeline, {{"x", b}}, {{"x", a}}), 0u);
        // When
    }

    // Then
    EXPECT_EQ(calls("gl.deleteFramebuffer(F[60]);"), 1) << trace();
    EXPECT_EQ(calls("gl.deleteFramebuffer(F[61]);"), 1) << trace();
    EXPECT_EQ(calls("gl.deleteVertexArray(V[50]);"), 1) << trace();
}

// Scenario: a repeat over textures takes turns through its bind groups
//   Given the pipeline that doubles an array, two arrays of 4 in textures and a group each way
//   When a repeat of 3 steps through the two groups is submitted
//   Then three triangles are drawn: into the second array's framebuffer reading the first,
//     the other way round, and the first way again
//   And each step binds a block of its own, 256 bytes after the one before
//   And the three launches are 4 elements in a row of 4, with step 0, 1 and 2
TEST_F(ComputeTest, ARepeatOverTexturesTakesTurnsThroughItsGroups) {
    // Given
    glcb::Device dev;
    const Kernel k = twice();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId a = dev.createArray(u32, 4, nullptr, Home::Texture);
    const glcb::ArrayId b = dev.createArray(u32, 4, nullptr, Home::Texture);
    const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"x", a}}, {{"x", b}});
    const glcb::BindGroupId back = dev.createBindGroup(pipeline, {{"x", b}}, {{"x", a}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.repeat(3, {there, back}, 4, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    const std::string triangle = js("gl.drawArrays", GL_TRIANGLES, 0, 3);
    EXPECT_TRUE(inOrder({
        js("gl.bindBufferRange", GL_UNIFORM_BUFFER, glcb::kernel::kParamsSlot, "B[99]", 0, 16),
        js("gl.bindTexture", GL_TEXTURE_2D, "T[80]"),
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[60]"),
        triangle,
        js("gl.bindBufferRange", GL_UNIFORM_BUFFER, glcb::kernel::kParamsSlot, "B[99]", 256, 16),
        js("gl.bindTexture", GL_TEXTURE_2D, "T[81]"),
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[61]"),
        triangle,
        js("gl.bindBufferRange", GL_UNIFORM_BUFFER, glcb::kernel::kParamsSlot, "B[99]", 512, 16),
        js("gl.bindTexture", GL_TEXTURE_2D, "T[80]"),
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[60]"),
        triangle,
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[0]"),
    }, from)) << trace(from);
    EXPECT_EQ(calls(triangle, from), 3) << trace(from);
    const std::vector<int> bytes = uploaded(from);
    EXPECT_EQ(bytes.size(), 528u);
    EXPECT_EQ(launchAt(bytes, 0), (std::vector<int>{4, 0, 4, 0}));
    EXPECT_EQ(launchAt(bytes, 256), (std::vector<int>{4, 0, 4, 1}));
    EXPECT_EQ(launchAt(bytes, 512), (std::vector<int>{4, 0, 4, 2}));
}

// Scenario: a repeat over buffers captures into its groups in turn, every step with the parameters given
//   Given the move pipeline over buffers and bind groups that carry pos from one array to the other, both ways
//   When a repeat of 2 steps through them over 2 rows of 4 elements with dt 0.5 is submitted
//   Then the first step reads through the first group's vertex array and captures into its output,
//     and the second through the second group's
//   And each step's block holds 8 elements in rows of 4, its step number and dt 0.5
TEST_F(ComputeTest, ARepeatOverBuffersCapturesIntoItsGroupsInTurn) {
    // Given
    glcb::Device dev;
    const Kernel m = move();
    const Program program{{&m}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId pos0 = dev.createArray(vec4, 8), pos1 = dev.createArray(vec4, 8), vel = dev.createArray(vec4, 8);
    const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"pos", pos0}, {"vel", vel}}, {{"pos", pos1}});
    const glcb::BindGroupId back = dev.createBindGroup(pipeline, {{"pos", pos1}, {"vel", vel}}, {{"pos", pos0}});
    const glcb::BindGroupId groups[2] = {there, back};
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.repeat(2, groups, 2, 4, 2, MoveParams{0.5f, {}});
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        js("gl.bindBufferRange", GL_UNIFORM_BUFFER, glcb::kernel::kParamsSlot, "B[99]", 0, 32),
        "gl.bindVertexArray(V[50]);",
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[101]"),
        js("gl.drawArrays", GL_POINTS, 0, 8),
        js("gl.bindBufferRange", GL_UNIFORM_BUFFER, glcb::kernel::kParamsSlot, "B[99]", 256, 32),
        "gl.bindVertexArray(V[51]);",
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[100]"),
        js("gl.drawArrays", GL_POINTS, 0, 8),
    }, from)) << trace(from);
    EXPECT_EQ(calls("gl.drawArrays", from), 2) << trace(from);
    const std::vector<int> bytes = uploaded(from);
    ASSERT_EQ(bytes.size(), 288u);
    EXPECT_EQ(launchAt(bytes, 0), (std::vector<int>{8, 0, 4, 0}));
    EXPECT_EQ(launchAt(bytes, 256), (std::vector<int>{8, 0, 4, 1}));
    for (const size_t dt : {size_t(16), size_t(272)})  // 0.5f is 0x3f000000
        EXPECT_EQ((std::vector<int>{bytes[dt], bytes[dt + 1], bytes[dt + 2], bytes[dt + 3]}), (std::vector<int>{0, 0, 0, 63})) << dt;
}

// Scenario: a repeat through one group draws into one framebuffer
//   Given the pipeline that numbers an array in a texture, and its bind group
//   When a repeat of 3 steps through that group alone is submitted
//   Then three triangles are drawn into the group's framebuffer, which is bound once
//   And after the first, a step is its own block bound and its triangle, nothing else
TEST_F(ComputeTest, ARepeatThroughOneGroupDrawsIntoOneFramebuffer) {
    // Given
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId id = dev.createArray(u32, 8, nullptr, Home::Texture);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", id}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.repeat(3, {group}, 8, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    const std::string triangle = js("gl.drawArrays", GL_TRIANGLES, 0, 3);
    EXPECT_EQ(calls(triangle, from), 3) << trace(from);
    EXPECT_EQ(calls(js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[60]"), from), 1) << trace(from);
    const std::ptrdiff_t first = firstIndex(triangle, from);
    ASSERT_GE(first, 0) << trace(from);
    const std::vector<std::string> rest(g_log.begin() + first + 1, g_log.end());
    EXPECT_EQ(rest, (std::vector<std::string>{
        js("gl.bindBufferRange", GL_UNIFORM_BUFFER, glcb::kernel::kParamsSlot, "B[99]", 256, 16),
        triangle,
        js("gl.bindBufferRange", GL_UNIFORM_BUFFER, glcb::kernel::kParamsSlot, "B[99]", 512, 16),
        triangle,
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[0]"),
    })) << trace(from);
}

// Scenario: a repeat of no steps is nothing
//   Given a stream that holds only a repeat of 0 steps
//   When it is submitted
//   Then nothing is drawn and no uniform bytes are uploaded
TEST_F(ComputeTest, ARepeatOfNoStepsIsNothing) {
    // Given
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId id = dev.createArray(u32, 8, nullptr, Home::Texture);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", id}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.repeat(0, {group}, 8, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_EQ(calls("gl.drawArrays", from), 0) << trace(from);
    EXPECT_TRUE(uploaded(from).empty()) << trace(from);
    EXPECT_EQ(calls("gl.useProgram", from), 0) << trace(from);
}

// Scenario: a repeat with a refusal among its groups runs no step at all
//   Given a group that was made and one that was refused when it was asked for
//   When a repeat through both is submitted, and one with no pipeline set
//   Then nothing is drawn: half the steps of a ping-pong would leave the arrays in neither state
TEST_F(ComputeTest, ARepeatWithARefusalAmongItsGroupsRunsNoStep) {
    // Given
    glcb::Device dev;
    const Kernel k = twice();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId a = dev.createArray(u32, 4, nullptr, Home::Texture);
    const glcb::ArrayId b = dev.createArray(u32, 4, nullptr, Home::Texture);
    const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"x", a}}, {{"x", b}});
    const glcb::BindGroupId refused = dev.createBindGroup(pipeline, {{"x", b}}, {{"x", b}});
    ASSERT_NE(there, 0u);
    ASSERT_EQ(refused, 0u);
    glcb::CommandBuffer withRefusal(dev.caps().uboAlign), withoutPipeline(dev.caps().uboAlign);
    withRefusal.setComputePipeline(pipeline);
    withRefusal.repeat(4, {there, refused}, 4, 1);
    withoutPipeline.repeat(4, {there}, 4, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), withRefusal);
    dev.submit(compute(), withoutPipeline);

    // Then
    EXPECT_EQ(calls("gl.drawArrays", from), 0) << trace(from);
    EXPECT_EQ(calls("gl.bindFramebuffer", from), 0) << trace(from);
}

// Scenario: a repeat neither uses nor changes the bind group of the stream
//   Given two groups of the pipeline that numbers an array, each over its own texture
//   When a stream sets the first, repeats one step through the second, and then dispatches
//   Then the repeat draws into the second group's framebuffer and the dispatch into the first's
TEST_F(ComputeTest, ARepeatNeitherUsesNorChangesTheBindGroupOfTheStream) {
    // Given
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId a = dev.createArray(u32, 8, nullptr, Home::Texture);
    const glcb::ArrayId b = dev.createArray(u32, 8, nullptr, Home::Texture);
    const glcb::BindGroupId first = dev.createBindGroup(pipeline, {}, {{"id", a}});
    const glcb::BindGroupId second = dev.createBindGroup(pipeline, {}, {{"id", b}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(first);
    cb.repeat(1, {second}, 8, 1);
    cb.dispatch(8, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    const std::string triangle = js("gl.drawArrays", GL_TRIANGLES, 0, 3);
    EXPECT_TRUE(inOrder({
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[61]"),
        triangle,
        js("gl.bindFramebuffer", GL_FRAMEBUFFER, "F[60]"),
        triangle,
    }, from)) << trace(from);
    EXPECT_EQ(calls(triangle, from), 2) << trace(from);
}

// The rasterizer is off for a dispatch over buffers, and stays off until
// something has to rasterize: turning it off and on around every step is two
// calls a step that change nothing between captures.
const std::string kDiscardOn = js("gl.enable", GL_RASTERIZER_DISCARD), kDiscardOff = js("gl.disable", GL_RASTERIZER_DISCARD);

// The index of the last line logged from `from` on that starts with `prefix`, or -1.
std::ptrdiff_t lastIndex(const std::string& prefix, size_t from) {
    for (size_t i = g_log.size(); i > from; --i)
        if (g_log[i - 1].compare(0, prefix.size(), prefix) == 0) return std::ptrdiff_t(i - 1);
    return -1;
}

// Scenario: the steps of a repeat over buffers share one rasterizer-off
//   Given the pipeline that doubles an array in a buffer, and bind groups both ways
//   When a repeat of 4 steps through them is submitted in a compute pass
//   Then the rasterizer is turned off once, before the first captured draw
//   And turned on once, after the last
TEST_F(ComputeTest, TheStepsOfARepeatOverBuffersShareOneRasterizerOff) {
    // Given
    glcb::Device dev;
    const Kernel k = twice();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId a = dev.createArray(u32, 8), b = dev.createArray(u32, 8);
    const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"x", a}}, {{"x", b}});
    const glcb::BindGroupId back = dev.createBindGroup(pipeline, {{"x", b}}, {{"x", a}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.repeat(4, {there, back}, 8, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_EQ(calls("gl.drawArrays", from), 4) << trace(from);
    EXPECT_EQ(calls(kDiscardOn, from), 1) << trace(from);
    EXPECT_EQ(calls(kDiscardOff, from), 1) << trace(from);
    EXPECT_LT(firstIndex(kDiscardOn, from), firstIndex("gl.drawArrays", from)) << trace(from);
    EXPECT_GT(firstIndex(kDiscardOff, from), lastIndex("gl.drawArrays", from)) << trace(from);
}

// Scenario: dispatches in a row share one rasterizer-off
//   Given the same pipeline and bind groups
//   When two dispatches, each with its bind group, are submitted in a compute pass
//   Then the rasterizer is turned off once and on once, around both captured draws
TEST_F(ComputeTest, DispatchesInARowShareOneRasterizerOff) {
    // Given
    glcb::Device dev;
    const Kernel k = twice();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId a = dev.createArray(u32, 8), b = dev.createArray(u32, 8);
    const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"x", a}}, {{"x", b}});
    const glcb::BindGroupId back = dev.createBindGroup(pipeline, {{"x", b}}, {{"x", a}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(there);
    cb.dispatch(8, 1);
    cb.setBindGroup(back);
    cb.dispatch(8, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_EQ(calls("gl.drawArrays", from), 2) << trace(from);
    EXPECT_EQ(calls(kDiscardOn, from), 1) << trace(from);
    EXPECT_EQ(calls(kDiscardOff, from), 1) << trace(from);
    EXPECT_GT(firstIndex(kDiscardOff, from), lastIndex("gl.drawArrays", from)) << trace(from);
}

// Scenario: a pass hands the rasterizer back on
//   Given a compute pass that dispatched over buffers
//   When a second compute pass with another dispatch is submitted
//   Then the first pass ended by turning the rasterizer on
//   And the second turns it off and on again itself
TEST_F(ComputeTest, APassHandsTheRasterizerBackOn) {
    // Given
    glcb::Device dev;
    const Kernel k = twice();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId a = dev.createArray(u32, 8), b = dev.createArray(u32, 8);
    const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"x", a}}, {{"x", b}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(there);
    cb.dispatch(8, 1);
    const size_t first = g_log.size();
    dev.submit(compute(), cb);
    const size_t second = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_EQ(calls(kDiscardOn, first) - calls(kDiscardOn, second), 1) << trace(first);
    EXPECT_EQ(calls(kDiscardOff, first) - calls(kDiscardOff, second), 1) << trace(first);
    EXPECT_GT(firstIndex(kDiscardOff, first), firstIndex(kDiscardOn, first)) << trace(first);
    EXPECT_LT(firstIndex(kDiscardOff, first), std::ptrdiff_t(second)) << trace(first);
    EXPECT_EQ(calls(kDiscardOn, second), 1) << trace(second);
    EXPECT_EQ(calls(kDiscardOff, second), 1) << trace(second);
    EXPECT_GT(firstIndex(kDiscardOff, second), firstIndex(kDiscardOn, second)) << trace(second);
}

// Scenario: a dispatch over textures after one over buffers rasterizes
//   Given a pipeline over buffers and a pipeline over textures, each with a bind group
//   When a dispatch over buffers, one over textures and another over buffers are submitted in a compute pass
//   Then the rasterizer is on again before the triangle is drawn
//   And off again for the second captured draw
TEST_F(ComputeTest, ADispatchOverTexturesAfterOneOverBuffersRasterizes) {
    // Given
    glcb::Device dev;
    const Kernel doubles = twice(), numbers = number();
    const Program overBuffers{{&doubles}}, overTextures{{&numbers}};
    const glcb::ComputePipelineId captured = dev.createComputePipeline(overBuffers, buffers(overBuffers));
    const glcb::ComputePipelineId drawn = dev.createComputePipeline(overTextures, Layout{});
    const glcb::ArrayId a = dev.createArray(u32, 8), b = dev.createArray(u32, 8);
    const glcb::ArrayId id = dev.createArray(u32, 8, nullptr, Home::Texture);
    const glcb::BindGroupId there = dev.createBindGroup(captured, {{"x", a}}, {{"x", b}});
    const glcb::BindGroupId grid = dev.createBindGroup(drawn, {}, {{"id", id}});
    ASSERT_NE(there, 0u);
    ASSERT_NE(grid, 0u);
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(captured);
    cb.setBindGroup(there);
    cb.dispatch(8, 1);
    cb.setComputePipeline(drawn);
    cb.setBindGroup(grid);
    cb.dispatch(8, 1);
    cb.setComputePipeline(captured);
    cb.setBindGroup(there);
    cb.dispatch(8, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        kDiscardOn,
        js("gl.drawArrays", GL_POINTS, 0, 8),
        kDiscardOff,
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
        kDiscardOn,
        js("gl.drawArrays", GL_POINTS, 0, 8),
        kDiscardOff,
    }, from)) << trace(from);
    EXPECT_EQ(calls(kDiscardOn, from), 2) << trace(from);
    EXPECT_EQ(calls(kDiscardOff, from), 2) << trace(from);
}

// Scenario: a draw after a dispatch rasterizes
//   Given a raster pass, the pipeline over buffers with its bind group, and a pipeline that draws
//   When a dispatch and then a draw of 3 vertices are submitted in that pass
//   Then the rasterizer is on again before the draw
//   And is not touched after it
TEST_F(ComputeTest, ADrawAfterADispatchRasterizes) {
    // Given
    glcb::Device dev;
    const Kernel k = twice();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId a = dev.createArray(u32, 8), b = dev.createArray(u32, 8);
    const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"x", a}}, {{"x", b}});
    glcb::Pipeline triangles;
    triangles.program = 7;
    const glcb::PipelineId draw = dev.createPipeline(triangles);
    glcb::PassDesc pass;
    pass.width = pass.height = 8;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(there);
    cb.dispatch(8, 1);
    cb.setPipeline(draw);
    cb.setVertexArray(3);
    cb.draw(3);
    const size_t from = g_log.size();

    // When
    dev.submit(pass, cb);

    // Then
    EXPECT_TRUE(inOrder({
        kDiscardOn,
        js("gl.drawArrays", GL_POINTS, 0, 8),
        kDiscardOff,
        js("gl.drawArrays", GL_TRIANGLES, 0, 3),
    }, from)) << trace(from);
    EXPECT_EQ(calls(kDiscardOn, from), 1) << trace(from);
    EXPECT_EQ(calls(kDiscardOff, from), 1) << trace(from);
}

// Scenario: an indexed draw after a dispatch rasterizes
//   Given a raster pass, the pipeline over buffers with its bind group, and a pipeline that draws
//   When a dispatch and then an indexed draw of 6 are submitted in that pass
//   Then the rasterizer is on again before the indexed draw
TEST_F(ComputeTest, AnIndexedDrawAfterADispatchRasterizes) {
    // Given
    glcb::Device dev;
    const Kernel k = twice();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId a = dev.createArray(u32, 8), b = dev.createArray(u32, 8);
    const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"x", a}}, {{"x", b}});
    glcb::Pipeline triangles;
    triangles.program = 7;
    const glcb::PipelineId draw = dev.createPipeline(triangles);
    glcb::PassDesc pass;
    pass.width = pass.height = 8;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(there);
    cb.dispatch(8, 1);
    cb.setPipeline(draw);
    cb.setVertexArray(3);
    cb.drawIndexed(6);
    const size_t from = g_log.size();

    // When
    dev.submit(pass, cb);

    // Then
    EXPECT_TRUE(inOrder({
        kDiscardOn,
        js("gl.drawArrays", GL_POINTS, 0, 8),
        kDiscardOff,
        "gl.drawElements(",
    }, from)) << trace(from);
    EXPECT_EQ(calls(kDiscardOff, from), 1) << trace(from);
}

// Scenario: a multi-draw after a dispatch rasterizes
//   Given the same pass and pipelines
//   When a dispatch and then a multi-draw of two index ranges are submitted in that pass
//   Then the rasterizer is on again before the ranges are drawn
TEST_F(ComputeTest, AMultiDrawAfterADispatchRasterizes) {
    // Given
    glcb::Device dev;
    const Kernel k = twice();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId a = dev.createArray(u32, 8), b = dev.createArray(u32, 8);
    const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"x", a}}, {{"x", b}});
    glcb::Pipeline triangles;
    triangles.program = 7;
    const glcb::PipelineId draw = dev.createPipeline(triangles);
    glcb::PassDesc pass;
    pass.width = pass.height = 8;
    const int32_t counts[] = {3, 3};
    const uint32_t firsts[] = {0, 6};
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(there);
    cb.dispatch(8, 1);
    cb.setPipeline(draw);
    cb.setVertexArray(3);
    cb.multiDrawIndexed(counts, firsts, 2);
    const size_t from = g_log.size();

    // When
    dev.submit(pass, cb);

    // Then
    EXPECT_TRUE(inOrder({
        kDiscardOn,
        js("gl.drawArrays", GL_POINTS, 0, 8),
        kDiscardOff,
        "MD.multiDrawElementsWEBGL(",
    }, from)) << trace(from);
    EXPECT_EQ(calls(kDiscardOff, from), 1) << trace(from);
}

// Scenario: a capture that discards and a dispatch share one rasterizer-off
//   Given a capture of 4 points recorded with the rasterizer off, followed by a dispatch over buffers
//   When they are submitted in a compute pass
//   Then the rasterizer is turned off once, before the capture, and on once, after the dispatch
TEST_F(ComputeTest, ADiscardingCaptureAndADispatchShareOneRasterizerOff) {
    // Given
    glcb::Device dev;
    const Kernel k = twice();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId a = dev.createArray(u32, 8), b = dev.createArray(u32, 8);
    const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"x", a}}, {{"x", b}});
    glcb::Pipeline points;
    points.program = 7;
    points.topology = GL_POINTS;
    const glcb::PipelineId integrate = dev.createPipeline(points);
    const glcb::TfTarget out[] = {{11, 0, 0}};
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.beginTransformFeedback(integrate, out, 1);
    cb.setVertexArray(3);
    cb.draw(4);
    cb.endTransformFeedback();
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(there);
    cb.dispatch(8, 1);
    const size_t from = g_log.size();

    // When
    dev.submit(compute(), cb);

    // Then
    EXPECT_TRUE(inOrder({
        kDiscardOn,
        js("gl.drawArrays", GL_POINTS, 0, 4),
        "gl.endTransformFeedback();",
        js("gl.drawArrays", GL_POINTS, 0, 8),
        kDiscardOff,
    }, from)) << trace(from);
    EXPECT_EQ(calls(kDiscardOn, from), 1) << trace(from);
    EXPECT_EQ(calls(kDiscardOff, from), 1) << trace(from);
}

// Scenario: a capture that rasterizes after a dispatch gets the rasterizer on
//   Given a raster pass with a dispatch over buffers, followed by a capture recorded to keep rasterizing
//   When they are submitted
//   Then the rasterizer is on again before the capture begins
TEST_F(ComputeTest, ACaptureThatRasterizesAfterADispatchGetsTheRasterizerOn) {
    // Given
    glcb::Device dev;
    const Kernel k = twice();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, buffers(program));
    const glcb::ArrayId a = dev.createArray(u32, 8), b = dev.createArray(u32, 8);
    const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"x", a}}, {{"x", b}});
    glcb::Pipeline points;
    points.program = 7;
    points.topology = GL_POINTS;
    const glcb::PipelineId integrate = dev.createPipeline(points);
    const glcb::TfTarget out[] = {{11, 0, 0}};
    glcb::PassDesc pass;
    pass.width = pass.height = 8;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(there);
    cb.dispatch(8, 1);
    cb.beginTransformFeedback(integrate, out, 1, /*rasterizerDiscard=*/false);
    cb.setVertexArray(3);
    cb.draw(4);
    cb.endTransformFeedback();
    const size_t from = g_log.size();

    // When
    dev.submit(pass, cb);

    // Then
    EXPECT_TRUE(inOrder({
        kDiscardOn,
        js("gl.drawArrays", GL_POINTS, 0, 8),
        kDiscardOff,
        js("gl.beginTransformFeedback", GL_POINTS),
        js("gl.drawArrays", GL_POINTS, 0, 4),
    }, from)) << trace(from);
    EXPECT_EQ(calls(kDiscardOn, from), 1) << trace(from);
    EXPECT_EQ(calls(kDiscardOff, from), 1) << trace(from);
}

#ifndef NDEBUG
class ComputeDeathTest : public ComputeTest {
protected:
    // A device with the move pipeline, three arrays of 8 elements and the
    // bind group that reads pos0 and vel and writes pos1.
    struct World {
        glcb::Device dev;
        Kernel m = move();
        glcb::ComputePipelineId pipeline = 0;
        glcb::BindGroupId group = 0;
        World() {
            const Program program{{&m}};
            pipeline = dev.createComputePipeline(program, buffers(program));
            const glcb::ArrayId pos0 = dev.createArray(vec4, 8), pos1 = dev.createArray(vec4, 8);
            const glcb::ArrayId vel = dev.createArray(vec4, 8);
            group = dev.createBindGroup(pipeline, {{"pos", pos0}, {"vel", vel}}, {{"pos", pos1}});
        }
    };
};

// Scenario: a dispatch brings one parameter struct per kernel that has parameters
//   Given the move pipeline, whose block is the launch and 16 bytes of parameters
//   When a dispatch without parameters is submitted
//   Then the contract is violated
TEST_F(ComputeDeathTest, ADispatchBringsEveryKernelsParameters) {
    // Given
    World w;
    glcb::CommandBuffer cb(w.dev.caps().uboAlign);
    cb.setComputePipeline(w.pipeline);
    cb.setBindGroup(w.group);
    cb.dispatch(8, 1);

    // When / Then
    EXPECT_DEATH(w.dev.submit(compute(), cb), "one parameter struct per kernel");
}

// Scenario: a dispatch is no larger than its smallest array
//   Given a bind group whose arrays hold 8 elements
//   When a dispatch of 9 is submitted
//   Then the contract is violated
TEST_F(ComputeDeathTest, ADispatchIsNoLargerThanItsSmallestArray) {
    // Given
    World w;
    glcb::CommandBuffer cb(w.dev.caps().uboAlign);
    cb.setComputePipeline(w.pipeline);
    cb.setBindGroup(w.group);
    cb.dispatch(9, 1, MoveParams{});

    // When / Then
    EXPECT_DEATH(w.dev.submit(compute(), cb), "no larger than its smallest array");
}

// Scenario: the smallest array of a bind group bounds a dispatch, whichever side it is on
//   Given a bind group whose input holds 4 elements and whose output holds 8, and one the other way round
//   When a dispatch of 8 is submitted through either
//   Then the contract is violated
TEST_F(ComputeDeathTest, TheSmallestArrayBoundsADispatchOnEitherSide) {
    // Given
    World w;
    const glcb::ArrayId four = w.dev.createArray(vec4, 4), eight = w.dev.createArray(vec4, 8), vel = w.dev.createArray(vec4, 8);
    const glcb::BindGroupId smallIn = w.dev.createBindGroup(w.pipeline, {{"pos", four}, {"vel", vel}}, {{"pos", eight}});
    const glcb::BindGroupId smallOut = w.dev.createBindGroup(w.pipeline, {{"pos", eight}, {"vel", vel}}, {{"pos", four}});
    for (const glcb::BindGroupId group : {smallIn, smallOut}) {
        ASSERT_NE(group, 0u);
        glcb::CommandBuffer cb(w.dev.caps().uboAlign);
        cb.setComputePipeline(w.pipeline);
        cb.setBindGroup(group);
        cb.dispatch(8, 1, MoveParams{});

        // When / Then
        EXPECT_DEATH(w.dev.submit(compute(), cb), "no larger than its smallest array");
    }
}

// Scenario: a bind group is used with the pipeline it was made for
//   Given a bind group of the move pipeline and a second pipeline
//   When a dispatch pairs the group with the second pipeline
//   Then the contract is violated
TEST_F(ComputeDeathTest, ABindGroupGoesWithItsOwnPipeline) {
    // Given
    World w;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId other = w.dev.createComputePipeline(program, buffers(program));
    glcb::CommandBuffer cb(w.dev.caps().uboAlign);
    cb.setComputePipeline(other);
    cb.setBindGroup(w.group);
    cb.dispatch(8, 1);

    // When / Then
    EXPECT_DEATH(w.dev.submit(compute(), cb), "made for another pipeline");
}

// Scenario: a dispatch is not legal inside a capture
//   Given a stream that begins transform feedback and then dispatches
//   When it is submitted
//   Then the contract is violated
TEST_F(ComputeDeathTest, ADispatchInsideACaptureIsRefused) {
    // Given
    World w;
    glcb::Pipeline points;
    points.program = 1;
    points.topology = GL_POINTS;
    const glcb::PipelineId capture = w.dev.createPipeline(points);
    glcb::CommandBuffer cb(w.dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{11, 0, 0}};
    cb.beginTransformFeedback(capture, out, 1);
    cb.setComputePipeline(w.pipeline);
    cb.setBindGroup(w.group);
    cb.dispatch(8, 1, MoveParams{});

    // When / Then
    EXPECT_DEATH(w.dev.submit(compute(), cb), "dispatch inside transform feedback");
}

// Scenario: a dispatch of a program in textures belongs in a compute pass
//   Given a bind group of a program in textures
//   When its dispatch is submitted in a raster pass, whose framebuffer it would replace
//   Then the contract is violated
TEST_F(ComputeDeathTest, ADispatchOverTexturesBelongsInAComputePass) {
    // Given
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId id = dev.createArray(u32, 8, nullptr, Home::Texture);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", id}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(8, 1);

    // When / Then
    EXPECT_DEATH(dev.submit(glcb::PassDesc{}, cb), "belongs in a compute pass");
}

// Scenario: the smallest array in a texture bounds a dispatch
//   Given a bind group that reads an array of 1000 elements and writes one of 1024, both in textures
//   When a dispatch of 1001 is submitted
//   Then the contract is violated
TEST_F(ComputeDeathTest, TheSmallestArrayInATextureBoundsADispatch) {
    // Given
    glcb::Device dev;
    const Kernel k = twice();
    const Program program{{&k}};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{});
    const glcb::ArrayId most = dev.createArray(u32, 1000, nullptr, Home::Texture);
    const glcb::ArrayId full = dev.createArray(u32, 1024, nullptr, Home::Texture);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {{"x", most}}, {{"x", full}});
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(1001, 1);

    // When / Then
    EXPECT_DEATH(dev.submit(compute(), cb), "no larger than its smallest array");
}

// Scenario: a repeat goes through at least one bind group
//   Given a stream
//   When a repeat that names no group is recorded
//   Then the contract is violated
TEST_F(ComputeDeathTest, ARepeatGoesThroughAtLeastOneBindGroup) {
    // Given
    World w;
    glcb::CommandBuffer cb(w.dev.caps().uboAlign);

    // When / Then
    EXPECT_DEATH(cb.repeat(2, nullptr, 0, 8, 1, MoveParams{0.5f, {}}), "at least one bind group");
}

// Scenario: every bind group of a repeat goes with the pipeline
//   Given the move pipeline with its group, and a second pipeline with a group of its own
//   When a repeat under the first pipeline goes through both groups
//   Then the contract is violated
TEST_F(ComputeDeathTest, EveryBindGroupOfARepeatGoesWithThePipeline) {
    // Given
    World w;
    const Kernel n = number();
    const Program numbers{{&n}};
    const glcb::ComputePipelineId other = w.dev.createComputePipeline(numbers, buffers(numbers));
    const glcb::ArrayId id = w.dev.createArray(u32, 8);
    const glcb::BindGroupId foreign = w.dev.createBindGroup(other, {}, {{"id", id}});
    glcb::CommandBuffer cb(w.dev.caps().uboAlign);
    cb.setComputePipeline(w.pipeline);
    cb.repeat(2, {w.group, foreign}, 8, 1, MoveParams{0.5f, {}});

    // When / Then
    EXPECT_DEATH(w.dev.submit(compute(), cb), "made for another pipeline");
}

// Scenario: a repeat inside a capture is refused
//   Given a stream that begins a transform feedback capture and then repeats a dispatch
//   When it is submitted
//   Then the contract is violated
TEST_F(ComputeDeathTest, ARepeatInsideACaptureIsRefused) {
    // Given
    World w;
    glcb::Pipeline points;
    points.program = 1;
    points.topology = GL_POINTS;
    const glcb::PipelineId capture = w.dev.createPipeline(points);
    glcb::CommandBuffer cb(w.dev.caps().uboAlign);
    const glcb::TfTarget out[] = {{11, 0, 0}};
    cb.beginTransformFeedback(capture, out, 1);
    cb.setComputePipeline(w.pipeline);
    cb.repeat(2, {w.group}, 8, 1, MoveParams{0.5f, {}});

    // When / Then
    EXPECT_DEATH(w.dev.submit(compute(), cb), "dispatch inside transform feedback");
}
#endif

}  // namespace
