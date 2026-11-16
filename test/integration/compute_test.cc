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
        js("gl.disable", GL_RASTERIZER_DISCARD),
        js("gl.bindBufferBase", GL_TRANSFORM_FEEDBACK_BUFFER, 0, "B[0]"),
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

    // When: the inputs are named in another order than the program reads them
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
//   Given a program whose arrays are not all in buffers
//   When a compute pipeline is asked for
//   Then there is none, the plan's reason comes back, and nothing is compiled
TEST_F(ComputeTest, AProgramThatCannotBePlannedMakesNoPipeline) {
    // Given
    glcb::Device dev;
    const Kernel k = number();
    const Program program{{&k}};
    std::string why;

    // When
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{}, &why);
    const glcb::ComputePipelineId silent = dev.createComputePipeline(program, Layout{});

    // Then
    EXPECT_EQ(pipeline, 0u);
    EXPECT_EQ(silent, 0u);
    EXPECT_EQ(why, "only arrays in buffers are planned so far");
    EXPECT_EQ(calls("gl.compileShader"), 0);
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
#endif

}  // namespace
