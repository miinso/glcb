// glcb.h — command buffer over WebGL2 / GLES 3.0. C++17, header-only.
//
// Record:  any thread, no GL calls. Commands are PODs appended to a linear
//          byte stream; uniform and buffer data are snapshotted at record time.
// Submit:  GL thread. One UBO upload per submit, then a linear replay through
//          a redundant-state filter.
//
// Built from the units in stream.h, arena.h, cached.h, ring.h, cache.h,
// readback.h and program.h.
//
// A stream must set every piece of state it draws with (pipeline, VAO,
// uniforms, textures); nothing is inherited from the stream replayed before it.
//
// Extensions used when present (support per web3dsurvey.com/webgl2, 2026-11):
//   WEBGL_multi_draw                 92%  multiDrawIndexed -> one call
//   EXT_clip_control                 93%  Device::setDepthZeroToOne (reverse-Z)
//   EXT_polygon_offset_clamp         92%  Pipeline::depthBias[2]
//   EXT_depth_clamp                  91%  Pipeline::depthClamp
//   WEBGL_polygon_mode               80%  Pipeline::wireframe
//   EXT_disjoint_timer_query_webgl2  63%  PassDesc::timer -> Device::gpuMs
//   EXT_color_buffer_float / EXT_float_blend / OES_texture_float_linear: enabled, see caps()
// Not used: WEBGL_draw_instanced_base_vertex_base_instance is still a draft
// (0.18%), so vertex layout + buffers stay coupled to the VAO.
//
// Emscripten: -sMIN_WEBGL_VERSION=2 -sMAX_WEBGL_VERSION=2
//
//   glcb::Device dev;                                  // after context creation
//   glcb::Pipeline p;
//   p.program = dev.program(desc);                     // built once per ProgramDesc, see program_desc.h
//   glcb::PipelineId cloth = dev.createPipeline(p);
//
//   glcb::CommandBuffer cb(dev.caps().uboAlign);
//   cb.updateBuffer(posVbo, 0, x.data(), bytes);       // CPU solver output
//   cb.setPipeline(cloth);
//   cb.setUniforms(0, frameBlock);
//   cb.setVertexArray(clothVao);
//   cb.drawIndexed(indexCount);
//
//   glcb::PassDesc pass; pass.width = w; pass.height = h;
//   dev.submit(pass, cb);
//   cb.reset();
//
// Transform feedback (ProgramDesc::varyings, e.g. from feedbackProgram(chain)):
//   glcb::TfTarget out[] = {{bufB}};
//   cb.beginTransformFeedback(integrate, out, 1);      // rasterizer discard on
//   cb.setVertexArray(vaoReadingBufA);
//   cb.draw(vertexCount);                              // glDrawArrays only
//   cb.endTransformFeedback();
//   glcb::PassDesc compute; compute.raster = false;    // no framebuffer touched
//   dev.submit(compute, cb);
//
// Kernels (kernel.h) run through a compute pipeline. The device owns the
// arrays; a bind group says which array is which of the program's names:
//   glcb::ArrayId pos[2] = {dev.createArray(vec4, n, initial), dev.createArray(vec4, n)};
//   glcb::ComputePipelineId step = dev.createComputePipeline(program, layout);   // 0 + reason if refused
//   glcb::BindGroupId there = dev.createBindGroup(step, {{"pos", pos[0]}}, {{"pos", pos[1]}});
//   // a fourth list names the arrays the program gathers: ..., {{"bodies", pos[0]}});
//   cb.setComputePipeline(step);
//   cb.setBindGroup(there);
//   cb.dispatch(n, 1, StepParams{dt});                 // one std140 struct per kernel with parameters
//   cb.repeat(8, {there, back}, n, 1, StepParams{dt}); // or eight of them there and back as one command; a kernel reads the step as `iter`
// With the arrays in buffers a dispatch is a captured draw of points. With
// createArray(..., kernel::Home::Texture) and a layout that says so it is a
// triangle drawn into the bind group's framebuffer, a fragment per element:
// submit it in a pass with raster = false, which then leaves the canvas bound.
//
// A sum, or a dot product, is folded on the device and stays there
// (reduce.h): its result is an array of one element for a kernel to gather.
//   glcb::Reduction dot = dev.createReduction(f32, 64, {{"r", f32}, {"z", f32}}, "load_r(i) * load_z(i)", {{"r", r}, {"z", z}});
//   cb.reduce(dot);                                    // a dispatch per stage; then gather dot.result at index 0
//
// Readback never waits for the GPU: the request copies into a staging buffer
// and leaves a fence; a later submit fetches the bytes once it has signaled.
//   cb.readBuffer(0, bufB, 0, bytes);                  // or cb.readPixels(slot, x, y, w, h)
//   ...
//   glcb::Readback r = dev.readback(0);                // r.sequence grows with each delivery
#pragma once
#include <GLES3/gl3.h>

#ifndef GLCB_WEBGL_EXT
#  ifdef __EMSCRIPTEN__
#    define GLCB_WEBGL_EXT 1
#  else
#    define GLCB_WEBGL_EXT 0
#  endif
#endif
#if GLCB_WEBGL_EXT
#  include <emscripten/html5.h>
#  include <webgl/webgl1_ext.h>
#  include <webgl/webgl2.h>
#endif

#include "arena.h"
#include "cache.h"
#include "cached.h"
#include "ext_names.h"
#include "kernel.h"
#include "program.h"
#include "program_desc.h"
#include "readback.h"
#include "reduce.h"
#include "ring.h"
#include "stream.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace glcb {

// ------------------------------------------------------------ capabilities

struct Caps {
    bool multiDraw          = false;
    bool clipControl        = false;
    bool depthClamp         = false;
    bool polygonOffsetClamp = false;
    bool polygonMode        = false;
    bool timerQuery         = false;
    bool colorBufferFloat   = false;
    bool floatBlend         = false;
    bool textureFloatLinear = false;
    uint32_t uboAlign       = 256;
    // Limits, at the minimum GLES 3.0 allows until the device has asked.
    uint32_t tfSeparate       = 4;      // GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS
    uint32_t vertexAttribs    = 16;     // GL_MAX_VERTEX_ATTRIBS
    uint32_t uniformBlockSize = 16384;  // GL_MAX_UNIFORM_BLOCK_SIZE
    uint32_t vertexTextureUnits = 16;   // GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS
    uint32_t textureSize      = 2048;   // GL_MAX_TEXTURE_SIZE
    uint32_t drawBuffers      = 4;      // the smaller of GL_MAX_DRAW_BUFFERS and GL_MAX_COLOR_ATTACHMENTS
    uint32_t textureUnits     = 16;     // GL_MAX_TEXTURE_IMAGE_UNITS: what a fragment shader samples
};

// Optional extensions reach the device through a table of entry points, so a
// native GLES backend can supply its own (angle.h has ANGLE's). A null entry
// means the feature is unavailable.
namespace ext {
constexpr GLenum kDepthClamp  = 0x864F;  // GL_DEPTH_CLAMP_EXT
constexpr GLenum kTimeElapsed = 0x88BF;  // GL_TIME_ELAPSED_EXT
constexpr GLenum kGpuDisjoint = 0x8FBB;  // GL_GPU_DISJOINT_EXT

struct Api {
    // Turns the extension on. Takes the WebGL name ("WEBGL_multi_draw", see
    // webglExtensionName); true if the extension can be used from now on.
    bool (*enable)(const char* webglName) = nullptr;
    void (*multiDrawElements)(GLenum mode, const GLsizei* counts, GLenum type, const void* const* offsets,
                              GLsizei drawCount) = nullptr;
    void (*clipControl)(bool zeroToOne) = nullptr;
    void (*polygonOffsetClamp)(float factor, float units, float clamp) = nullptr;
    void (*polygonMode)(bool line) = nullptr;
};

#if GLCB_WEBGL_EXT
// WebGL extensions have to be enabled before use, some through their own call.
inline bool enableWebGl(const char* name) {
    const EMSCRIPTEN_WEBGL_CONTEXT_HANDLE context = emscripten_webgl_get_current_context();
    const auto is = [name](Extension e) { return !std::strcmp(name, webglExtensionName(e)); };
    if (is(Extension::MultiDraw)) return emscripten_webgl_enable_WEBGL_multi_draw(context);
    if (is(Extension::ClipControl)) return emscripten_webgl_enable_EXT_clip_control(context);
    if (is(Extension::PolygonOffsetClamp)) return emscripten_webgl_enable_EXT_polygon_offset_clamp(context);
    if (is(Extension::PolygonMode)) return emscripten_webgl_enable_WEBGL_polygon_mode(context);
    return emscripten_webgl_enable_extension(context, name);
}
#endif

// Emscripten: the WebGL entry points. Elsewhere: empty, so every optional
// capability is off unless the application passes its own table.
inline Api defaultApi() {
    Api api;
#if GLCB_WEBGL_EXT
    api.enable = enableWebGl;
    api.multiDrawElements = [](GLenum mode, const GLsizei* counts, GLenum type, const void* const* offsets, GLsizei n) {
        glMultiDrawElementsWEBGL(mode, counts, type, offsets, n);
    };
    api.clipControl = [](bool zeroToOne) {
        glClipControlEXT(GL_LOWER_LEFT_EXT, zeroToOne ? GL_ZERO_TO_ONE_EXT : GL_NEGATIVE_ONE_TO_ONE_EXT);
    };
    api.polygonOffsetClamp = [](float factor, float units, float clamp) { glPolygonOffsetClampEXT(factor, units, clamp); };
    api.polygonMode = [](bool line) { glPolygonModeWEBGL(GL_FRONT_AND_BACK, line ? GL_LINE_WEBGL : GL_FILL_WEBGL); };
#endif
    return api;
}
}  // namespace ext

// Copies `size` bytes of the buffer bound to `target` into `dst`. This is the
// one place where WebGL2 and GLES 3.0 have no call in common: WebGL2 has
// getBufferSubData and cannot map for reading; GLES 3.0 can only map.
inline void readBoundBuffer(GLenum target, uint32_t size, uint8_t* dst) {
#if GLCB_WEBGL_EXT
    glGetBufferSubData(target, 0, GLsizeiptr(size), dst);
#else
    const void* src = glMapBufferRange(target, 0, GLsizeiptr(size), GL_MAP_READ_BIT);
    if (!src) {  // out of memory or lost context: never leave the previous payload in place
        std::memset(dst, 0, size);
        return;
    }
    std::memcpy(dst, src, size);
    glUnmapBuffer(target);
#endif
}

// What Device::readback returns. `data` stays valid until the next submit.
struct Readback {
    const uint8_t* data = nullptr;
    uint32_t size = 0;
    uint64_t sequence = 0;  // deliveries so far on this slot; 0 = nothing yet
};

// ---------------------------------------------------------------- pipeline

struct Pipeline {
    GLuint program    = 0;
    GLenum topology   = GL_TRIANGLES;
    GLenum cull       = GL_NONE;  // GL_NONE | GL_BACK | GL_FRONT
    bool   depthTest  = true;
    bool   depthWrite = true;
    GLenum depthFunc  = GL_LESS;
    bool   blend      = false;
    std::array<GLenum, 4> blendFunc = {{GL_ONE, GL_ZERO, GL_ONE, GL_ZERO}};  // srcRGB dstRGB srcA dstA
    bool   wireframe  = false;          // ignored without WEBGL_polygon_mode
    bool   depthClamp = false;          // ignored without EXT_depth_clamp
    std::array<float, 3> depthBias = {{0, 0, 0}};  // factor, units, clamp (clamp needs EXT_polygon_offset_clamp)
};

// Index into the Device's pipeline table. Stable, 4 bytes, safe to keep in an
// ECS component while the component storage moves around.
using PipelineId = uint32_t;

// Indices into the Device's compute tables. 0 is "none": what a refused
// creation returns, and a dispatch through it does nothing.
using ArrayId = uint32_t;
using ComputePipelineId = uint32_t;
using BindGroupId = uint32_t;

// Which array stands for one of a program's names (kernel::Plan::arrays).
struct Bind {
    const char* name;
    ArrayId array;
};

// A sum over an array that the device folds on its own: what
// Device::createReduction made and CommandBuffer::reduce records. The stages
// run in order, each a dispatch over `count` elements that folds a window of
// the stage before into every one of them, and `result` is the array of one
// element the last stage writes: a scalar for a later kernel to gather, with
// nothing read back. A refused reduction has no stages and no result.
struct Reduction {
    struct Stage {
        ComputePipelineId pipeline = 0;
        BindGroupId group = 0;
        uint32_t count = 0;
    };
    std::vector<Stage> stages;
    ArrayId result = 0;
};

// ---------------------------------------------------------------- commands

struct PassDesc {
    // false: compute only. No framebuffer is touched, unless a dispatch over
    // textures draws into its own; the pass then ends with the canvas bound.
    bool    raster = true;
    GLuint  fbo = 0;
    int32_t width = 0, height = 0;
    bool    clearColor = true, clearDepth = true;
    float   color[4] = {0, 0, 0, 1};
    float   depth = 1.0f;
    bool    discardDepth = true;   // invalidate depth at pass end
    int32_t timer = -1;            // GPU timer slot, read back with Device::gpuMs
};

struct TfTarget {
    GLuint   buffer = 0;
    uint32_t offset = 0, size = 0;  // size 0 = whole buffer
};
constexpr uint32_t kMaxTfTargets = 4;  // GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS minimum

enum class Op : uint32_t {
    SetPipeline, SetViewport, SetVertexArray, BindUniforms, BindTexture,
    Draw, DrawIndexed, MultiDrawIndexed, UpdateBuffer, BeginTF, EndTF,
    ReadBuffer, ReadPixels,
    SetComputePipeline, SetBindGroup, Dispatch, Repeat,
};

namespace cmd {
struct SetPipeline      { PipelineId id; };
struct SetViewport      { int32_t x, y, w, h; };
struct SetVertexArray   { GLuint vao; GLenum indexType; };
struct BindUniforms     { uint32_t slot; GLuint buffer; uint32_t offset, size; };  // buffer 0 = frame UBO
struct BindTexture      { uint32_t unit; GLenum target; GLuint tex, sampler; };
struct Draw             { int32_t first, count, instances; };
struct DrawIndexed      { int32_t count; uint32_t firstIndex; int32_t instances; };
struct MultiDrawIndexed { uint32_t drawCount; };  // + int32 counts[n] + uint32 firstIndices[n]
struct UpdateBuffer     { GLuint buffer; uint32_t offset, size; };  // + bytes[size]
struct BeginTF          { PipelineId pipeline = 0; uint32_t count = 0, discard = 0; TfTarget targets[kMaxTfTargets]; };
struct EndTF            { uint32_t unused; };
struct ReadBuffer       { uint32_t slot; GLuint buffer; uint32_t offset, size; };
struct ReadPixels       { uint32_t slot; int32_t x, y, w, h; };
struct SetComputePipeline { ComputePipelineId id; };
struct SetBindGroup     { BindGroupId id; };
struct Dispatch         { uint32_t count, offset, size; };  // glcb_Params at offset in the frame UBO
struct Repeat           { uint32_t count, offset, size, stride, steps, groups; };  // step s: glcb_Params at offset + s * stride; + BindGroupId ids[groups]
}  // namespace cmd

// Bytes per index for a GL index type.
constexpr uint32_t indexStride(GLenum indexType) {
    if (indexType == GL_UNSIGNED_INT) return 4;
    if (indexType == GL_UNSIGNED_SHORT) return 2;
    return 1;
}

// glDrawElements takes the position in the bound index buffer as a byte
// offset passed in a pointer parameter.
inline const void* indexOffset(uint32_t firstIndex, GLenum indexType) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast,performance-no-int-to-ptr): the GL API's own convention
    return reinterpret_cast<const void*>(uintptr_t(firstIndex) * indexStride(indexType));
}

// ---------------------------------------------------------------- recorder

class CommandBuffer {
public:
    explicit CommandBuffer(uint32_t uboAlign) : uniforms_(uboAlign) {}

    void reset() { cmds_.clear(); uniforms_.clear(); }  // keeps capacity
    [[nodiscard]] bool empty() const { return cmds_.empty(); }

    void setPipeline(PipelineId id) { push(Op::SetPipeline, cmd::SetPipeline{id}); }
    void setViewport(int32_t x, int32_t y, int32_t w, int32_t h) {
        push(Op::SetViewport, cmd::SetViewport{x, y, w, h});
    }
    void setVertexArray(GLuint vao, GLenum indexType = GL_UNSIGNED_INT) {
        push(Op::SetVertexArray, cmd::SetVertexArray{vao, indexType});
    }

    // Per-draw uniforms: snapshot now, upload once at submit. `size` must cover
    // the shader's std140 block size or WebGL2 raises INVALID_OPERATION on draw.
    void setUniforms(uint32_t slot, const void* data, uint32_t size) {
        push(Op::BindUniforms, cmd::BindUniforms{slot, 0, uniforms_.put(data, size), size});
    }
    template <class T>
    void setUniforms(uint32_t slot, const T& block) {
        static_assert(std::is_trivially_copyable<T>::value, "uniform block must be POD");
        setUniforms(slot, &block, uint32_t(sizeof(T)));
    }
    // Long-lived UBO owned by the caller.
    void setUniformBuffer(uint32_t slot, GLuint buffer, uint32_t offset, uint32_t size) {
        assert(buffer != 0);
        push(Op::BindUniforms, cmd::BindUniforms{slot, buffer, offset, size});
    }
    void setTexture(uint32_t unit, GLenum target, GLuint tex, GLuint sampler = 0) {
        push(Op::BindTexture, cmd::BindTexture{unit, target, tex, sampler});
    }

    void draw(int32_t count, int32_t first = 0, int32_t instances = 1) {
        push(Op::Draw, cmd::Draw{first, count, instances});
    }
    void drawIndexed(int32_t count, uint32_t firstIndex = 0, int32_t instances = 1) {
        push(Op::DrawIndexed, cmd::DrawIndexed{count, firstIndex, instances});
    }
    // n sub-ranges of the bound index buffer; one GL call with WEBGL_multi_draw.
    void multiDrawIndexed(const int32_t* counts, const uint32_t* firstIndices, uint32_t n) {
        const size_t at = cmds_.open(uint32_t(Op::MultiDrawIndexed), cmd::MultiDrawIndexed{n});
        cmds_.blob(counts, n * sizeof(int32_t));
        cmds_.blob(firstIndices, n * sizeof(uint32_t));
        cmds_.close(at);
    }

    // glBufferSubData with the bytes copied into the stream (vertex or index buffers).
    void updateBuffer(GLuint buffer, uint32_t offset, const void* data, uint32_t size) {
        const size_t at = cmds_.open(uint32_t(Op::UpdateBuffer), cmd::UpdateBuffer{buffer, offset, size});
        cmds_.blob(data, size);
        cmds_.close(at);
    }

    // Draws until endTransformFeedback capture vertex shader outputs into
    // `targets`. The pipeline is fixed for the scope (GL forbids a program
    // switch) and its topology must be GL_POINTS, GL_LINES or GL_TRIANGLES.
    // Only draw() is legal inside; indexed draws are an ES 3.0 error.
    // WebGL2 also rejects the draw if a target is bound anywhere else,
    // including as an attribute source of the bound VAO: ping-pong two buffers.
    void beginTransformFeedback(PipelineId pipeline, const TfTarget* targets, uint32_t n,
                                bool rasterizerDiscard = true) {
        assert(n >= 1 && n <= kMaxTfTargets);
        cmd::BeginTF c{};
        c.pipeline = pipeline;
        c.count = n;
        c.discard = rasterizerDiscard;
        for (uint32_t i = 0; i < n; ++i) c.targets[i] = targets[i];
        push(Op::BeginTF, c);
    }
    void endTransformFeedback() { push(Op::EndTF, cmd::EndTF{0}); }

    // Asks for bytes of a GL buffer (a feedback target after its capture, for
    // instance). They show up in Device::readback(slot) a few submits later.
    // A slot holds four requests in flight; further ones are dropped. Not
    // legal inside transform feedback. Under WebGL2 the source must not be an
    // index buffer (it cannot be copied into a buffer of the other kind).
    void readBuffer(uint32_t slot, GLuint buffer, uint32_t offset, uint32_t size) {
        push(Op::ReadBuffer, cmd::ReadBuffer{slot, buffer, offset, size});
    }
    // The same for a block of the pass's framebuffer, as tightly packed RGBA8
    // rows, bottom row first. Raster passes only.
    void readPixels(uint32_t slot, int32_t x, int32_t y, int32_t w, int32_t h) {
        push(Op::ReadPixels, cmd::ReadPixels{slot, x, y, w, h});
    }

    // The pipeline and the bind group the dispatches that follow run with.
    // Either may come first; nothing is bound until a dispatch.
    void setComputePipeline(ComputePipelineId id) { push(Op::SetComputePipeline, cmd::SetComputePipeline{id}); }
    void setBindGroup(BindGroupId id) { push(Op::SetBindGroup, cmd::SetBindGroup{id}); }
    // Runs the stages of a reduction, a dispatch each, and leaves the last
    // stage's pipeline and bind group set. Its result is then the sum of the
    // terms as they are when the commands run.
    void reduce(const Reduction& r) {
        for (const Reduction::Stage& stage : r.stages) {
            setComputePipeline(stage.pipeline);
            setBindGroup(stage.group);
            dispatch(stage.count, 1);
        }
    }
    // Runs the pipeline's kernels over x * y elements, gid counting along the
    // rows of x. `params` are the parameter structs of the kernels that have
    // parameters, in the program's order, each laid out as std140 does.
    template <class... P>
    void dispatch(uint32_t x, uint32_t y, const P&... params) {
        static_assert((std::is_trivially_copyable<P>::value && ...), "kernel parameters must be POD");
        kernel::Launch launch;
        launch.count = int32_t(x * y);
        launch.width = int32_t(x);
        kernel::beginBlock(block_, launch);
        (kernel::appendParams(block_, &params, uint32_t(sizeof(P))), ...);
        const uint32_t size = uint32_t(block_.size());
        push(Op::Dispatch, cmd::Dispatch{x * y, uniforms_.put(block_.data(), size), size});
    }
    // `steps` dispatches as one command. Step s runs through groups[s % n]
    // and its kernels see s as `iter`; every step runs over the same x * y
    // elements with the same parameters. With two groups that carry an array
    // there and back this is a ping-pong, and after an odd number of steps
    // the result is where the first group writes. The bind group set with
    // setBindGroup is neither used nor changed. If one of the groups was
    // refused, no step runs.
    template <class... P>
    void repeat(uint32_t steps, const BindGroupId* groups, uint32_t n, uint32_t x, uint32_t y, const P&... params) {
        static_assert((std::is_trivially_copyable<P>::value && ...), "kernel parameters must be POD");
        assert(n >= 1 && "a repeat goes through at least one bind group");
        if (steps == 0) return;
        kernel::Launch launch;
        launch.count = int32_t(x * y);
        launch.width = int32_t(x);
        kernel::beginBlock(block_, launch);
        (kernel::appendParams(block_, &params, uint32_t(sizeof(P))), ...);
        const uint32_t size = uint32_t(block_.size());
        // A block per step, one after the other in the arena: they differ in
        // the step number and lie a constant stride apart.
        const uint32_t first = uniforms_.put(block_.data(), size);
        uint32_t second = first;
        for (uint32_t s = 1; s < steps; ++s) {
            launch.iter = int32_t(s);
            std::memcpy(block_.data(), &launch, sizeof launch);
            const uint32_t at = uniforms_.put(block_.data(), size);
            if (s == 1) second = at;
        }
        const size_t at = cmds_.open(uint32_t(Op::Repeat), cmd::Repeat{x * y, first, size, second - first, steps, n});
        cmds_.blob(groups, n * sizeof(BindGroupId));
        cmds_.close(at);
    }
    template <class... P>
    void repeat(uint32_t steps, std::initializer_list<BindGroupId> groups, uint32_t x, uint32_t y, const P&... params) {
        repeat(steps, groups.begin(), uint32_t(groups.size()), x, y, params...);
    }

private:
    friend class Device;

    template <class T>
    void push(Op op, const T& c) { cmds_.push(uint32_t(op), c); }

    Stream cmds_;
    UniformArena uniforms_;  // offsets are relative to this arena until submit
    std::vector<uint8_t> block_;  // the dispatch being recorded
};

// ---------------------------------------------------------------- executor

class Device {
public:
    static constexpr uint32_t kUnits = 16, kSlots = 8, kTimers = 8, kReadbacks = 16;

    // `api` supplies the optional extensions; the default is WebGL's under
    // Emscripten and none elsewhere.
    // LCOV_EXCL_BR_LINE in the constructor and destructor: the only branches
    // on those five lines are compiler-generated, taken when an exception
    // unwinds past them and the member arrays (readback slots) are destroyed.
    // `textureSide` holds the device to textures of that many texels a side
    // where the context allows more (0: the context's own). The rows of a
    // large array, and with them the order of a large sum, follow that side
    // (kernel::fold), so a device held to 8192 lays an array out as every
    // context of 8192 does.
    explicit Device(const ext::Api& api = ext::defaultApi(), uint32_t textureSide = 0)  // LCOV_EXCL_BR_LINE: unwinding only
        : ext_(api) {  // LCOV_EXCL_BR_LINE: unwinding only
        GLint a = 256;
        glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &a);
        caps_.uboAlign           = uint32_t(a);
        glGetIntegerv(GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS, &a);
        caps_.tfSeparate         = uint32_t(a);
        glGetIntegerv(GL_MAX_VERTEX_ATTRIBS, &a);
        caps_.vertexAttribs      = uint32_t(a);
        glGetIntegerv(GL_MAX_UNIFORM_BLOCK_SIZE, &a);
        caps_.uniformBlockSize   = uint32_t(a);
        glGetIntegerv(GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS, &a);
        caps_.vertexTextureUnits = uint32_t(a);
        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &a);
        caps_.textureSize        = textureSide == 0 ? uint32_t(a) : std::min(uint32_t(a), textureSide);
        GLint attachments = 4;
        glGetIntegerv(GL_MAX_DRAW_BUFFERS, &a);
        glGetIntegerv(GL_MAX_COLOR_ATTACHMENTS, &attachments);
        caps_.drawBuffers        = uint32_t(std::min(a, attachments));
        glGetIntegerv(GL_MAX_TEXTURE_IMAGE_UNITS, &a);
        caps_.textureUnits       = uint32_t(a);
        // A capability that works through an entry point also needs that entry point.
        caps_.multiDraw          = enable(Extension::MultiDraw) && ext_.multiDrawElements;
        caps_.clipControl        = enable(Extension::ClipControl) && ext_.clipControl;
        caps_.polygonOffsetClamp = enable(Extension::PolygonOffsetClamp) && ext_.polygonOffsetClamp;
        caps_.polygonMode        = enable(Extension::PolygonMode) && ext_.polygonMode;
        caps_.depthClamp         = enable(Extension::DepthClamp);
        caps_.timerQuery         = enable(Extension::TimerQuery);
        caps_.colorBufferFloat   = enable(Extension::ColorBufferFloat);
        caps_.floatBlend         = enable(Extension::FloatBlend);
        caps_.textureFloatLinear = enable(Extension::TextureFloatLinear);
        glGenBuffers(1, &frameUbo_);
        invalidate();
    }  // LCOV_EXCL_BR_LINE: unwinding only
    ~Device() {
        glDeleteBuffers(1, &frameUbo_);
        for (Timer& t : timers_) glDeleteQueries(kRing, t.q);
        for (ReadSlot& r : readbacks_) {
            glDeleteBuffers(kRing, r.staging);
            for (GLsync sync : r.sync)
                if (sync) glDeleteSync(sync);
        }
        for (size_t i = 1; i < arrays_.size(); ++i) {
            glDeleteBuffers(1, &arrays_[i].buffer);  // 0, which is ignored, for an array that lives in a texture
            if (arrays_[i].texture) glDeleteTextures(1, &arrays_[i].texture);
        }
        for (size_t i = 1; i < bindGroups_.size(); ++i) {
            const BindGroup& g = bindGroups_[i];
            if (g.fbo) glDeleteFramebuffers(1, &g.fbo);
            else       glDeleteVertexArrays(1, &g.vao);
            glDeleteBuffers(1, &g.shape);  // 0, which is ignored, for a group that gathers nothing
        }
        glDeleteVertexArrays(1, &emptyVao_);  // 0, which is ignored, for a device without a group over textures
        programs_.forEach([](GLuint p) { glDeleteProgram(p); });  // LCOV_EXCL_BR_LINE: unwinding only
    }  // LCOV_EXCL_BR_LINE: unwinding only
    // Sole owner of its GL objects: neither copied nor moved.
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&&) = delete;
    Device& operator=(Device&&) = delete;

    const Caps& caps() const { return caps_; }

    // What kernel::plan() may count on in this context. A capture command
    // carries kMaxTfTargets targets, a bind group names as many arrays to
    // write, and the device tracks kUnits texture units, whatever the context
    // could take.
    kernel::Profile profile() const {
        kernel::Profile p;
        p.captures = std::min(caps_.tfSeparate, kMaxTfTargets);
        p.attributes = caps_.vertexAttribs;
        p.blockBytes = caps_.uniformBlockSize;
        p.vertexUnits = std::min(caps_.vertexTextureUnits, kUnits);
        p.drawBuffers = std::min(caps_.drawBuffers, kMaxTfTargets);
        p.fragmentUnits = std::min(caps_.textureUnits, kUnits);
        p.floatTargets = caps_.colorBufferFloat;
        return p;
    }

    // The GL program for a description, built on first use and owned by the
    // device. Returns 0 if the build fails; a failure is not cached.
    GLuint program(const ProgramDesc& desc, std::string* error = nullptr) {
        return programs_.getOrCreate(key(desc), [&] {
            if (!desc.samplers.empty()) s_.program.reset();  // the build leaves the new program current
            return buildProgram(desc, error);
        });
    }

    [[nodiscard]] PipelineId createPipeline(const Pipeline& p) {
        pipelines_.push_back(p);
        return PipelineId(pipelines_.size() - 1);
    }

    // `count` elements of `type` that the device owns. `data` (4 bytes per
    // lane, tightly packed) fills them; without data the contents are zeros
    // under WebGL2 and undefined on native GLES until a dispatch writes them.
    //
    // Home::Buffer, the default, keeps them tightly packed in a buffer.
    // Home::Texture keeps them in a texture folded into rows (kernel::fold),
    // a texel per element; a three-lane type takes four-lane texels. Returns
    // 0, with the reason in `why`, for an array that fits no texture of this
    // context. Such an array is gathered as it is, with no copy.
    [[nodiscard]] ArrayId createArray(kernel::Type type, uint32_t count, const void* data = nullptr,
                                      kernel::Home home = kernel::Home::Buffer, std::string* why = nullptr) {
        Array a;
        a.type = type;
        a.count = count;
        a.home = home;
        a.fold = kernel::fold(count, caps_.textureSize);
        if (home == kernel::Home::Texture) {
            if (a.fold.width == 0) {
                if (why)
                    *why = "an array of " + std::to_string(count) +
                           " elements does not fit a texture of this context, which holds " +
                           std::to_string(uint64_t(caps_.textureSize) * caps_.textureSize);
                return 0;
            }
            createTexture(a);
            if (data) {
                const Texel t = texel(a);
                const std::vector<uint32_t> texels = kernel::texels(data, type, count, a.fold);
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, GLsizei(a.fold.width), GLsizei(a.fold.rows), t.format, t.type,
                                texels.data());
            }
            arrays_.push_back(a);
            return ArrayId(arrays_.size() - 1);
        }
        glGenBuffers(1, &a.buffer);
        // What a WebGL2 buffer is bound as first decides what it may hold:
        // vertex data here, so it can never become an index buffer.
        glBindBuffer(GL_ARRAY_BUFFER, a.buffer);
        glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(count) * 4 * type.lanes, data, GL_DYNAMIC_COPY);
        glBindBuffer(GL_ARRAY_BUFFER, 0);  // a capture target may be bound nowhere else
        s_.arrayBuffer.set(0);
        arrays_.push_back(a);
        return ArrayId(arrays_.size() - 1);
    }
    // The array's GL buffer, to draw from as a vertex buffer or to read back
    // with CommandBuffer::readBuffer, and its size in bytes. 0 for an array
    // that lives in a texture.
    GLuint buffer(ArrayId id) const { return arrays_[id].buffer; }
    // Where the array lives, and its texture: the array itself if it lives in
    // one, else the copy a gather reads, which is 0 until a bind group gathers it.
    kernel::Home home(ArrayId id) const { return arrays_[id].home; }
    GLuint texture(ArrayId id) const { return arrays_[id].texture; }
    uint32_t bytes(ArrayId id) const { return arrays_[id].count * 4u * arrays_[id].type.lanes; }
    // Tells the device that other code wrote the array's buffer. A dispatch
    // that gathers the array copies it into its texture again; what the
    // device's own dispatches write it knows.
    void wrote(ArrayId id) { arrays_[id].written = ++clock_; }
    // How many times a dispatch has copied a gathered array's buffer into its
    // texture since the device was made. A program that gathers an array in a
    // buffer after every write to it pays one a step, which on some drivers is
    // several times the step (docs/benchmarks.md has the numbers): a count that grows with
    // the steps says that array belongs in a texture (Home::Texture).
    uint64_t gatherCopies() const { return gatherCopies_; }
    // How many dispatches the device has drawn since it was made: one a
    // dispatch command, one a step of a repeat, one a stage of a reduction.
    // A draw has a cost of its own whatever it runs over, so on small arrays
    // this count is what a program's time follows.
    uint64_t dispatches() const { return dispatches_; }

    // Plans the program for this context and builds it. Returns 0, with the
    // reason in `why`, when the program cannot be planned (kernel::plan) or
    // does not compile and link. The layout decides how it runs: over arrays
    // in buffers as a captured draw of points, over arrays in textures as a
    // triangle drawn into a framebuffer (kernel::Backend).
    [[nodiscard]] ComputePipelineId createComputePipeline(const kernel::Program& program, const kernel::Layout& layout,
                                                          std::string* why = nullptr) {
        kernel::Plan plan = kernel::plan(program, layout, profile());
        if (plan.backend == kernel::Backend::None) {
            if (why) *why = plan.why;
            return 0;
        }
        const GLuint built = this->program(plan.desc, why);
        if (!built) return 0;
        ComputePipeline made;
        made.program = built;
        made.grid = plan.backend == kernel::Backend::Grid;
        made.arrays = std::move(plan.arrays);
        made.gathers = std::move(plan.gathers);
        made.blockBytes = plan.blockBytes;
        computePipelines_.push_back(std::move(made));
        return ComputePipelineId(computePipelines_.size() - 1);
    }

    // Binds arrays to the names the pipeline's program reads (`in`), writes
    // (`out`) and gathers (`gather`), in any order. Returns 0, with the reason
    // in `why`, unless every name has an array of its type, the arrays read
    // and written live where the program was planned to have them, no array is
    // both read and written, and every gathered array fits a texture.
    //
    // A gathered array is read from a texture: its own if it lives in one,
    // else one the device keeps for it, into which a dispatch first copies the
    // array's buffer if the array was written since the last copy. So a
    // program over buffers may gather and write the same array, and then
    // gathers it as it was.
    //
    // For a program over textures the group owns a framebuffer with the
    // arrays it writes as colour attachments. Those arrays and the ones it
    // reads are folded alike (kernel::fold: of about the same size), and none
    // is one the group gathers: a texture is not drawn into and sampled at once.
    [[nodiscard]] BindGroupId createBindGroup(ComputePipelineId pipeline, const std::vector<Bind>& in,
                                              const std::vector<Bind>& out, const std::vector<Bind>& gather,
                                              std::string* why = nullptr) {
        std::vector<ArrayId> ins, outs, gathers;
        BindGroup g;
        g.pipeline = pipeline;
        std::string reason = pipeline ? resolve(computePipelines_[pipeline], in, out, gather, ins, outs, gathers)
                                      : "the pipeline was refused";
        const bool grid = computePipelines_[pipeline].grid;
        if (reason.empty() && grid) reason = createFramebuffer(g, outs);
        if (!reason.empty()) {
            if (why) *why = reason;
            return 0;
        }

        g.outs = uint32_t(outs.size());
        for (size_t j = 0; j < outs.size(); ++j) {
            g.out[j] = outs[j];
            g.count = std::min(g.count, arrays_[outs[j]].count);
        }
        for (const ArrayId id : ins) g.count = std::min(g.count, arrays_[id].count);
        g.gathers = uint32_t(gathers.size());
        std::vector<kernel::Shape> shapes;
        for (size_t u = 0; u < gathers.size(); ++u) {
            Array& a = arrays_[gathers[u]];
            g.unit[u] = gathers[u];
            shapes.push_back(kernel::shape(a.fold, a.count));
            if (a.texture == 0) createTexture(a);
        }
        if (grid) {  // its inputs are sampled like gathers, at the texel being drawn
            g.ins = uint32_t(ins.size());
            std::copy(ins.begin(), ins.end(), g.unit + gathers.size());
            g.fold = arrays_[outs[0]].fold;
            shapes.push_back(kernel::shape(g.fold, g.count));
        }
        if (!shapes.empty()) {
            glGenBuffers(1, &g.shape);
            glBindBuffer(GL_UNIFORM_BUFFER, g.shape);
            glBufferData(GL_UNIFORM_BUFFER, GLsizeiptr(shapes.size() * sizeof(kernel::Shape)), shapes.data(), GL_STATIC_DRAW);
        }
        g.shapes = uint32_t(shapes.size());
        if (grid) {
            if (!emptyVao_) glGenVertexArrays(1, &emptyVao_);  // every element comes from gl_VertexID and gl_FragCoord
            g.vao = emptyVao_;
        } else {
            createVertexArray(g, ins);
        }
        bindGroups_.push_back(g);
        return BindGroupId(bindGroups_.size() - 1);
    }
    [[nodiscard]] BindGroupId createBindGroup(ComputePipelineId pipeline, const std::vector<Bind>& in,
                                              const std::vector<Bind>& out, std::string* why = nullptr) {
        return createBindGroup(pipeline, in, out, std::vector<Bind>{}, why);
    }

    // A sum the device folds on its own, of `term` over the elements of the
    // first array `gather` names. `term` is a GLSL expression of `type` for
    // element `i`, which loads from the arrays `gather` names as a kernel's
    // body does (load_x(i)), and `from` binds those names: load_x(i) sums x,
    // load_x(i) * load_y(i) is a dot product.
    //
    // The device makes the stages of reduce::plan for this context's
    // textures, each with an array in a texture and a bind group: the first
    // folds `window` terms into every element it writes, a later one `window`
    // elements of the stage before. A stage's windows are blocks of the
    // texture it sums while that has rows enough, runs of the index after
    // (glcb/reduce.h), so a large sum is three programs: blocks of terms,
    // blocks of sums, runs of sums. CommandBuffer::reduce records the stages.
    // The sum is the one reduce::folded gives for caps().textureSize: the
    // same terms, added in the same order.
    //
    // Refused, with the reason in `why`, unless every name is bound to an
    // array of its type that fits a texture, and the stages can be planned,
    // built and drawn into on this context: a sum of floats takes
    // EXT_color_buffer_float.
    [[nodiscard]] Reduction createReduction(kernel::Type type, uint32_t window, const std::vector<kernel::Var>& gather,
                                            const std::string& term, const std::vector<Bind>& from,
                                            std::string* why = nullptr) {
        assert(!gather.empty() && "a reduction gathers the array its terms come from");
        kernel::Layout textures;
        textures.out = {kernel::Home::Texture};
        std::vector<ArrayId> terms;
        std::string reason = resolve(gather, from, "gathers", terms);
        if (reason.empty()) reason = unheld(gather, terms);
        std::vector<reduce::Windows> plan;
        if (reason.empty()) plan = reduce::plan(arrays_[terms[0]].count, window, caps_.textureSize);

        Reduction made;
        ComputePipelineId pipeline = 0;
        for (size_t s = 0; s < plan.size(); ++s) {
            if (s < 2 || plan[s].side != plan[s - 1].side) {  // else the stage before's program sums this one too
                const kernel::Kernel stage = s == 0 ? reduce::stage("terms", type, gather, term, window, plan[s])
                                                    : reduce::sumStage("parts", type, window, plan[s]);
                pipeline = createComputePipeline(kernel::Program{{&stage}}, textures, &reason);
            }
            if (!pipeline) break;
            const ArrayId sum = createArray(type, plan[s].count, nullptr, kernel::Home::Texture);
            const std::vector<Bind> part{{"part", made.result}};
            const BindGroupId group = createBindGroup(pipeline, {}, {{"sum", sum}}, s == 0 ? from : part, &reason);
            if (!group) break;
            made.stages.push_back({pipeline, group, plan[s].count});
            made.result = sum;
        }
        if (!plan.empty() && made.stages.size() == plan.size()) return made;
        if (why) *why = reason;
        return {};
    }

    // Clip-space depth in [0,1] instead of [-1,1]: what reverse-Z needs.
    // Returns false (and changes nothing) without EXT_clip_control.
    bool setDepthZeroToOne(bool on) {
        if (caps_.clipControl) ext_.clipControl(on);
        return caps_.clipControl;
    }

    // Last resolved GPU time of a pass that set PassDesc::timer. Lags a few
    // frames; stays 0 without EXT_disjoint_timer_query_webgl2.
    double gpuMs(uint32_t timer) const { return double(timers_[timer].ns) * 1e-6; }

    // Latest delivered payload of a readback slot (CommandBuffer::readBuffer,
    // readPixels). A request is delivered by the first submit that finds its
    // fence signaled, usually one to three submits later.
    Readback readback(uint32_t slot) const {
        const ReadbackQueue<kRing>& q = readbacks_[slot].queue;
        return {q.bytes().data(), uint32_t(q.bytes().size()), q.sequence()};
    }

    // Call after anything else (ImGui, Polyscope, ...) has touched GL state.
    void invalidate() { s_ = State{}; }

    // Replays the streams in order inside one pass. Streams recorded on
    // different threads each carry their own uniform staging; offsets are
    // rebased into one frame UBO here.
    void submit(const PassDesc& pass, const CommandBuffer* cbs, size_t n) {
        pollTimers();
        pollReadbacks();
        scratch_.clear();
        bases_.clear();
        for (size_t i = 0; i < n; ++i) bases_.push_back(cbs[i].uniforms_.appendTo(scratch_));
        if (!scratch_.empty()) {
            glBindBuffer(GL_UNIFORM_BUFFER, frameUbo_);
            // Full respecify = orphan: no sync against draws still in flight.
            glBufferData(GL_UNIFORM_BUFFER, GLsizeiptr(scratch_.size()), scratch_.data(), GL_STREAM_DRAW);
        }
        beginPass(pass);
        for (size_t i = 0; i < n; ++i) exec(cbs[i], bases_[i]);
        endPass(pass);
        if (fenced_) {  // a fence only signals once its commands have been sent off
            glFlush();
            fenced_ = false;
        }
    }
    void submit(const PassDesc& pass, const CommandBuffer& cb) { submit(pass, &cb, 1); }

private:
    static constexpr uint32_t kRing = 4;

    bool enable(Extension e) const { return ext_.enable && ext_.enable(webglExtensionName(e)); }

    struct TextureBinding {
        GLenum target;
        GLuint tex;
        bool operator==(const TextureBinding& o) const { return target == o.target && tex == o.tex; }
    };
    struct BufferRange {
        GLuint buffer;
        uint32_t offset, size;
        bool operator==(const BufferRange& o) const { return buffer == o.buffer && offset == o.offset && size == o.size; }
    };
    // What the device believes GL state is. Every slot starts unknown.
    struct State {
        Cached<GLuint> program, vao;
        Cached<GLenum> cull, depthFunc;
        Cached<bool> depthTest, depthWrite, blend, wireframe, depthClamp, depthBias;
        Cached<std::array<GLenum, 4>> blendFunc;
        Cached<std::array<float, 3>> depthBiasValue;
        Cached<std::array<int32_t, 4>> viewport;
        Cached<uint32_t> activeUnit;
        Cached<TextureBinding> texture[kUnits];
        Cached<GLuint> sampler[kUnits];
        Cached<BufferRange> uniform[kSlots];
        Cached<GLuint> arrayBuffer;  // the generic GL_ARRAY_BUFFER binding, not a vertex array's
    };
    struct Array {
        GLuint buffer = 0;
        kernel::Type type{kernel::Scalar::F32, 1};
        uint32_t count = 0;
        kernel::Home home = kernel::Home::Buffer;
        // In a buffer: where a gather reads it, made when a bind group first
        // gathers the array, and a copy of the buffer as of `copied`.
        // In a texture: the array.
        GLuint texture = 0;
        kernel::Fold fold;
        uint64_t written = 1, copied = 0;  // values of the device's clock
    };
    struct ComputePipeline {
        GLuint program = 0;
        bool grid = false;  // a triangle drawn into a framebuffer, not a captured draw of points
        kernel::Arrays arrays;
        std::vector<kernel::Var> gathers;
        uint32_t blockBytes = 0;
    };
    struct BindGroup {
        ComputePipelineId pipeline = 0;
        // Over buffers: reads the inputs, input i as attribute i.
        // Over textures: the device's one vertex array that reads nothing.
        GLuint vao = 0;
        ArrayId out[kMaxTfTargets] = {0, 0, 0, 0};
        uint32_t outs = 0;
        uint32_t count = UINT32_MAX;  // elements of the smallest array read or written
        // The array sampled on each unit: the gathers, then what a program over textures reads.
        ArrayId unit[kUnits] = {};
        uint32_t gathers = 0, ins = 0;
        GLuint shape = 0;     // the uniform buffer behind glcb_Shape
        uint32_t shapes = 0;  // entries in it: a gather each, then the group's own fold over textures
        // Over textures only: the framebuffer with the outputs as its colour
        // attachments, and how those and the inputs are folded.
        GLuint fbo = 0;
        kernel::Fold fold;
    };
    // How a texture holds an element type, 32 bits a lane.
    struct Texel {
        GLenum internal, format, type;
    };
    // An array that lives in a texture has texels a framebuffer can draw into.
    static Texel texel(const Array& a) {
        return texel(a.home == kernel::Home::Texture ? kernel::Type{a.type.scalar, uint8_t(kernel::texelLanes(a.type))} : a.type);
    }
    static Texel texel(kernel::Type t) {
        static constexpr GLenum kInternal[3][4] = {{GL_R32F, GL_RG32F, GL_RGB32F, GL_RGBA32F},
                                                   {GL_R32I, GL_RG32I, GL_RGB32I, GL_RGBA32I},
                                                   {GL_R32UI, GL_RG32UI, GL_RGB32UI, GL_RGBA32UI}};
        static constexpr GLenum kFormat[2][4] = {{GL_RED, GL_RG, GL_RGB, GL_RGBA},
                                                 {GL_RED_INTEGER, GL_RG_INTEGER, GL_RGB_INTEGER, GL_RGBA_INTEGER}};
        static constexpr GLenum kType[3] = {GL_FLOAT, GL_INT, GL_UNSIGNED_INT};
        const size_t scalar = size_t(t.scalar), lanes = size_t(t.lanes) - 1;
        return {kInternal[scalar][lanes], kFormat[t.scalar != kernel::Scalar::F32][lanes], kType[scalar]};
    }
    // Leaves the texture bound on unit 0.
    void createTexture(Array& a) {
        glGenTextures(1, &a.texture);
        if (s_.activeUnit.set(0)) glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, a.texture);
        s_.texture[0].set({GL_TEXTURE_2D, a.texture});
        glTexStorage2D(GL_TEXTURE_2D, 1, texel(a).internal, GLsizei(a.fold.width), GLsizei(a.fold.rows));
        // texelFetch does not filter, but an integer texture is incomplete with the default filters.
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    }
    // Copies the array's buffer into its texture, which is bound on the active
    // unit: the full rows, then what there is of the last one. The GPU copies;
    // nothing comes back to the CPU.
    void copyToTexture(const Array& a) {
        const Texel t = texel(a);
        const uint32_t full = a.count / a.fold.width, rest = a.count % a.fold.width;
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, a.buffer);
        if (full) glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, GLsizei(a.fold.width), GLsizei(full), t.format, t.type, nullptr);
        if (rest) {
            const uintptr_t skip = uintptr_t(full) * a.fold.width * 4u * a.type.lanes;
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast,performance-no-int-to-ptr): the GL API's own convention
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, GLint(full), GLsizei(rest), 1, t.format, t.type, reinterpret_cast<const void*>(skip));
        }
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);  // a capture target may be bound nowhere else
    }

    // The arrays a bind group binds to each of the pipeline's names, or why it cannot.
    std::string resolve(const ComputePipeline& p, const std::vector<Bind>& in, const std::vector<Bind>& out,
                        const std::vector<Bind>& gather, std::vector<ArrayId>& ins, std::vector<ArrayId>& outs,
                        std::vector<ArrayId>& gathers) const {
        std::string reason = resolve(p.arrays.in, in, "reads", ins);
        if (reason.empty()) reason = resolve(p.arrays.out, out, "writes", outs);
        if (reason.empty()) reason = resolve(p.gathers, gather, "gathers", gathers);
        if (reason.empty()) reason = misplaced(p.arrays.in, ins, p.grid, "reads its arrays from");
        if (reason.empty()) reason = misplaced(p.arrays.out, outs, p.grid, "writes its arrays into");
        for (size_t j = 0; reason.empty() && j < outs.size(); ++j)
            if (std::find(ins.begin(), ins.end(), outs[j]) != ins.end())
                reason = p.arrays.out[j].name +
                         " is written into an array the same dispatch reads; write to a second array and swap";
        if (reason.empty() && p.grid) reason = unfit(p, ins, outs, gathers);
        if (reason.empty()) reason = unheld(p.gathers, gathers);
        return reason;
    }  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace
    // Why a gathered array has no texture to be read from, or "": one in a
    // buffer may hold more elements than a texture of this context.
    std::string unheld(const std::vector<kernel::Var>& names, const std::vector<ArrayId>& ids) const {
        for (size_t u = 0; u < ids.size(); ++u)
            if (arrays_[ids[u]].fold.width == 0)
                return names[u].name + " is bound to an array of " + std::to_string(arrays_[ids[u]].count) +
                       " elements and a texture of this context holds " +
                       std::to_string(uint64_t(caps_.textureSize) * caps_.textureSize);
        return "";
    }
    // Why an array bound to one of `names` does not live where the program
    // was planned to have its arrays (in textures if `grid`, else in buffers), or "".
    std::string misplaced(const std::vector<kernel::Var>& names, const std::vector<ArrayId>& ids, bool grid,
                          const char* does) const {
        for (size_t i = 0; i < ids.size(); ++i)
            if ((arrays_[ids[i]].home == kernel::Home::Texture) != grid)
                return names[i].name + " is bound to an array that lives in a " + (grid ? "buffer" : "texture") +
                       ", and this program " + does + (grid ? " textures" : " buffers");
        return "";
    }
    // Why a program over textures cannot run over these arrays, or "". The
    // texel a fragment is drawn into is its element in every array the
    // program reads and writes, so those are folded alike; and WebGL2 refuses
    // a draw that samples a texture of the framebuffer it draws into.
    std::string unfit(const ComputePipeline& p, const std::vector<ArrayId>& ins, const std::vector<ArrayId>& outs,
                      const std::vector<ArrayId>& gathers) const {
        const uint32_t width = arrays_[outs[0]].fold.width;
        const auto unlike = [&](const std::string& name, const char* how, ArrayId id) {
            return name + " is " + how + " an array folded into rows of " + std::to_string(arrays_[id].fold.width) +
                   " texels and the program draws into rows of " + std::to_string(width) +
                   "; a program in textures runs over arrays of one row length";
        };
        for (size_t j = 0; j < outs.size(); ++j) {
            if (std::find(gathers.begin(), gathers.end(), outs[j]) != gathers.end())
                return p.arrays.out[j].name + " is written into an array the same dispatch gathers, and a texture is not "
                                              "drawn into and sampled at once; write to a second array and swap";
            if (arrays_[outs[j]].fold.width != width) return unlike(p.arrays.out[j].name, "written into", outs[j]);
        }
        for (size_t i = 0; i < ins.size(); ++i)
            if (arrays_[ins[i]].fold.width != width) return unlike(p.arrays.in[i].name, "read from", ins[i]);
        return "";
    }
    // The framebuffer of a group over textures, with the arrays it writes as
    // colour attachments in the program's order. Returns why the context does
    // not take it, or "". Leaves the canvas bound either way.
    std::string createFramebuffer(BindGroup& g, const std::vector<ArrayId>& outs) {
        GLenum buffers[kMaxTfTargets] = {};
        glGenFramebuffers(1, &g.fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, g.fbo);
        for (size_t j = 0; j < outs.size(); ++j) {
            buffers[j] = GL_COLOR_ATTACHMENT0 + GLenum(j);
            glFramebufferTexture2D(GL_FRAMEBUFFER, buffers[j], GL_TEXTURE_2D, arrays_[outs[j]].texture, 0);
        }
        glDrawBuffers(GLsizei(outs.size()), buffers);
        const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        if (status == GL_FRAMEBUFFER_COMPLETE) return "";
        glDeleteFramebuffers(1, &g.fbo);
        std::string hex;  // the four digits of a GL enum
        for (int shift = 12; shift >= 0; shift -= 4) hex += "0123456789abcdef"[(status >> shift) & 15u];
        return "this context does not draw into the arrays the program writes: their framebuffer is not complete "
               "(status 0x" + hex + ")";
    }
    // The vertex array of a group over buffers: input i is attribute i.
    void createVertexArray(BindGroup& g, const std::vector<ArrayId>& ins) {
        glGenVertexArrays(1, &g.vao);
        glBindVertexArray(g.vao);
        for (size_t i = 0; i < ins.size(); ++i) {
            const Array& a = arrays_[ins[i]];
            glBindBuffer(GL_ARRAY_BUFFER, a.buffer);
            s_.arrayBuffer.set(a.buffer);
            glEnableVertexAttribArray(GLuint(i));
            if (a.type.scalar == kernel::Scalar::F32) {
                glVertexAttribPointer(GLuint(i), a.type.lanes, GL_FLOAT, GL_FALSE, 0, nullptr);
            } else {  // an integer attribute set with the float call would be converted
                const GLenum type = a.type.scalar == kernel::Scalar::I32 ? GL_INT : GL_UNSIGNED_INT;
                glVertexAttribIPointer(GLuint(i), a.type.lanes, type, 0, nullptr);
            }
        }
        releaseArrayBuffer();
        // Not left bound: an element buffer bound by other code would land in it.
        glBindVertexArray(0);
        s_.vao.set(0);
    }
    // The arrays bound to the names in `wanted`, in that order, or why not.
    std::string resolve(const std::vector<kernel::Var>& wanted, const std::vector<Bind>& given, const char* verb,
                        std::vector<ArrayId>& ids) const {
        for (const Bind& b : given)
            if (kernel::detail::find(wanted, b.name) == wanted.size())
                return std::string(b.name) + " is not an array the program " + verb;
        for (const kernel::Var& v : wanted) {
            const auto bound = std::find_if(given.begin(), given.end(), [&](const Bind& b) { return v.name == b.name; });
            if (bound == given.end()) return "no array is bound to " + v.name + ", which the program " + verb;
            if (bound->array == 0) return v.name + " is bound to no array";
            const kernel::Type held = arrays_[bound->array].type;
            if (held.scalar != v.type.scalar || held.lanes != v.type.lanes)
                return v.name + " is " + kernel::glslType(v.type) + " in the program and the array bound to it holds " +
                       kernel::glslType(held);
            ids.push_back(bound->array);
        }
        return "";
    }
    void releaseArrayBuffer() {
        if (s_.arrayBuffer.set(0)) glBindBuffer(GL_ARRAY_BUFFER, 0);
    }
    void releaseCopyWrite() {
        if (!copyWriteBound_) return;
        glBindBuffer(GL_COPY_WRITE_BUFFER, 0);
        copyWriteBound_ = false;
    }
    struct Timer {
        GLuint q[kRing] = {0, 0, 0, 0};
        Ring<kRing> pending;  // queries awaiting a result
        uint64_t ns = 0;
    };
    // Per request in flight: a staging buffer the GPU copies into, and the
    // fence that says the copy is done.
    struct ReadSlot {
        ReadbackQueue<kRing> queue;
        GLuint staging[kRing] = {0, 0, 0, 0};
        uint32_t capacity[kRing] = {0, 0, 0, 0};
        GLsync sync[kRing] = {nullptr, nullptr, nullptr, nullptr};
    };

    static void toggle(GLenum cap, Cached<bool>& cur, bool want) {
        if (!cur.set(want)) return;
        if (want) glEnable(cap); else glDisable(cap);
    }
    void depthMask(bool want) {
        if (s_.depthWrite.set(want)) glDepthMask(want);
    }
    void viewport(int32_t x, int32_t y, int32_t w, int32_t h) {
        if (s_.viewport.set({{x, y, w, h}})) glViewport(x, y, w, h);
    }

    void apply(const Pipeline& p) {
        if (s_.program.set(p.program)) glUseProgram(p.program);
        if (!s_.cull.is(p.cull)) {
            if (p.cull == GL_NONE) {
                glDisable(GL_CULL_FACE);
            } else {
                if (!s_.cull.known() || s_.cull.value() == GL_NONE) glEnable(GL_CULL_FACE);
                glCullFace(p.cull);
            }
            s_.cull.set(p.cull);
        }
        toggle(GL_DEPTH_TEST, s_.depthTest, p.depthTest);
        if (p.depthTest) {  // mask/func are dead state while the test is off
            depthMask(p.depthWrite);
            if (s_.depthFunc.set(p.depthFunc)) glDepthFunc(p.depthFunc);
        }
        toggle(GL_BLEND, s_.blend, p.blend);
        if (p.blend && s_.blendFunc.set(p.blendFunc))
            glBlendFuncSeparate(p.blendFunc[0], p.blendFunc[1], p.blendFunc[2], p.blendFunc[3]);
        const bool bias = p.depthBias[0] != 0.0f || p.depthBias[1] != 0.0f;
        toggle(GL_POLYGON_OFFSET_FILL, s_.depthBias, bias);
        if (bias && s_.depthBiasValue.set(p.depthBias)) {
            if (caps_.polygonOffsetClamp) ext_.polygonOffsetClamp(p.depthBias[0], p.depthBias[1], p.depthBias[2]);
            else                          glPolygonOffset(p.depthBias[0], p.depthBias[1]);
        }
        if (caps_.depthClamp) toggle(ext::kDepthClamp, s_.depthClamp, p.depthClamp);
        if (caps_.polygonMode && s_.wireframe.set(p.wireframe)) ext_.polygonMode(p.wireframe);
    }

    void pollTimers() {
        if (!caps_.timerQuery) return;
        for (Timer& t : timers_) {
            while (!t.pending.empty()) {
                const GLuint q = t.q[t.pending.front()];
                GLuint ready = 0, ns = 0;
                glGetQueryObjectuiv(q, GL_QUERY_RESULT_AVAILABLE, &ready);
                if (!ready) break;
                glGetQueryObjectuiv(q, GL_QUERY_RESULT, &ns);  // 32-bit ns: passes under 4.29 s
                GLint disjoint = 0;
                glGetIntegerv(ext::kGpuDisjoint, &disjoint);
                if (!disjoint) t.ns = ns;
                t.pending.pop();
            }
        }
    }

    void pollReadbacks() {
        for (ReadSlot& r : readbacks_) {
            while (r.queue.pending()) {
                const uint32_t i = r.queue.frontSlot();
                const GLenum status = glClientWaitSync(r.sync[i], 0, 0);  // timeout 0: ask, never wait
                if (status != GL_ALREADY_SIGNALED && status != GL_CONDITION_SATISFIED) break;
                const uint32_t size = r.queue.frontSize();
                glBindBuffer(GL_COPY_READ_BUFFER, r.staging[i]);
                readBoundBuffer(GL_COPY_READ_BUFFER, size, r.queue.completeFront());
                glBindBuffer(GL_COPY_READ_BUFFER, 0);
                glDeleteSync(r.sync[i]);
                r.sync[i] = nullptr;
            }
        }
    }

    // Claims a request in `r` and binds its staging buffer, at least `size`
    // bytes large, to `target`. Returns the request's index.
    uint32_t stage(ReadSlot& r, GLenum target, uint32_t size) {
        const uint32_t i = r.queue.begin(size);
        if (!r.staging[i]) glGenBuffers(1, &r.staging[i]);
        glBindBuffer(target, r.staging[i]);
        if (r.capacity[i] < size) {
            glBufferData(target, GLsizeiptr(size), nullptr, GL_STREAM_READ);
            r.capacity[i] = size;
        }
        return i;
    }
    void fence(ReadSlot& r, uint32_t i) {
        r.sync[i] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        fenced_ = true;
    }

    void beginPass(const PassDesc& d) {
        raster_ = d.raster;
        if (caps_.timerQuery && d.timer >= 0) {
            assert(uint32_t(d.timer) < kTimers);
            Timer& t = timers_[d.timer];
            if (!t.pending.full()) {  // else skip this frame's sample
                GLuint& q = t.q[t.pending.push()];
                if (!q) glGenQueries(1, &q);
                glBeginQuery(ext::kTimeElapsed, q);
                timing_ = true;
            }
        }
        if (!d.raster) return;
        glBindFramebuffer(GL_FRAMEBUFFER, d.fbo);
        viewport(0, 0, d.width, d.height);
        GLbitfield mask = 0;
        if (d.clearColor) {
            glClearColor(d.color[0], d.color[1], d.color[2], d.color[3]);
            mask |= GL_COLOR_BUFFER_BIT;
        }
        if (d.clearDepth) {
            depthMask(true);  // glClear honours the depth mask
            glClearDepthf(d.depth);
            mask |= GL_DEPTH_BUFFER_BIT;
        }
        if (mask) glClear(mask);
    }

    // Binds the canvas again if a dispatch over textures left its group's
    // framebuffer bound. WebGL2 refuses a draw that samples a texture of the
    // bound framebuffer, even one that rasterizes nothing, so that framebuffer
    // is not left to a capture or to whoever draws after the pass.
    void releaseGridFramebuffer() {
        if (!gridFbo_) return;
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        gridFbo_ = 0;
    }

    // A capture turns the rasterizer off and leaves it off: captures in a row
    // need nothing done between them. Whatever rasterizes turns it on first,
    // and the pass ends with it on, as it began (a clear is dropped as well
    // while it is off).
    void discard() {
        if (discard_) return;
        glEnable(GL_RASTERIZER_DISCARD);
        discard_ = true;
    }
    void rasterize() {
        if (!discard_) return;
        glDisable(GL_RASTERIZER_DISCARD);
        discard_ = false;
    }

    void endPass(const PassDesc& d) {
        releaseGridFramebuffer();
        rasterize();
        if (d.raster && d.discardDepth) {
            const GLenum att = d.fbo ? GL_DEPTH_ATTACHMENT : GL_DEPTH;
            glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &att);
        }
        if (timing_) {
            glEndQuery(ext::kTimeElapsed);
            timing_ = false;
        }
    }

    // State that lives for the replay of one stream. Nothing here is inherited
    // from the stream replayed before it.
    struct Replay {
        uint32_t uboBase = 0;
        const Pipeline* pipe = nullptr;
        GLenum indexType = GL_UNSIGNED_INT;
        bool capturing = false, discarding = false;  // inside begin/endTransformFeedback
        uint32_t targets = 0;
        ComputePipelineId compute = 0;
        BindGroupId group = 0;
    };

    void exec(const CommandBuffer& cb, uint32_t uboBase) {
        Replay ctx;
        ctx.uboBase = uboBase;
        Stream::Record r;
        for (Stream::Reader reader(cb.cmds_); reader.next(r);) {
            switch (Op(r.op)) {  // LCOV_EXCL_BR_LINE: exhaustive over Op; no default to reach
            case Op::SetPipeline:      on(ctx, r.as<cmd::SetPipeline>()); break;
            case Op::SetViewport:      on(ctx, r.as<cmd::SetViewport>()); break;
            case Op::SetVertexArray:   on(ctx, r.as<cmd::SetVertexArray>()); break;
            case Op::BindUniforms:     on(ctx, r.as<cmd::BindUniforms>()); break;
            case Op::BindTexture:      on(ctx, r.as<cmd::BindTexture>()); break;
            case Op::Draw:             on(ctx, r.as<cmd::Draw>()); break;
            case Op::DrawIndexed:      on(ctx, r.as<cmd::DrawIndexed>()); break;
            case Op::MultiDrawIndexed: on(ctx, r.as<cmd::MultiDrawIndexed>(), r.after<cmd::MultiDrawIndexed>()); break;
            case Op::UpdateBuffer:     on(ctx, r.as<cmd::UpdateBuffer>(), r.after<cmd::UpdateBuffer>()); break;
            case Op::BeginTF:          on(ctx, r.as<cmd::BeginTF>()); break;
            case Op::EndTF:            on(ctx, r.as<cmd::EndTF>()); break;
            case Op::ReadBuffer:       on(ctx, r.as<cmd::ReadBuffer>()); break;
            case Op::ReadPixels:       on(ctx, r.as<cmd::ReadPixels>()); break;
            case Op::SetComputePipeline: ctx.compute = r.as<cmd::SetComputePipeline>().id; break;
            case Op::SetBindGroup:     ctx.group = r.as<cmd::SetBindGroup>().id; break;
            case Op::Dispatch:         on(ctx, r.as<cmd::Dispatch>()); break;
            case Op::Repeat:           on(ctx, r.as<cmd::Repeat>(), r.after<cmd::Repeat>()); break;
            }
        }
        assert(!ctx.capturing && "stream ended inside transform feedback");
    }

    void on(Replay& ctx, const cmd::SetPipeline& c) {
        assert(!ctx.capturing && "program switch inside transform feedback");
        ctx.pipe = &pipelines_[c.id];
        apply(*ctx.pipe);
    }
    void on(Replay&, const cmd::SetViewport& c) { viewport(c.x, c.y, c.w, c.h); }
    void on(Replay& ctx, const cmd::SetVertexArray& c) {
        if (s_.vao.set(c.vao)) glBindVertexArray(c.vao);
        ctx.indexType = c.indexType;
    }
    void on(Replay& ctx, cmd::BindUniforms c) {
        assert(c.slot < kSlots);
        if (c.buffer == 0) {
            c.buffer = frameUbo_;
            c.offset += ctx.uboBase;
        }
        if (s_.uniform[c.slot].set({c.buffer, c.offset, c.size}))
            glBindBufferRange(GL_UNIFORM_BUFFER, c.slot, c.buffer, c.offset, c.size);
    }
    void on(Replay&, const cmd::BindTexture& c) {
        assert(c.unit < kUnits);
        if (s_.texture[c.unit].set({c.target, c.tex})) {
            if (s_.activeUnit.set(c.unit)) glActiveTexture(GL_TEXTURE0 + c.unit);
            glBindTexture(c.target, c.tex);
        }
        if (s_.sampler[c.unit].set(c.sampler)) glBindSampler(c.unit, c.sampler);
    }
    void on(Replay& ctx, const cmd::Draw& c) {
        assert(ctx.pipe && "draw before setPipeline in this stream");
        assert((raster_ || (ctx.capturing && ctx.discarding)) && "draw outside a raster pass needs a discarding capture");
        if (!ctx.capturing) rasterize();  // inside a capture, its begin chose
        if (c.instances > 1) glDrawArraysInstanced(ctx.pipe->topology, c.first, c.count, c.instances);
        else                 glDrawArrays(ctx.pipe->topology, c.first, c.count);
    }
    void on(Replay& ctx, const cmd::DrawIndexed& c) {
        assertIndexedDraw(ctx);
        rasterize();
        const void* offset = indexOffset(c.firstIndex, ctx.indexType);
        if (c.instances > 1) glDrawElementsInstanced(ctx.pipe->topology, c.count, ctx.indexType, offset, c.instances);
        else                 glDrawElements(ctx.pipe->topology, c.count, ctx.indexType, offset);
    }
    // `trailing` holds int32 counts[n] then uint32 firstIndices[n].
    void on(Replay& ctx, const cmd::MultiDrawIndexed& c, const uint8_t* trailing) {
        assertIndexedDraw(ctx);
        rasterize();
        const uint32_t n = c.drawCount;
        mdCounts_.resize(n);
        mdOffsets_.resize(n);
        std::memcpy(mdCounts_.data(), trailing, n * sizeof(int32_t));
        const uint8_t* firsts = trailing + n * sizeof(int32_t);
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t first = 0;
            std::memcpy(&first, firsts + i * sizeof first, sizeof first);
            mdOffsets_[i] = indexOffset(first, ctx.indexType);
        }
        if (caps_.multiDraw) {
            ext_.multiDrawElements(ctx.pipe->topology, mdCounts_.data(), ctx.indexType, mdOffsets_.data(), GLsizei(n));
        } else {
            for (uint32_t i = 0; i < n; ++i)
                glDrawElements(ctx.pipe->topology, mdCounts_[i], ctx.indexType, mdOffsets_[i]);
        }
    }
    void on(Replay&, const cmd::UpdateBuffer& c, const uint8_t* bytes) {
        // COPY_WRITE takes vertex and index buffers alike and is not VAO state.
        glBindBuffer(GL_COPY_WRITE_BUFFER, c.buffer);
        glBufferSubData(GL_COPY_WRITE_BUFFER, c.offset, c.size, bytes);
        copyWriteBound_ = true;
    }
    void on(Replay& ctx, const cmd::BeginTF& c) {
        assert(!ctx.capturing);
        ctx.pipe = &pipelines_[c.pipeline];
        assert((ctx.pipe->topology == GL_POINTS || ctx.pipe->topology == GL_LINES || ctx.pipe->topology == GL_TRIANGLES) &&
               "transform feedback needs POINTS, LINES or TRIANGLES");
        apply(*ctx.pipe);
        releaseGridFramebuffer();
        releaseCopyWrite();  // a stale binding of a target would fail the draw
        for (uint32_t i = 0; i < c.count; ++i) {
            const TfTarget& t = c.targets[i];
            if (t.size) glBindBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, i, t.buffer, t.offset, t.size);
            else        glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, i, t.buffer);
        }
        if (c.discard) discard();
        else           rasterize();
        glBeginTransformFeedback(ctx.pipe->topology);
        ctx.capturing = true;
        ctx.discarding = c.discard != 0;
        ctx.targets = c.count;
    }
    void on(Replay& ctx, const cmd::EndTF&) {
        assert(ctx.capturing);
        glEndTransformFeedback();
        // Unbind so the targets can feed the next draw as vertex buffers.
        for (uint32_t i = 0; i < ctx.targets; ++i) glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, i, 0);
        ctx.capturing = false;
    }
    void on(Replay& ctx, const cmd::ReadBuffer& c) {
        assert(c.slot < kReadbacks && "readback slot out of range");
        assert(!ctx.capturing && "readBuffer inside transform feedback");
        (void)ctx;
        ReadSlot& r = readbacks_[c.slot];
        if (r.queue.full()) return;  // the GPU is four reads behind: drop this one
        const uint32_t i = stage(r, GL_COPY_WRITE_BUFFER, c.size);
        glBindBuffer(GL_COPY_READ_BUFFER, c.buffer);
        glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, c.offset, 0, c.size);
        glBindBuffer(GL_COPY_READ_BUFFER, 0);  // the source may be the next capture's target
        fence(r, i);
    }
    void on(Replay&, const cmd::ReadPixels& c) {
        assert(c.slot < kReadbacks && "readback slot out of range");
        assert(raster_ && "readPixels outside a raster pass");
        ReadSlot& r = readbacks_[c.slot];
        if (r.queue.full()) return;
        const uint32_t i = stage(r, GL_PIXEL_PACK_BUFFER, uint32_t(c.w) * uint32_t(c.h) * 4);
        glReadPixels(c.x, c.y, c.w, c.h, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);  // offset 0 of the pack buffer
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        fence(r, i);
    }
    // Over buffers: one captured draw of points with the rasterizer off.
    // Vertex i is element i, the group's vertex array feeds the inputs, the
    // outputs are captured.
    // Over textures: one triangle that covers the group's framebuffer, whose
    // viewport is the rows the elements take. The fragment at texel i is
    // element i; the inputs are sampled, the outputs are the colours.
    void on(Replay& ctx, const cmd::Dispatch& c) {
        assert(!ctx.capturing && "dispatch inside transform feedback");
        if (ctx.compute == 0 || ctx.group == 0) return;  // refused when it was created: nothing to run
        dispatch(ctx, ctx.group, c);
    }
    // The steps of a repeat are dispatches through its groups in turn, each
    // with its own block. All of them or none: half a ping-pong would leave
    // the arrays in a state the caller never asked for.
    void on(Replay& ctx, const cmd::Repeat& c, const uint8_t* groups) {
        assert(!ctx.capturing && "dispatch inside transform feedback");
        if (ctx.compute == 0) return;
        const auto group = [&](uint32_t i) {
            BindGroupId id = 0;
            std::memcpy(&id, groups + i * sizeof id, sizeof id);
            return id;
        };
        for (uint32_t i = 0; i < c.groups; ++i)
            if (group(i) == 0) return;
        for (uint32_t s = 0; s < c.steps; ++s)
            dispatch(ctx, group(s % c.groups), cmd::Dispatch{c.count, c.offset + s * c.stride, c.size});
    }
    void dispatch(Replay& ctx, BindGroupId group, const cmd::Dispatch& c) {
        const ComputePipeline& p = computePipelines_[ctx.compute];
        const BindGroup& g = bindGroups_[group];
        assert(g.pipeline == ctx.compute && "the bind group was made for another pipeline");
        assert(c.size == p.blockBytes && "a dispatch takes one parameter struct per kernel that has parameters");
        assert(c.count <= g.count && "a dispatch is no larger than its smallest array");
        if (s_.program.set(p.program)) glUseProgram(p.program);
        on(ctx, cmd::BindUniforms{kernel::kParamsSlot, 0, c.offset, c.size});
        if (s_.vao.set(g.vao)) glBindVertexArray(g.vao);
        for (uint32_t u = 0; u < g.gathers; ++u) {
            Array& a = arrays_[g.unit[u]];
            on(ctx, cmd::BindTexture{u, GL_TEXTURE_2D, a.texture, 0});
            if (a.home == kernel::Home::Texture || a.copied == a.written) continue;  // no buffer to copy, or no news in it
            if (s_.activeUnit.set(u)) glActiveTexture(GL_TEXTURE0 + u);
            copyToTexture(a);
            a.copied = a.written;
            ++gatherCopies_;
        }
        if (g.shapes) on(ctx, cmd::BindUniforms{kernel::kShapeSlot, g.shape, 0, g.shapes * uint32_t(sizeof(kernel::Shape))});
        if (p.grid) drawGrid(ctx, p, g, c);
        else        capture(g, c);
        ++dispatches_;
    }
    // The draw of a dispatch over buffers.
    void capture(const BindGroup& g, const cmd::Dispatch& c) {
        releaseGridFramebuffer();  // it may hold an array this dispatch gathers
        // WebGL2 fails the draw if a target is bound anywhere else as well.
        releaseCopyWrite();
        releaseArrayBuffer();
        for (uint32_t j = 0; j < g.outs; ++j) glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, j, arrays_[g.out[j]].buffer);
        discard();
        glBeginTransformFeedback(GL_POINTS);
        glDrawArrays(GL_POINTS, 0, GLsizei(c.count));
        glEndTransformFeedback();
        // Unbind so the outputs can be the next dispatch's inputs.
        for (uint32_t j = 0; j < g.outs; ++j) {
            glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, j, 0);
            arrays_[g.out[j]].written = ++clock_;
        }
    }
    // The draw of a dispatch over textures. Every fragment of the triangle is
    // to reach its texel as the kernel wrote it, whatever a raster pipeline
    // left. The scissor, the stencil test and the colour mask are not the
    // device's to set anywhere: other code that changes them puts them back.
    void drawGrid(Replay& ctx, const ComputePipeline& p, const BindGroup& g, const cmd::Dispatch& c) {
        assert(!raster_ && "a dispatch over textures belongs in a compute pass: it draws into its own framebuffer");
        rasterize();
        Pipeline plain;  // no culling, no blending, filled
        plain.program = p.program;
        plain.depthTest = false;
        apply(plain);
        for (uint32_t i = 0; i < g.ins; ++i)
            on(ctx, cmd::BindTexture{g.gathers + i, GL_TEXTURE_2D, arrays_[g.unit[g.gathers + i]].texture, 0});
        if (gridFbo_ != g.fbo) {
            glBindFramebuffer(GL_FRAMEBUFFER, g.fbo);
            gridFbo_ = g.fbo;
        }
        viewport(0, 0, int32_t(g.fold.width), int32_t(kernel::rowsOf(g.fold, c.count)));
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
    void assertIndexedDraw(const Replay& ctx) const {
        assert(ctx.pipe && "draw before setPipeline in this stream");
        assert(raster_ && "indexed draw outside a raster pass");
        assert(!ctx.capturing && "indexed draw inside transform feedback");
        (void)ctx;
    }

    ext::Api ext_;
    Caps caps_;
    State s_;
    std::vector<Pipeline> pipelines_;
    // Entry 0 of each compute table is the "none" its id type promises.
    std::vector<Array> arrays_ = std::vector<Array>(1);
    std::vector<ComputePipeline> computePipelines_ = std::vector<ComputePipeline>(1);
    std::vector<BindGroup> bindGroups_ = std::vector<BindGroup>(1);
    uint64_t clock_ = 1;  // counts writes to arrays: Array::written, Array::copied
    uint64_t gatherCopies_ = 0;
    uint64_t dispatches_ = 0;
    KeyedCache<GLuint> programs_;
    GLuint frameUbo_ = 0;
    std::vector<uint8_t> scratch_;
    std::vector<uint32_t> bases_;
    std::vector<GLsizei> mdCounts_;
    std::vector<const void*> mdOffsets_;
    Timer timers_[kTimers];
    ReadSlot readbacks_[kReadbacks];
    bool timing_ = false;
    bool discard_ = false;  // the rasterizer is off: a capture turned it off, and nothing has rasterized since
    bool fenced_ = false;
    bool raster_ = true;
    bool copyWriteBound_ = false;
    GLuint emptyVao_ = 0;  // what every group over textures draws with, made with the first
    GLuint gridFbo_ = 0;   // the group's framebuffer a dispatch of this pass bound, if any
};

}  // namespace glcb
