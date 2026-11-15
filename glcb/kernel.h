// kernel.h — describes a computation over the elements of some arrays and
// plans the GL program that runs it. C++17, no GL dependency: this only
// produces a ProgramDesc.
//
// A kernel names the arrays it reads and writes, its parameters, and a body
// of GLSL statements. The body sees one element:
//
//   s.<name>   the element of every input, output and temporary
//   P.<name>   the kernel's parameters
//   gid        the index of the element in the launch, from 0
//
//   Kernel step;
//   step.name   = "step";
//   step.in     = {{"pos", vec4}, {"vel", vec4}};
//   step.out    = {{"pos", vec4}, {"vel", vec4}};
//   step.params = {{"g", vec3}, {"dt", f32}, {"damping", f32}};
//   step.body   = "s.vel.xyz = (s.vel.xyz + P.g * P.dt) * P.damping;\n"
//                 "s.pos.xyz += s.vel.xyz * P.dt;";
//
//   Layout buffers;                       // where each array lives
//   buffers.in = buffers.out = {Home::Buffer, Home::Buffer};
//   const Plan p = plan({{&step}}, buffers);
//
// Where the arrays live decides how the kernel runs. With every array in a
// buffer it is a transform feedback draw (Backend::Feedback): input i is the
// vertex attribute at location i, output j is captured into target j, and
// one uniform block, glcb_Params on slot kParamsSlot, holds
//
//   ivec4 launch;        // y: the first vertex of the draw (gid = gl_VertexID - y)
//   P_<kernel> k0;       // the parameters, a std140 struct of Plan::paramSizes[0] bytes
//
// What cannot be planned comes back as Backend::None with the reason in
// Plan::why.
#pragma once

#include "program_desc.h"
#include "shader.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace glcb {
namespace kernel {

enum class Scalar : uint8_t { F32, I32, U32 };

struct Type {
    Scalar scalar;
    uint8_t lanes;  // 1 to 4
};

struct Var {
    std::string name;
    Type type;
};

struct Kernel {
    std::string name;       // an identifier: it names the kernel's function and parameter struct
    std::vector<Var> in;    // arrays read at the element; a name that is also in `out` is the same member of s
    std::vector<Var> out;   // arrays written at the element
    std::vector<Var> temps; // members of s that are neither read from nor written to an array
    std::vector<Var> params;
    std::string body;
};

struct Program {
    std::vector<const Kernel*> kernels;
};

enum class Home : uint8_t { Buffer, Texture };

// Where each input and output lives. An empty list puts every array of that
// side in a texture.
struct Layout {
    std::vector<Home> in, out;
};

enum class Backend : uint8_t { None, Feedback };

struct Plan {
    Backend backend = Backend::None;
    ProgramDesc desc;
    std::vector<uint32_t> paramSizes;  // per kernel: bytes of its std140 parameter struct
    std::string why;                   // for Backend::None
};

// The uniform buffer slot of glcb_Params.
constexpr uint32_t kParamsSlot = 6;

inline std::string glslType(Type t) {
    assert(t.lanes >= 1 && t.lanes <= 4 && "a type has 1 to 4 lanes");
    static const char* const scalar[] = {"float", "int", "uint"};
    static const char* const vector[] = {"vec", "ivec", "uvec"};
    const size_t s = size_t(t.scalar);
    return t.lanes == 1 ? scalar[s] : vector[s] + std::to_string(t.lanes);
}

// Members of a std140 struct: where each starts, and the bytes the struct takes.
struct Std140 {
    std::vector<uint32_t> offsets;
    uint32_t size = 0;
};

inline Std140 std140(const std::vector<Var>& members) {
    Std140 at;
    uint32_t end = 0;
    for (const Var& m : members) {
        const uint32_t align = m.type.lanes > 2 ? 16u : 4u * m.type.lanes;  // a vec3 is aligned like a vec4
        const uint32_t offset = (end + align - 1) / align * align;
        at.offsets.push_back(offset);
        end = offset + 4u * m.type.lanes;
    }
    at.size = (end + 15u) / 16u * 16u;
    return at;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

namespace detail {

inline bool allInBuffers(const std::vector<Home>& homes, size_t arrays) {
    // A list of another size is the empty one: every array in a texture.
    return homes.size() == arrays && std::all_of(homes.begin(), homes.end(), [](Home h) { return h == Home::Buffer; });
}

// Index of the variable called `name`, or the size of the list.
inline size_t find(const std::vector<Var>& vars, const std::string& name) {
    size_t i = 0;
    while (i < vars.size() && vars[i].name != name) ++i;
    return i;
}

// The members of the element: every input, then the outputs and temporaries
// that are not already there.
inline std::vector<Var> state(const Kernel& k) {
    std::vector<Var> members = k.in;
    for (const std::vector<Var>* more : {&k.out, &k.temps})
        for (const Var& v : *more)
            if (find(members, v.name) == members.size()) members.push_back(v);
    return members;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

// One kernel as a transform feedback vertex shader.
inline std::string feedbackSource(const Kernel& k) {
    const std::vector<Var> members = state(k);
    const std::string function = "k0_" + k.name;

    std::string src = "#version 300 es\nprecision highp float;\nprecision highp int;\n";
    if (!k.params.empty()) {
        src += "struct P_" + k.name + " {\n";
        for (const Var& p : k.params) src += "  " + glslType(p.type) + " " + p.name + ";\n";
        src += "};\n";
    }
    src += "layout(std140) uniform glcb_Params {\n  ivec4 launch;\n";
    if (!k.params.empty()) src += "  P_" + k.name + " k0;\n";
    src += "} D;\n";
    for (size_t i = 0; i < k.in.size(); ++i)
        src += "layout(location = " + std::to_string(i) + ") in " + glslType(k.in[i].type) + " glcb_i" + std::to_string(i) + ";\n";
    // An integer output that is not flat does not compile.
    for (size_t j = 0; j < k.out.size(); ++j)
        src += std::string(k.out[j].type.scalar == Scalar::F32 ? "out " : "flat out ") + glslType(k.out[j].type) +
               " glcb_o" + std::to_string(j) + ";\n";
    src += "struct State {\n";
    for (const Var& m : members) src += "  " + glslType(m.type) + " " + m.name + ";\n";
    src += "};\n";

    if (!k.params.empty()) src += "#define P D.k0\n";
    src += "void " + function + "(inout State s, int gid) {\n" + k.body + "\n}\n";
    if (!k.params.empty()) src += "#undef P\n";

    src += "void main() {\n  int gid = gl_VertexID - D.launch.y;\n  State s;\n";
    for (size_t m = 0; m < members.size(); ++m)
        src += "  s." + members[m].name + " = " +
               (m < k.in.size() ? "glcb_i" + std::to_string(m) : glslType(members[m].type) + "(0)") + ";\n";
    src += "  " + function + "(s, gid);\n";
    for (size_t j = 0; j < k.out.size(); ++j) src += "  glcb_o" + std::to_string(j) + " = s." + k.out[j].name + ";\n";
    src += "  gl_Position = vec4(0.0);\n}\n";
    return src;
}

}  // namespace detail

inline Plan plan(const Program& program, const Layout& layout) {
    Plan p;
    if (program.kernels.empty()) {
        p.why = "the program has no kernels";
        return p;
    }
    const Kernel& k = *program.kernels[0];
    if (program.kernels.size() > 1) {
        p.why = "kernels " + k.name + " and " + program.kernels[1]->name + ": fusing kernels is not planned yet";
        return p;
    }
    assert((layout.in.empty() || layout.in.size() == k.in.size()) && "a layout names every input or none");
    assert((layout.out.empty() || layout.out.size() == k.out.size()) && "a layout names every output or none");
    if (k.out.empty()) {
        p.why = "kernel " + k.name + " writes no array";
        return p;
    }
    if (!detail::allInBuffers(layout.in, k.in.size()) || !detail::allInBuffers(layout.out, k.out.size())) {
        p.why = "kernel " + k.name + ": only arrays in buffers are planned so far";
        return p;
    }

    p.backend = Backend::Feedback;
    p.desc.vertex = detail::feedbackSource(k);
    p.desc.fragment = shader::fragmentSource();
    for (size_t j = 0; j < k.out.size(); ++j) p.desc.varyings.push_back("glcb_o" + std::to_string(j));
    p.desc.blocks = {{"glcb_Params", kParamsSlot}};
    p.paramSizes = {std140(k.params).size};
    return p;
}

}  // namespace kernel
}  // namespace glcb
