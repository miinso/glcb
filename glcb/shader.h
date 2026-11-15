// shader.h — fuses a chain of pointwise stages into one transform-feedback
// vertex shader. C++17, no GL dependency: this only produces source text.
//
// Model: a compute pass is "per-vertex state in, same state out". Each stage
// is a snippet of GLSL statements that reads and writes the fields of
// `inout State s`. Stages that only touch their own vertex need no pass
// between them, so a whole chain costs one draw:
//
//   const Snippet integrate{"integrate", "s.vel += sim.g.xyz * sim.dt; s.pos += s.vel * sim.dt;"};
//   const Snippet damp{"damp", "s.vel *= sim.damping;"};
//
//   Chain chain;
//   chain.state    = {{"vec3", "pos"}, {"vec3", "vel"}};   // attribute i = location i
//   chain.stages   = {&integrate, &damp};
//   chain.uniforms = "uniform Sim { vec4 g; float dt; float damping; } sim;";
//
//   vertexSource(chain)   -> compile with fragmentSource()
//   varyings(chain)       -> glTransformFeedbackVaryings(..., GL_SEPARATE_ATTRIBS) before link
//   key(chain)            -> pipeline cache key
//
// A stage that needs another vertex's data (a gather) ends the chain: it has
// to read what the previous pass wrote.
#pragma once

#include "hash.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace glcb {
namespace shader {

// One per-vertex value carried through the pass: attribute a_<name> in,
// varying v_<name> out, member <name> of State.
struct Field {
    const char* type;
    const char* name;
};

// int, uint and their vectors: of the types a field can have, the ones that
// start with i or u.
inline bool isInteger(const char* type) { return type[0] == 'i' || type[0] == 'u'; }

// A pointwise step. `body` is the inside of `void f(inout State s) { ... }`.
// Identity is the object's address: reuse one Snippet to reuse its function.
struct Snippet {
    const char* name;
    const char* body;
};

struct Chain {
    std::vector<Field> state;
    std::vector<const Snippet*> stages;  // run in order; repeats allowed
    const char* uniforms = "";           // declarations visible to every stage
};

// The functions a chain needs and the order it calls them in.
struct Calls {
    std::vector<const Snippet*> unique;  // distinct snippets, first use first
    std::vector<size_t> order;           // per stage: index into `unique`
};

inline Calls resolve(const std::vector<const Snippet*>& stages) {
    Calls calls;
    for (const Snippet* s : stages) {
        size_t k = 0;
        while (k < calls.unique.size() && calls.unique[k] != s) ++k;
        if (k == calls.unique.size()) calls.unique.push_back(s);
        calls.order.push_back(k);
    }
    return calls;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

// The index keeps two snippets that share a name apart.
inline std::string functionName(size_t index, const Snippet& s) {
    return "stage" + std::to_string(index) + "_" + s.name;
}

inline std::string vertexSource(const Chain& c) {
    const Calls calls = resolve(c.stages);

    std::string src = "#version 300 es\nprecision highp float;\n";
    src += c.uniforms;
    src += "\nstruct State {\n";
    for (const Field& f : c.state) src += std::string("  ") + f.type + " " + f.name + ";\n";
    src += "};\n";
    for (size_t i = 0; i < c.state.size(); ++i) {
        const Field& f = c.state[i];
        src += "layout(location = " + std::to_string(i) + ") in " + f.type + " a_" + f.name + ";\n";
    }
    // An integer output that is not flat does not compile.
    for (const Field& f : c.state)
        src += std::string(isInteger(f.type) ? "flat out " : "out ") + f.type + " v_" + f.name + ";\n";
    for (size_t k = 0; k < calls.unique.size(); ++k)
        src += "void " + functionName(k, *calls.unique[k]) + "(inout State s) {\n  " + calls.unique[k]->body + "\n}\n";

    src += "void main() {\n  State s = State(";
    for (size_t i = 0; i < c.state.size(); ++i) src += std::string(i ? ", a_" : "a_") + c.state[i].name;
    src += ");\n";
    for (const size_t k : calls.order) src += "  " + functionName(k, *calls.unique[k]) + "(s);\n";
    for (const Field& f : c.state) src += std::string("  v_") + f.name + " = s." + f.name + ";\n";
    src += "  gl_Position = vec4(0.0);\n}\n";
    return src;
}

// Nothing is rasterized, but a program needs a fragment shader to link.
inline const char* fragmentSource() {
    return "#version 300 es\nprecision highp float;\nvoid main() {}\n";
}

inline std::vector<std::string> varyings(const Chain& c) {
    std::vector<std::string> v;
    v.reserve(c.state.size());
    for (const Field& f : c.state) v.push_back(std::string("v_") + f.name);
    return v;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

// Hash of the generated source. Hashing the output instead of the inputs
// means the key cannot miss anything the source depends on.
inline uint64_t key(const Chain& c) { return fnv1a(vertexSource(c)); }

}  // namespace shader
}  // namespace glcb
