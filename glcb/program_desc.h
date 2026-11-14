// program_desc.h — what a GL program is built from, as plain data.
#pragma once

#include "hash.h"
#include "shader.h"

#include <cstdint>
#include <string>
#include <vector>

namespace glcb {

// A name inside the program and the binding point it is fixed to.
struct Binding {
    std::string name;
    uint32_t index;
};

// No GL types here on purpose: a description can be built, hashed and
// compared on any thread, long before a context exists.
struct ProgramDesc {
    std::string vertex, fragment;       // complete GLSL ES 3.00 sources
    std::vector<std::string> varyings;  // transform feedback outputs; entry i goes to target i
    std::vector<Binding> blocks;        // uniform block name -> uniform buffer slot
    std::vector<Binding> samplers;      // sampler uniform name -> texture unit
};

// Cache key. Covers every field the build reads; fields are length-prefixed
// and the lists are counted, so no two descriptions serialise the same way.
inline uint64_t key(const ProgramDesc& d) {
    Hasher h;
    h.text(d.vertex).text(d.fragment);
    h.u32(uint32_t(d.varyings.size()));
    for (const std::string& v : d.varyings) h.text(v);
    h.u32(uint32_t(d.blocks.size()));
    for (const Binding& b : d.blocks) h.text(b.name).u32(b.index);
    h.u32(uint32_t(d.samplers.size()));
    for (const Binding& s : d.samplers) h.text(s.name).u32(s.index);
    return h.value();
}

// The program for a pointwise chain. Add the chain's uniform blocks to
// `blocks` before building.
inline ProgramDesc feedbackProgram(const shader::Chain& chain) {
    ProgramDesc d;
    d.vertex = shader::vertexSource(chain);
    d.fragment = shader::fragmentSource();
    d.varyings = shader::varyings(chain);
    return d;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

}  // namespace glcb
