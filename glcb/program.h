// program.h — builds a GL program from a ProgramDesc.
#pragma once
#include <GLES3/gl3.h>

#include "program_desc.h"

#include <cstddef>
#include <string>
#include <vector>

namespace glcb {

namespace detail {

inline GLuint compileShader(GLenum type, const std::string& source) {
    const GLuint shader = glCreateShader(type);
    const GLchar* text = source.c_str();
    glShaderSource(shader, 1, &text, nullptr);
    glCompileShader(shader);
    return shader;
}

// Appends "<label>: <info log>" if the shader failed to compile.
inline bool appendShaderLog(GLuint shader, const char* label, std::string& out) {
    GLint compiled = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
    if (compiled) return false;
    GLchar log[1024];
    GLsizei length = 0;
    glGetShaderInfoLog(shader, GLsizei(sizeof log), &length, log);
    out.append(label).append(": ").append(log, size_t(length)).append("\n");
    return true;
}

}  // namespace detail

// Compiles, links and fixes the bindings. Returns 0 on failure, with the
// compiler or linker log in `error` when one is given.
//
// Both compiles and the link are issued before the first status query, so a
// driver that compiles in the background can overlap them. Per-shader status
// is only asked for after a failed link.
//
// GLSL ES 3.00 has no layout(binding=N): uniform blocks and samplers are
// fixed to their slots here, once, so nothing at draw time touches
// glUniform*. Fixing samplers leaves the new program current.
[[nodiscard]] inline GLuint buildProgram(const ProgramDesc& d, std::string* error = nullptr) {
    const GLuint vs = detail::compileShader(GL_VERTEX_SHADER, d.vertex);
    const GLuint fs = detail::compileShader(GL_FRAGMENT_SHADER, d.fragment);
    const GLuint program = glCreateProgram();
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    if (!d.varyings.empty()) {  // has to precede the link
        std::vector<const GLchar*> names;
        names.reserve(d.varyings.size());
        for (const std::string& v : d.varyings) names.push_back(v.c_str());
        glTransformFeedbackVaryings(program, GLsizei(names.size()), names.data(), GL_SEPARATE_ATTRIBS);
    }
    glLinkProgram(program);

    GLint linked = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (!linked && error) {
        const bool vertexFailed = detail::appendShaderLog(vs, "vertex", *error);
        const bool fragmentFailed = detail::appendShaderLog(fs, "fragment", *error);
        if (!vertexFailed && !fragmentFailed) {
            GLchar log[1024];
            GLsizei length = 0;
            glGetProgramInfoLog(program, GLsizei(sizeof log), &length, log);
            error->append("link: ").append(log, size_t(length)).append("\n");
        }
    }
    glDetachShader(program, vs);
    glDetachShader(program, fs);
    glDeleteShader(vs);
    glDeleteShader(fs);
    if (!linked) {
        glDeleteProgram(program);
        return 0;
    }

    for (const Binding& b : d.blocks) {
        const GLuint index = glGetUniformBlockIndex(program, b.name.c_str());
        if (index != GL_INVALID_INDEX) glUniformBlockBinding(program, index, b.index);
    }
    if (!d.samplers.empty()) {
        glUseProgram(program);
        for (const Binding& s : d.samplers) {
            const GLint location = glGetUniformLocation(program, s.name.c_str());
            if (location >= 0) glUniform1i(location, GLint(s.index));
        }
    }
    return program;
}

}  // namespace glcb
