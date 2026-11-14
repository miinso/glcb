// Mock of Emscripten's WebGL extension entry points. MD/CC/POC/PM are the
// extension objects in the replay harness.
#pragma once
#include <GLES3/gl3.h>

enum : unsigned {
    GL_LOWER_LEFT_EXT = 0x8CA1, GL_NEGATIVE_ONE_TO_ONE_EXT = 0x935E, GL_ZERO_TO_ONE_EXT = 0x935F,
    GL_LINE_WEBGL = 0x1B01, GL_FILL_WEBGL = 0x1B02,
};
inline void glMultiDrawElementsWEBGL(GLenum m, const GLsizei* c, GLenum t, const void* const* o, GLsizei n) {
    std::string cs, os;
    for (int i = 0; i < n; ++i) {
        cs += std::to_string(c[i]) + (i + 1 < n ? "," : "");
        os += std::to_string(uintptr_t(o[i])) + (i + 1 < n ? "," : "");
    }
    mockgl::log("MD.multiDrawElementsWEBGL(%u,[%s],0,%u,[%s],0,%d);", m, cs.c_str(), t, os.c_str(), n);
}
inline void glClipControlEXT(GLenum o, GLenum d) { mockgl::log("CC.clipControlEXT(%u,%u);", o, d); }
inline void glPolygonOffsetClampEXT(GLfloat f, GLfloat u, GLfloat c) { mockgl::log("POC.polygonOffsetClampEXT(%.9g,%.9g,%.9g);", double(f), double(u), double(c)); }
inline void glPolygonModeWEBGL(GLenum f, GLenum m) { mockgl::log("PM.polygonModeWEBGL(%u,%u);", f, m); }
