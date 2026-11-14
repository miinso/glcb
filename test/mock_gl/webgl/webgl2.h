// Mock of Emscripten's WebGL2-only entry points.
#pragma once
#include <GLES3/gl3.h>

#include <cstring>

// The browser's getBufferSubData. RB collects the destination arrays in the replay harness.
inline void glGetBufferSubData(GLenum target, GLintptr offset, GLsizeiptr size, void* data) {
    mockgl::log("gl.getBufferSubData(%u,%d,RB[RB.length]=new Uint8Array(%d));", target, int(offset), int(size));
    if (g_gl.readbackData.size() < size_t(offset + size)) g_gl.readbackData.resize(size_t(offset + size));
    std::memcpy(data, g_gl.readbackData.data() + offset, size_t(size));
}
