// Mock of the Emscripten WebGL context API: extension enabling only.
#pragma once
#include <GLES3/gl3.h>
#include <cstring>

typedef int EMSCRIPTEN_WEBGL_CONTEXT_HANDLE;
inline EMSCRIPTEN_WEBGL_CONTEXT_HANDLE emscripten_webgl_get_current_context() { return 1; }
// As in a browser, a name the context does not know is not there. The
// extensions that have an enable call of their own are only reachable through
// it, so a device that takes this path for one of them loses the capability.
inline bool emscripten_webgl_enable_extension(EMSCRIPTEN_WEBGL_CONTEXT_HANDLE, const char* name) {
    if (!std::strcmp(name, "EXT_depth_clamp")) return g_gl.depthClamp;
    if (!std::strcmp(name, "EXT_disjoint_timer_query_webgl2")) return g_gl.timerQuery;
    if (!std::strcmp(name, "EXT_color_buffer_float")) return g_gl.colorBufferFloat;
    if (!std::strcmp(name, "EXT_float_blend")) return g_gl.floatBlend;
    if (!std::strcmp(name, "OES_texture_float_linear")) return g_gl.textureFloatLinear;
    return false;
}
inline bool emscripten_webgl_enable_WEBGL_multi_draw(EMSCRIPTEN_WEBGL_CONTEXT_HANDLE) { return g_gl.multiDraw; }
inline bool emscripten_webgl_enable_EXT_clip_control(EMSCRIPTEN_WEBGL_CONTEXT_HANDLE) { return g_gl.clipControl; }
inline bool emscripten_webgl_enable_EXT_polygon_offset_clamp(EMSCRIPTEN_WEBGL_CONTEXT_HANDLE) { return g_gl.polygonOffsetClamp; }
inline bool emscripten_webgl_enable_WEBGL_polygon_mode(EMSCRIPTEN_WEBGL_CONTEXT_HANDLE) { return g_gl.polygonMode; }
