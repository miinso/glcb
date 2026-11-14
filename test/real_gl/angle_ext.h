// angle_ext.h — ANGLE's side of glcb::ext::Api: request an extension, then
// call its entry points. Works on any context ANGLE made, WebGL-compatible
// or not; needs that context to be current.
#pragma once
#include "headless.h"

#include "glcb/ext_names.h"
#include "glcb/glcb.h"

#include <cstring>
#include <string>

namespace realgl {

namespace detail {

constexpr GLenum kRequestableExtensions = 0x93A8;     // GL_REQUESTABLE_EXTENSIONS_ANGLE
constexpr GLenum kNumRequestableExtensions = 0x93A9;  // GL_NUM_REQUESTABLE_EXTENSIONS_ANGLE

template <class Fn>
Fn proc(const char* name) {
    return reinterpret_cast<Fn>(eglGetProcAddress(name));
}

inline bool listed(GLenum list, GLenum count, const std::string& name) {
    GLint n = 0;
    glGetIntegerv(count, &n);
    for (GLint i = 0; i < n; ++i) {
        const GLubyte* entry = glGetStringi(list, GLuint(i));
        if (entry && name == reinterpret_cast<const char*>(entry)) return true;
    }
    return false;
}

// Entry points, looked up once per angleApi() call.
inline void (*multiDrawElements)(GLenum, const GLsizei*, GLenum, const void* const*, GLsizei) = nullptr;
inline void (*clipControl)(GLenum origin, GLenum depth) = nullptr;
inline void (*polygonOffsetClamp)(GLfloat, GLfloat, GLfloat) = nullptr;
inline void (*polygonMode)(GLenum face, GLenum mode) = nullptr;

}  // namespace detail

// Whether the current context has `nativeName` enabled.
inline bool hasExtension(const std::string& nativeName) {
    return detail::listed(GL_EXTENSIONS, GL_NUM_EXTENSIONS, nativeName);
}

// Whether the current context has `nativeName` on or would turn it on when asked.
inline bool offersExtension(const std::string& nativeName) {
    return hasExtension(nativeName) ||
           detail::listed(detail::kRequestableExtensions, detail::kNumRequestableExtensions, nativeName);
}

// glcb::ext::Api::enable for ANGLE: true if the extension is on, turning it on
// first when the context offers it on request.
inline bool angleEnable(const char* webglName) {
    const std::string name = glcb::nativeExtensionName(webglName);
    if (hasExtension(name)) return true;
    if (!detail::listed(detail::kRequestableExtensions, detail::kNumRequestableExtensions, name)) return false;
    const auto request = detail::proc<void (*)(const GLchar*)>("glRequestExtensionANGLE");
    if (!request) return false;
    request(name.c_str());
    return hasExtension(name);
}

inline glcb::ext::Api angleApi() {
    detail::multiDrawElements = detail::proc<decltype(detail::multiDrawElements)>("glMultiDrawElementsANGLE");
    detail::clipControl = detail::proc<decltype(detail::clipControl)>("glClipControlEXT");
    detail::polygonOffsetClamp = detail::proc<decltype(detail::polygonOffsetClamp)>("glPolygonOffsetClampEXT");
    detail::polygonMode = detail::proc<decltype(detail::polygonMode)>("glPolygonModeANGLE");

    glcb::ext::Api api;
    api.enable = angleEnable;
    if (detail::multiDrawElements)
        api.multiDrawElements = [](GLenum mode, const GLsizei* counts, GLenum type, const void* const* offsets, GLsizei n) {
            detail::multiDrawElements(mode, counts, type, offsets, n);
        };
    if (detail::clipControl)
        api.clipControl = [](bool zeroToOne) {
            detail::clipControl(0x8CA1 /* GL_LOWER_LEFT_EXT */,
                                zeroToOne ? 0x935F /* GL_ZERO_TO_ONE_EXT */ : 0x935E /* GL_NEGATIVE_ONE_TO_ONE_EXT */);
        };
    if (detail::polygonOffsetClamp)
        api.polygonOffsetClamp = [](float factor, float units, float clamp) { detail::polygonOffsetClamp(factor, units, clamp); };
    if (detail::polygonMode)
        api.polygonMode = [](bool line) {
            detail::polygonMode(GL_FRONT_AND_BACK, line ? 0x1B01 /* GL_LINE_ANGLE */ : 0x1B02 /* GL_FILL_ANGLE */);
        };
    return api;
}

}  // namespace realgl
