// angle.h — the extension table for a context made by ANGLE: the desktop
// target. ANGLE keeps an optional extension off until it is requested, as a
// browser does, and hands out the entry points through the loader the
// application already has.
//
//     glcb::Device dev(glcb::angle::api(eglGetProcAddress));   // or glfwGetProcAddress
//
// Needs the context to be current. The entry points found by the last api()
// call are kept for the process, as glcb::ext::Api holds plain function pointers.
#pragma once

#include <GLES3/gl3.h>

#include "ext_names.h"
#include "glcb.h"

#include <cassert>
#include <string>

namespace glcb {
namespace angle {

// What a loader returns, and the loader itself: eglGetProcAddress and
// glfwGetProcAddress both have this shape.
using Proc = void (*)();
using Loader = Proc (*)(const char* name);

namespace detail {

constexpr GLenum kRequestableExtensions = 0x93A8;     // GL_REQUESTABLE_EXTENSIONS_ANGLE
constexpr GLenum kNumRequestableExtensions = 0x93A9;  // GL_NUM_REQUESTABLE_EXTENSIONS_ANGLE
constexpr GLenum kLowerLeft = 0x8CA1;                 // GL_LOWER_LEFT_EXT
constexpr GLenum kNegativeOneToOne = 0x935E;          // GL_NEGATIVE_ONE_TO_ONE_EXT
constexpr GLenum kZeroToOne = 0x935F;                 // GL_ZERO_TO_ONE_EXT
constexpr GLenum kLine = 0x1B01;                      // GL_LINE_ANGLE
constexpr GLenum kFill = 0x1B02;                      // GL_FILL_ANGLE

// The entry points whose signature is not the one glcb::ext::Api takes.
struct EntryPoints {
    void (*requestExtension)(const GLchar* name) = nullptr;
    void (*clipControl)(GLenum origin, GLenum depth) = nullptr;
    void (*polygonMode)(GLenum face, GLenum mode) = nullptr;
};
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): kept for the process, see the file comment
inline EntryPoints g_entry;

inline bool listed(GLenum list, GLenum count, const std::string& name) {
    GLint n = 0;
    glGetIntegerv(count, &n);
    for (GLint i = 0; i < n; ++i) {  // below the count GL always has a string
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): GL strings are unsigned chars
        if (name == reinterpret_cast<const char*>(glGetStringi(list, GLuint(i)))) return true;
    }
    return false;
}

template <class Fn>
Fn proc(Loader load, const char* name) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): a loader has one return type for every entry point
    return reinterpret_cast<Fn>(load(name));
}

}  // namespace detail

// Whether the current context has the extension on, by its native name.
inline bool has(const std::string& nativeName) { return detail::listed(GL_EXTENSIONS, GL_NUM_EXTENSIONS, nativeName); }

// Whether the current context has it on or would turn it on when asked.
inline bool offers(const std::string& nativeName) {
    return has(nativeName) ||
           detail::listed(detail::kRequestableExtensions, detail::kNumRequestableExtensions, nativeName);
}

// glcb::ext::Api::enable: true if the extension is on, after asking ANGLE for
// it where the context offers it on request.
inline bool enable(const char* webglName) {
    const std::string name = nativeExtensionName(webglName);
    if (has(name)) return true;
    if (!detail::g_entry.requestExtension || !offers(name)) return false;
    detail::g_entry.requestExtension(name.c_str());
    return has(name);
}

// The table for the current context, its entry points looked up through `load`.
inline ext::Api api(Loader load) {
    assert(load && "angle::api needs the application's loader");
    detail::EntryPoints& entry = detail::g_entry;
    entry.requestExtension = detail::proc<decltype(entry.requestExtension)>(load, "glRequestExtensionANGLE");
    entry.clipControl = detail::proc<decltype(entry.clipControl)>(load, "glClipControlEXT");
    entry.polygonMode = detail::proc<decltype(entry.polygonMode)>(load, "glPolygonModeANGLE");

    ext::Api api;
    api.enable = enable;
    api.multiDrawElements = detail::proc<decltype(api.multiDrawElements)>(load, "glMultiDrawElementsANGLE");
    api.polygonOffsetClamp = detail::proc<decltype(api.polygonOffsetClamp)>(load, "glPolygonOffsetClampEXT");
    if (entry.clipControl)
        api.clipControl = [](bool zeroToOne) {
            detail::g_entry.clipControl(detail::kLowerLeft, zeroToOne ? detail::kZeroToOne : detail::kNegativeOneToOne);
        };
    if (entry.polygonMode)
        api.polygonMode = [](bool line) {
            detail::g_entry.polygonMode(GL_FRONT_AND_BACK, line ? detail::kLine : detail::kFill);
        };
    return api;
}

}  // namespace angle
}  // namespace glcb
