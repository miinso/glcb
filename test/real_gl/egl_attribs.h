// egl_attribs.h — the EGL attribute lists for a headless ANGLE context.
// Pure data: nothing here talks to EGL.
//
// REALGL_GLAD_EGL: the EGL names are glad's, pointers that realgl::Headless
// fills by loading libEGL at run time, for a platform with no library to link
// against (Windows: the prebuilt ANGLE is two DLLs). glad's header and
// <EGL/egl.h> cannot share a file, so only ANGLE's own constants come from
// its headers then.
#pragma once
#if REALGL_GLAD_EGL
#include <glad/egl.h>

#include <EGL/eglext_angle.h>
#else
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <EGL/eglext_angle.h>
#endif

#include <optional>
#include <string>
#include <vector>

namespace realgl {

enum class Backend {
    NativeEgl,  // ANGLE's GLES renderer on the system EGL: works without a display (Mesa llvmpipe)
    Default,    // whatever ANGLE picks for the platform (D3D11, Metal, ...)
    OpenGl,     // ANGLE on the desktop OpenGL driver: on Windows, the card's own instead of Direct3D 11
};

// The backend a program is asked for by name (--angle_backend=gl), or none
// if the name is not one: a program then stops instead of drawing with a
// driver that was not asked for. "gles" is the one that needs no display.
inline std::optional<Backend> backendNamed(const std::string& name) {
    if (name == "gl") return Backend::OpenGl;
    if (name == "gles") return Backend::NativeEgl;
    return std::nullopt;
}

inline std::vector<EGLAttrib> displayAttribs(Backend backend) {
    if (backend == Backend::NativeEgl)
        return {EGL_PLATFORM_ANGLE_TYPE_ANGLE, EGL_PLATFORM_ANGLE_TYPE_OPENGLES_ANGLE,
                EGL_PLATFORM_ANGLE_DEVICE_TYPE_ANGLE, EGL_PLATFORM_ANGLE_DEVICE_TYPE_EGL_ANGLE,
                EGL_NONE};
    if (backend == Backend::OpenGl) return {EGL_PLATFORM_ANGLE_TYPE_ANGLE, EGL_PLATFORM_ANGLE_TYPE_OPENGL_ANGLE, EGL_NONE};
    return {EGL_NONE};
}

inline std::vector<EGLint> configAttribs() {
    return {EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
            EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
            EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
            EGL_DEPTH_SIZE, 24,
            EGL_NONE};
}

// GLES 3.0. With `webglCompatible`, ANGLE validates like a WebGL2 context:
// the stricter rules (buffer double binding, uniform range sizes, ...) and
// extensions that have to be requested before use.
inline std::vector<EGLint> contextAttribs(bool webglCompatible) {
    std::vector<EGLint> attribs = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 0};
    if (webglCompatible) {
        attribs.push_back(EGL_CONTEXT_WEBGL_COMPATIBILITY_ANGLE);
        attribs.push_back(EGL_TRUE);
    }
    attribs.push_back(EGL_NONE);
    return attribs;
}

inline std::vector<EGLint> pbufferAttribs(int width, int height) {
    return {EGL_WIDTH, width, EGL_HEIGHT, height, EGL_NONE};
}

}  // namespace realgl
