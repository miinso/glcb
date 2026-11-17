// headless.h — an off-screen GLES 3.0 context on ANGLE, for tests.
#pragma once
#include "egl_attribs.h"

#include <GLES3/gl3.h>

#include <cstring>
#include <string>

namespace realgl {

// Creates the context in the constructor and makes it current on the calling
// thread. With `webglCompatible`, ANGLE applies WebGL2's validation rules.
// Check ok() before issuing GL calls; error() says which step failed.
class Headless {
public:
    explicit Headless(bool webglCompatible = true, int width = 64, int height = 64) {
        for (const Backend backend : {Backend::NativeEgl, Backend::Default}) {
            if (create(backend, webglCompatible, width, height)) return;
            destroy();
        }
    }
    // On one backend or not at all, for a program that was asked to draw with
    // a driver by name: no falling back to another.
    Headless(Backend backend, bool webglCompatible, int width, int height) {
        create(backend, webglCompatible, width, height);  // what a failure leaves, the destructor takes down
    }
    ~Headless() { destroy(); }
    Headless(const Headless&) = delete;
    Headless& operator=(const Headless&) = delete;
    Headless(Headless&&) = delete;
    Headless& operator=(Headless&&) = delete;

    [[nodiscard]] bool ok() const { return context_ != EGL_NO_CONTEXT; }
    [[nodiscard]] const std::string& error() const { return error_; }

private:
    bool fail(const char* step) {
        error_ += std::string(step) + " failed (EGL error " + std::to_string(eglGetError()) + "); ";
        return false;
    }

    bool create(Backend backend, bool webglCompatible, int width, int height) {
#if REALGL_GLAD_EGL
        // libEGL by name, from where the system looks for libraries: on
        // Windows, beside the program first. With no display yet, glad takes
        // the library for EGL 1.0 and leaves out what came later, and the way
        // to ANGLE's displays came with 1.5: that one is asked for by name.
        if (!gladLoaderLoadEGL(EGL_NO_DISPLAY)) {
            error_ += "libEGL could not be loaded; ";
            return false;
        }
        if (!eglGetPlatformDisplay)
            eglGetPlatformDisplay =
                reinterpret_cast<PFNEGLGETPLATFORMDISPLAYPROC>(eglGetProcAddress("eglGetPlatformDisplay"));
        if (!eglGetPlatformDisplay) {
            error_ += "this libEGL has no eglGetPlatformDisplay; ";
            return false;
        }
#endif
        display_ = eglGetPlatformDisplay(EGL_PLATFORM_ANGLE_ANGLE, EGL_DEFAULT_DISPLAY, displayAttribs(backend).data());
        if (display_ == EGL_NO_DISPLAY || !eglInitialize(display_, nullptr, nullptr)) {
            display_ = EGL_NO_DISPLAY;
            return fail("eglInitialize");
        }
        EGLConfig config = nullptr;
        EGLint matches = 0;
        if (!eglChooseConfig(display_, configAttribs().data(), &config, 1, &matches) || matches == 0)
            return fail("eglChooseConfig");
        surface_ = eglCreatePbufferSurface(display_, config, pbufferAttribs(width, height).data());
        if (surface_ == EGL_NO_SURFACE) return fail("eglCreatePbufferSurface");
        context_ = eglCreateContext(display_, config, EGL_NO_CONTEXT, contextAttribs(webglCompatible).data());
        if (context_ == EGL_NO_CONTEXT) return fail("eglCreateContext");
        if (!eglMakeCurrent(display_, surface_, surface_, context_)) return fail("eglMakeCurrent");
        if (!gladLoadGLES2(reinterpret_cast<GLADloadfunc>(eglGetProcAddress))) return fail("gladLoadGLES2");
        error_.clear();
        return true;
    }

    void destroy() {
        if (display_ == EGL_NO_DISPLAY) return;
        eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        if (context_ != EGL_NO_CONTEXT) eglDestroyContext(display_, context_);
        if (surface_ != EGL_NO_SURFACE) eglDestroySurface(display_, surface_);
        eglTerminate(display_);
        display_ = EGL_NO_DISPLAY;
        context_ = EGL_NO_CONTEXT;
        surface_ = EGL_NO_SURFACE;
    }

    EGLDisplay display_ = EGL_NO_DISPLAY;
    EGLSurface surface_ = EGL_NO_SURFACE;
    EGLContext context_ = EGL_NO_CONTEXT;
    std::string error_;
};

}  // namespace realgl
