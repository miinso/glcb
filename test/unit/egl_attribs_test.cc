// Unit: realgl attribute lists, the EGL key/value arrays a headless ANGLE
// context is requested with. No context is created here.
#include "test/real_gl/egl_attribs.h"

#include <gtest/gtest.h>

#include <optional>
#include <string>
#include <vector>

namespace {

// Value stored for `key` in a key/value list, or `missing` if the key is absent.
template <class T>
long long valueOf(const std::vector<T>& list, long long key, long long missing = -1) {
    for (size_t i = 0; i + 1 < list.size(); i += 2)
        if (static_cast<long long>(list[i]) == key) return static_cast<long long>(list[i + 1]);
    return missing;
}

// A list EGL can walk: pairs, then a single EGL_NONE.
template <class T>
bool isTerminatedPairs(const std::vector<T>& list) {
    return list.size() % 2 == 1 && list.back() == EGL_NONE;
}

// Scenario: every list is key/value pairs closed by EGL_NONE
//   Given the display lists of two backends, the config list, both context lists and a pbuffer list
//   When each is listed
//   Then it is pairs followed by a single EGL_NONE
TEST(EglAttribs, ListsAreTerminatedPairs) {
    // Given / When / Then
    EXPECT_TRUE(isTerminatedPairs(realgl::displayAttribs(realgl::Backend::NativeEgl)));
    EXPECT_TRUE(isTerminatedPairs(realgl::displayAttribs(realgl::Backend::Default)));
    EXPECT_TRUE(isTerminatedPairs(realgl::configAttribs()));
    EXPECT_TRUE(isTerminatedPairs(realgl::contextAttribs(true)));
    EXPECT_TRUE(isTerminatedPairs(realgl::contextAttribs(false)));
    EXPECT_TRUE(isTerminatedPairs(realgl::pbufferAttribs(64, 32)));
}

// Scenario: the headless backend is ANGLE's GLES renderer on the system EGL
//   Given the backend that needs no display
//   When its display attributes are listed
//   Then the display asks for platform type OPENGLES and device type EGL
TEST(EglAttribs, NativeEglBackendSelectsGlesOnSystemEgl) {
    // Given / When
    const auto attribs = realgl::displayAttribs(realgl::Backend::NativeEgl);
    // Then
    EXPECT_EQ(valueOf(attribs, EGL_PLATFORM_ANGLE_TYPE_ANGLE), EGL_PLATFORM_ANGLE_TYPE_OPENGLES_ANGLE);
    EXPECT_EQ(valueOf(attribs, EGL_PLATFORM_ANGLE_DEVICE_TYPE_ANGLE), EGL_PLATFORM_ANGLE_DEVICE_TYPE_EGL_ANGLE);
}

// Scenario: the default backend leaves the choice to ANGLE
//   Given the default backend
//   When its display attributes are listed
//   Then the display list is empty apart from the terminator
TEST(EglAttribs, DefaultBackendAsksForNothing) {
    // Given / When
    const auto attribs = realgl::displayAttribs(realgl::Backend::Default);
    // Then
    EXPECT_EQ(attribs.size(), 1u);
}

// Scenario: the OpenGL backend is ANGLE on the desktop OpenGL driver
//   Given the backend a benchmark asks for to draw with a card's OpenGL driver
//   When its display attributes are listed
//   Then they ask for platform type OPENGL and for nothing else: the device is ANGLE's to pick
TEST(EglAttribs, OpenGlBackendSelectsTheDesktopDriver) {
    // Given
    const realgl::Backend backend = realgl::Backend::OpenGl;
    // When
    const auto attribs = realgl::displayAttribs(backend);
    // Then
    EXPECT_TRUE(isTerminatedPairs(attribs));
    EXPECT_EQ(valueOf(attribs, EGL_PLATFORM_ANGLE_TYPE_ANGLE), EGL_PLATFORM_ANGLE_TYPE_OPENGL_ANGLE);
    EXPECT_EQ(attribs.size(), 3u);
}

// Scenario: a backend is asked for by name
//   Given the name "gl"
//   When the backend of that name is looked up
//   Then it is the OpenGL backend
TEST(EglAttribs, GlNamesTheOpenGlBackend) {
    // Given
    const std::string name = "gl";
    // When
    const std::optional<realgl::Backend> backend = realgl::backendNamed(name);
    // Then
    ASSERT_TRUE(backend.has_value());
    EXPECT_EQ(*backend, realgl::Backend::OpenGl);
}

// Scenario: the backend that needs no display has a name too
//   Given the name "gles"
//   When the backend of that name is looked up
//   Then it is ANGLE's GLES renderer on the system EGL, the one a machine without a card can start
TEST(EglAttribs, GlesNamesTheSystemEglBackend) {
    // Given
    const std::string name = "gles";
    // When
    const std::optional<realgl::Backend> backend = realgl::backendNamed(name);
    // Then
    ASSERT_TRUE(backend.has_value());
    EXPECT_EQ(*backend, realgl::Backend::NativeEgl);
}

// Scenario: a name that is no backend's names none
//   Given a backend this program cannot ask for, the same name in capitals, a longer one and no name at all
//   When each is looked up
//   Then none is a backend: a run on the wrong driver must not start
TEST(EglAttribs, AnUnknownNameIsNoBackend) {
    // Given
    const std::vector<std::string> names = {"vulkan", "GL", "gl3", "opengl", "gle", ""};
    // When / Then
    for (const std::string& name : names) EXPECT_FALSE(realgl::backendNamed(name).has_value()) << name;
}

// Scenario: the config can host a GLES 3 pbuffer with depth
//   Given the framebuffer config a headless context asks for
//   When its attributes are listed
//   Then they ask for a GLES 3 renderable pbuffer surface with 24 bits of depth and 8 of alpha
TEST(EglAttribs, ConfigIsEs3PbufferWithDepth) {
    // Given / When
    const auto attribs = realgl::configAttribs();
    // Then
    EXPECT_EQ(valueOf(attribs, EGL_RENDERABLE_TYPE), EGL_OPENGL_ES3_BIT);
    EXPECT_EQ(valueOf(attribs, EGL_SURFACE_TYPE), EGL_PBUFFER_BIT);
    EXPECT_EQ(valueOf(attribs, EGL_DEPTH_SIZE), 24);
    EXPECT_EQ(valueOf(attribs, EGL_ALPHA_SIZE), 8);
}

// Scenario: a WebGL2-equivalent context
//   Given a context that is to validate as WebGL2 does
//   When its attributes are listed
//   Then it is ES 3.0 with ANGLE's WebGL compatibility switched on
TEST(EglAttribs, WebGlContextIsEs30WithCompatibility) {
    // Given / When
    const auto attribs = realgl::contextAttribs(true);
    // Then
    EXPECT_EQ(valueOf(attribs, EGL_CONTEXT_MAJOR_VERSION), 3);
    EXPECT_EQ(valueOf(attribs, EGL_CONTEXT_MINOR_VERSION), 0);
    EXPECT_EQ(valueOf(attribs, EGL_CONTEXT_WEBGL_COMPATIBILITY_ANGLE), EGL_TRUE);
}

// Scenario: a plain GLES 3.0 context
//   Given a context that is not to validate as WebGL2 does
//   When its attributes are listed
//   Then the WebGL compatibility key is not present at all
TEST(EglAttribs, PlainContextOmitsWebGlCompatibility) {
    // Given / When
    const auto attribs = realgl::contextAttribs(false);
    // Then
    EXPECT_EQ(valueOf(attribs, EGL_CONTEXT_MAJOR_VERSION), 3);
    EXPECT_EQ(valueOf(attribs, EGL_CONTEXT_WEBGL_COMPATIBILITY_ANGLE, -1), -1);
}

// Scenario: the off-screen surface has the requested size
//   Given an off-screen surface asked for at 64 by 32
//   When its attributes are listed
//   Then they carry width 64 and height 32
TEST(EglAttribs, PbufferCarriesItsSize) {
    // Given / When
    const auto attribs = realgl::pbufferAttribs(64, 32);
    // Then
    EXPECT_EQ(valueOf(attribs, EGL_WIDTH), 64);
    EXPECT_EQ(valueOf(attribs, EGL_HEIGHT), 32);
}

}  // namespace
