// Unit: realgl attribute lists, the EGL key/value arrays a headless ANGLE
// context is requested with. No context is created here.
#include "test/real_gl/egl_attribs.h"

#include <gtest/gtest.h>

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
TEST(EglAttribs, ListsAreTerminatedPairs) {
    EXPECT_TRUE(isTerminatedPairs(realgl::displayAttribs(realgl::Backend::NativeEgl)));
    EXPECT_TRUE(isTerminatedPairs(realgl::displayAttribs(realgl::Backend::Default)));
    EXPECT_TRUE(isTerminatedPairs(realgl::configAttribs()));
    EXPECT_TRUE(isTerminatedPairs(realgl::contextAttribs(true)));
    EXPECT_TRUE(isTerminatedPairs(realgl::contextAttribs(false)));
    EXPECT_TRUE(isTerminatedPairs(realgl::pbufferAttribs(64, 32)));
}

// Scenario: the headless backend is ANGLE's GLES renderer on the system EGL
//   Then the display asks for platform type OPENGLES and device type EGL
TEST(EglAttribs, NativeEglBackendSelectsGlesOnSystemEgl) {
    const auto attribs = realgl::displayAttribs(realgl::Backend::NativeEgl);
    EXPECT_EQ(valueOf(attribs, EGL_PLATFORM_ANGLE_TYPE_ANGLE), EGL_PLATFORM_ANGLE_TYPE_OPENGLES_ANGLE);
    EXPECT_EQ(valueOf(attribs, EGL_PLATFORM_ANGLE_DEVICE_TYPE_ANGLE), EGL_PLATFORM_ANGLE_DEVICE_TYPE_EGL_ANGLE);
}

// Scenario: the default backend leaves the choice to ANGLE
//   Then the display list is empty apart from the terminator
TEST(EglAttribs, DefaultBackendAsksForNothing) {
    EXPECT_EQ(realgl::displayAttribs(realgl::Backend::Default).size(), 1u);
}

// Scenario: the config can host a GLES 3 pbuffer with depth
TEST(EglAttribs, ConfigIsEs3PbufferWithDepth) {
    const auto attribs = realgl::configAttribs();
    EXPECT_EQ(valueOf(attribs, EGL_RENDERABLE_TYPE), EGL_OPENGL_ES3_BIT);
    EXPECT_EQ(valueOf(attribs, EGL_SURFACE_TYPE), EGL_PBUFFER_BIT);
    EXPECT_EQ(valueOf(attribs, EGL_DEPTH_SIZE), 24);
    EXPECT_EQ(valueOf(attribs, EGL_ALPHA_SIZE), 8);
}

// Scenario: a WebGL2-equivalent context
//   Then it is ES 3.0 with ANGLE's WebGL compatibility switched on
TEST(EglAttribs, WebGlContextIsEs30WithCompatibility) {
    const auto attribs = realgl::contextAttribs(true);
    EXPECT_EQ(valueOf(attribs, EGL_CONTEXT_MAJOR_VERSION), 3);
    EXPECT_EQ(valueOf(attribs, EGL_CONTEXT_MINOR_VERSION), 0);
    EXPECT_EQ(valueOf(attribs, EGL_CONTEXT_WEBGL_COMPATIBILITY_ANGLE), EGL_TRUE);
}

// Scenario: a plain GLES 3.0 context
//   Then the WebGL compatibility key is not present at all
TEST(EglAttribs, PlainContextOmitsWebGlCompatibility) {
    const auto attribs = realgl::contextAttribs(false);
    EXPECT_EQ(valueOf(attribs, EGL_CONTEXT_MAJOR_VERSION), 3);
    EXPECT_EQ(valueOf(attribs, EGL_CONTEXT_WEBGL_COMPATIBILITY_ANGLE, -1), -1);
}

// Scenario: the off-screen surface has the requested size
TEST(EglAttribs, PbufferCarriesItsSize) {
    const auto attribs = realgl::pbufferAttribs(64, 32);
    EXPECT_EQ(valueOf(attribs, EGL_WIDTH), 64);
    EXPECT_EQ(valueOf(attribs, EGL_HEIGHT), 32);
}

}  // namespace
