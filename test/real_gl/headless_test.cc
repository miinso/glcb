// Feature: a headless context on the backend that was asked for. The default
// context tries the backends that work without a display in turn; a
// benchmark that names one must get that one or nothing.
#include "test/real_gl/headless.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdlib>
#include <string>

namespace {

using ::testing::HasSubstr;
using ::testing::Not;

// Scenario: a context asked for on the system EGL is ANGLE's GLES renderer
//   Given the backend that needs no display
//   When a context is made on it alone
//   Then there is one, and its renderer is ANGLE on an OpenGL ES driver
TEST(Headless, AContextOnTheSystemEglIsAnglesGlesRenderer) {
    // Given
    const realgl::Backend backend = realgl::Backend::NativeEgl;
    // When
    const realgl::Headless context(backend, /*webglCompatible=*/true, 64, 64);
    // Then
    ASSERT_TRUE(context.ok()) << context.error();
    const std::string renderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    EXPECT_THAT(renderer, HasSubstr("ANGLE"));
    EXPECT_THAT(renderer, HasSubstr("OpenGL ES"));
}

// Scenario: a backend that cannot start gives no context, and no other backend's
//   Given a machine with no display to open, where the desktop OpenGL driver cannot be reached
//   When a context is made on the OpenGL backend alone
//   Then there is none, and the error names the step that failed
//   And a context on the system EGL can still be made afterwards
TEST(Headless, ABackendThatCannotStartGivesNoContext) {
    // Given
    unsetenv("DISPLAY");
    unsetenv("WAYLAND_DISPLAY");
    // When
    const realgl::Headless context(realgl::Backend::OpenGl, /*webglCompatible=*/true, 64, 64);
    // Then
    EXPECT_FALSE(context.ok());
    EXPECT_THAT(context.error(), HasSubstr("eglInitialize failed"));
    const realgl::Headless after(realgl::Backend::NativeEgl, /*webglCompatible=*/true, 64, 64);
    EXPECT_TRUE(after.ok()) << after.error();
}

// Scenario: the context a suite makes without naming a backend still falls back
//   Given a machine with no display
//   When a context is made with no backend named
//   Then there is one: the first backend that starts
TEST(Headless, AContextWithNoBackendNamedTakesTheFirstThatStarts) {
    // Given
    unsetenv("DISPLAY");
    // When
    const realgl::Headless context(/*webglCompatible=*/true, 64, 64);
    // Then
    EXPECT_TRUE(context.ok()) << context.error();
    EXPECT_THAT(context.error(), Not(HasSubstr("failed")));
}

}  // namespace
