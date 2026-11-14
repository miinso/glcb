load("@rules_cc//cc:cc_library.bzl", "cc_library")

# Targets over miinso/gl-boilerplate's third_party tree. Its own BUILD files
# are removed on fetch (see MODULE.bazel): its glad2 target compiles gl.c and
# gles2.c into one library, and the two define the same symbols.

package(default_visibility = ["//visibility:public"])

LINUX = ["@platforms//os:linux"]

# Platform headers that both the EGL headers and the GLES loader include.
cc_library(
    name = "khr_headers",
    hdrs = [
        "third_party/glad2/include/EGL/eglplatform.h",
        "third_party/glad2/include/KHR/khrplatform.h",
    ],
    includes = ["third_party/glad2/include"],
)

# glad2 loader for GLES 3.x only. egl.c is here because gles2.c's built-in
# loader calls through it.
cc_library(
    name = "glad_gles",
    srcs = [
        "third_party/glad2/include/glad/egl.h",
        "third_party/glad2/src/egl.c",
        "third_party/glad2/src/gles2.c",
    ],
    hdrs = ["third_party/glad2/include/glad/gles2.h"],
    includes = ["third_party/glad2/include"],
    deps = [":khr_headers"],
)

# Prebuilt ANGLE. Both libraries are sources of one target on purpose: libEGL
# loads libGLESv2 from its own directory at run time, and Bazel gives every
# target its own directory for shared libraries.
#
# Linux x86_64 only for now: that is the one configuration this workspace has
# run.
cc_library(
    name = "angle",
    srcs = [
        "third_party/angle/libEGL.so",
        "third_party/angle/libGLESv2.so",
    ],
    hdrs = [
        "third_party/angle/include/EGL/egl.h",
        "third_party/angle/include/EGL/eglext.h",
        "third_party/angle/include/EGL/eglext_angle.h",
    ],
    includes = ["third_party/angle/include"],
    target_compatible_with = LINUX,
    deps = [":khr_headers"],
)
