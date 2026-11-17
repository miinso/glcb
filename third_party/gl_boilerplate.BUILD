load("@rules_cc//cc:cc_import.bzl", "cc_import")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

# Targets over miinso/gl-boilerplate's third_party tree. Its own BUILD files
# are removed on fetch (see MODULE.bazel): its glad2 target compiles gl.c and
# gles2.c into one library, and the two define the same symbols.

package(default_visibility = ["//visibility:public"])

# Where the prebuilt ANGLE has been run: Linux x86_64, and Windows x64 for the
# benchmark program.
ANGLE_HOSTS = select({
    "@platforms//os:linux": [],
    "@platforms//os:windows": [],
    "//conditions:default": ["@platforms//:incompatible"],
})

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
# loader calls through it, and because it can load libEGL at run time, which
# is how a Windows program reaches it (see :angle).
cc_library(
    name = "glad_gles",
    srcs = [
        "third_party/glad2/src/egl.c",
        "third_party/glad2/src/gles2.c",
    ],
    hdrs = [
        "third_party/glad2/include/glad/egl.h",
        "third_party/glad2/include/glad/gles2.h",
    ],
    includes = ["third_party/glad2/include"],
    deps = [":khr_headers"],
)

# Prebuilt ANGLE. On Linux both libraries are sources of one target on
# purpose: libEGL loads libGLESv2 from its own directory at run time, and Bazel
# gives every target its own directory for shared libraries.
#
# On Windows there are only the DLLs, no import library to link against, so
# they are attached the way miinso/simpac attaches them: imported, which makes
# Bazel copy them beside every program that depends on this target, and
# loaded by the program at run time (glad's gladLoaderLoadEGL looks for
# libEGL.dll beside the program first).
cc_library(
    name = "angle",
    srcs = select({
        "@platforms//os:linux": [
            "third_party/angle/libEGL.so",
            "third_party/angle/libGLESv2.so",
        ],
        "//conditions:default": [],
    }),
    hdrs = [
        "third_party/angle/include/EGL/egl.h",
        "third_party/angle/include/EGL/eglext.h",
        "third_party/angle/include/EGL/eglext_angle.h",
    ],
    includes = ["third_party/angle/include"],
    target_compatible_with = ANGLE_HOSTS,
    deps = [":khr_headers"] + select({
        "@platforms//os:windows": [
            ":angle_egl_dll",
            ":angle_gles_dll",
        ],
        "//conditions:default": [],
    }),
)

cc_import(
    name = "angle_egl_dll",
    shared_library = "third_party/angle/libEGL.dll",
    target_compatible_with = ["@platforms//os:windows"],
)

cc_import(
    name = "angle_gles_dll",
    shared_library = "third_party/angle/libGLESv2.dll",
    target_compatible_with = ["@platforms//os:windows"],
)
