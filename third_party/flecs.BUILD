load("@rules_cc//cc:cc_library.bzl", "cc_library")

# Flecs is not in the Bazel Central Registry; build its amalgamated distribution.
cc_library(
    name = "flecs",
    srcs = ["distr/flecs.c"],
    hdrs = ["distr/flecs.h"],
    includes = ["distr"],
    linkopts = select({
        "@platforms//os:emscripten": [],
        "@platforms//os:windows": [],  # flecs.c names its libraries to MSVC's linker itself
        "//conditions:default": ["-lpthread"],
    }),
    visibility = ["//visibility:public"],
)
