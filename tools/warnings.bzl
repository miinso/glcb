"""The warnings every suite and benchmark is compiled with."""

# GCC and Clang take the first four. MSVC knows none of them by those names
# (and reads -Wall as every warning it has, its own headers' included), so it
# gets its usual level instead.
WARNINGS = select({
    "@platforms//os:windows": ["/W3"],
    "//conditions:default": [
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Wshadow",
    ],
})
