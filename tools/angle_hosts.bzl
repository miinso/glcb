"""Where the prebuilt ANGLE of @gl_boilerplate has been run."""

# Linux x86_64 (ANGLE's GLES renderer on Mesa llvmpipe, or a display's driver)
# and Windows x64 (Direct3D 11: a graphics card's, or the software rasterizer
# of a machine without one). A target that makes a real context is compatible
# with these and skipped elsewhere.
ANGLE_HOSTS = select({
    "//tools:linux_x86_64": [],
    "//tools:windows_x86_64": [],
    "//conditions:default": ["@platforms//:incompatible"],
})

# A target that the Windows ANGLE cannot run yet is compatible with the first
# of the two only.
ANGLE_ON_LINUX = select({
    "//tools:linux_x86_64": [],
    "//conditions:default": ["@platforms//:incompatible"],
})
