// Unit: glcb::nativeExtensionName, WebGL extension name -> the name a native
// GLES driver (ANGLE included) lists it under.
#include "glcb/ext_names.h"

#include <gtest/gtest.h>

namespace {

// Scenario: most extensions keep their name and gain the GL_ prefix
TEST(NativeExtensionName, PrefixesOrdinaryNames) {
    EXPECT_EQ(glcb::nativeExtensionName("EXT_clip_control"), "GL_EXT_clip_control");
    EXPECT_EQ(glcb::nativeExtensionName("EXT_depth_clamp"), "GL_EXT_depth_clamp");
    EXPECT_EQ(glcb::nativeExtensionName("EXT_polygon_offset_clamp"), "GL_EXT_polygon_offset_clamp");
    EXPECT_EQ(glcb::nativeExtensionName("EXT_color_buffer_float"), "GL_EXT_color_buffer_float");
    EXPECT_EQ(glcb::nativeExtensionName("EXT_float_blend"), "GL_EXT_float_blend");
    EXPECT_EQ(glcb::nativeExtensionName("OES_texture_float_linear"), "GL_OES_texture_float_linear");
}

// Scenario: WebGL-only extensions are ANGLE extensions natively
//   Then WEBGL_multi_draw is GL_ANGLE_multi_draw, and likewise polygon_mode
TEST(NativeExtensionName, WebGlVendorBecomesAngle) {
    EXPECT_EQ(glcb::nativeExtensionName("WEBGL_multi_draw"), "GL_ANGLE_multi_draw");
    EXPECT_EQ(glcb::nativeExtensionName("WEBGL_polygon_mode"), "GL_ANGLE_polygon_mode");
}

// Scenario: the WebGL2 flavour of the timer query drops its suffix
TEST(NativeExtensionName, DropsTheWebGl2Suffix) {
    EXPECT_EQ(glcb::nativeExtensionName("EXT_disjoint_timer_query_webgl2"), "GL_EXT_disjoint_timer_query");
}

// Scenario: a name that only contains "webgl2" in the middle is left alone
TEST(NativeExtensionName, OnlyATrailingSuffixIsDropped) {
    EXPECT_EQ(glcb::nativeExtensionName("EXT_webgl2_like_thing"), "GL_EXT_webgl2_like_thing");
}

// Scenario: a name shorter than the suffix is only prefixed
TEST(NativeExtensionName, ShortNamesAreOnlyPrefixed) {
    EXPECT_EQ(glcb::nativeExtensionName("OES_x"), "GL_OES_x");
    EXPECT_EQ(glcb::nativeExtensionName(""), "GL_");
}

}  // namespace
