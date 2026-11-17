// Unit: the names of the optional extensions. glcb::webglExtensionName gives
// the name a WebGL2 context lists an extension under; glcb::nativeExtensionName
// turns that into the name a native GLES driver (ANGLE included) uses.
#include "glcb/ext_names.h"

#include <gtest/gtest.h>

#include <set>
#include <string>

namespace {

// Scenario: every optional extension goes by its WebGL registry name
//   Given the extensions the device can use
//   When each is asked for its name
//   Then each is named as the WebGL extension registry spells it
TEST(WebGlExtensionName, IsTheRegistryName) {
    // Given / When / Then
    using glcb::Extension;
    EXPECT_STREQ(glcb::webglExtensionName(Extension::MultiDraw), "WEBGL_multi_draw");
    EXPECT_STREQ(glcb::webglExtensionName(Extension::ClipControl), "EXT_clip_control");
    EXPECT_STREQ(glcb::webglExtensionName(Extension::PolygonOffsetClamp), "EXT_polygon_offset_clamp");
    EXPECT_STREQ(glcb::webglExtensionName(Extension::PolygonMode), "WEBGL_polygon_mode");
    EXPECT_STREQ(glcb::webglExtensionName(Extension::DepthClamp), "EXT_depth_clamp");
    EXPECT_STREQ(glcb::webglExtensionName(Extension::TimerQuery), "EXT_disjoint_timer_query_webgl2");
    EXPECT_STREQ(glcb::webglExtensionName(Extension::ColorBufferFloat), "EXT_color_buffer_float");
    EXPECT_STREQ(glcb::webglExtensionName(Extension::FloatBlend), "EXT_float_blend");
    EXPECT_STREQ(glcb::webglExtensionName(Extension::TextureFloatLinear), "OES_texture_float_linear");
}

// Scenario: the list of optional extensions has no gap and no duplicate
//   Given the number of optional extensions
//   When each of them is asked for its name
//   Then there are nine different names
TEST(WebGlExtensionName, EveryExtensionHasItsOwnName) {
    // Given
    ASSERT_EQ(glcb::kExtensionCount, 9u);

    // When
    std::set<std::string> names;
    for (size_t i = 0; i < glcb::kExtensionCount; ++i) names.insert(glcb::webglExtensionName(glcb::Extension(i)));

    // Then
    EXPECT_EQ(names.size(), 9u);
}

// Scenario: most extensions keep their name and gain the GL_ prefix
//   Given the WebGL names of extensions a native driver knows by the same name
//   When each is turned into its native name
//   Then it is the same name behind GL_
TEST(NativeExtensionName, PrefixesOrdinaryNames) {
    // Given / When / Then
    EXPECT_EQ(glcb::nativeExtensionName("EXT_clip_control"), "GL_EXT_clip_control");
    EXPECT_EQ(glcb::nativeExtensionName("EXT_depth_clamp"), "GL_EXT_depth_clamp");
    EXPECT_EQ(glcb::nativeExtensionName("EXT_polygon_offset_clamp"), "GL_EXT_polygon_offset_clamp");
    EXPECT_EQ(glcb::nativeExtensionName("EXT_color_buffer_float"), "GL_EXT_color_buffer_float");
    EXPECT_EQ(glcb::nativeExtensionName("EXT_float_blend"), "GL_EXT_float_blend");
    EXPECT_EQ(glcb::nativeExtensionName("OES_texture_float_linear"), "GL_OES_texture_float_linear");
}

// Scenario: WebGL-only extensions are ANGLE extensions natively
//   Given the two extensions WebGL lists under its own vendor, multi_draw and polygon_mode
//   When each is turned into its native name
//   Then WEBGL_multi_draw is GL_ANGLE_multi_draw, and likewise polygon_mode
TEST(NativeExtensionName, WebGlVendorBecomesAngle) {
    // Given / When / Then
    EXPECT_EQ(glcb::nativeExtensionName("WEBGL_multi_draw"), "GL_ANGLE_multi_draw");
    EXPECT_EQ(glcb::nativeExtensionName("WEBGL_polygon_mode"), "GL_ANGLE_polygon_mode");
}

// Scenario: the WebGL2 flavour of the timer query drops its suffix
//   Given the timer query's WebGL name, which ends in _webgl2
//   When it is turned into its native name
//   Then the suffix is gone and GL_ is in front
TEST(NativeExtensionName, DropsTheWebGl2Suffix) {
    // Given / When / Then
    EXPECT_EQ(glcb::nativeExtensionName("EXT_disjoint_timer_query_webgl2"), "GL_EXT_disjoint_timer_query");
}

// Scenario: a name that only contains "webgl2" in the middle is left alone
//   Given a name with "webgl2" in the middle and something else at the end
//   When it is turned into its native name
//   Then it is only prefixed: nothing is cut out of it
TEST(NativeExtensionName, OnlyATrailingSuffixIsDropped) {
    // Given / When / Then
    EXPECT_EQ(glcb::nativeExtensionName("EXT_webgl2_like_thing"), "GL_EXT_webgl2_like_thing");
}

// Scenario: a name shorter than the suffix is only prefixed
//   Given a name of five characters and an empty name
//   When each is turned into its native name
//   Then it is the same name behind GL_, and the empty one is GL_ alone
TEST(NativeExtensionName, ShortNamesAreOnlyPrefixed) {
    // Given / When / Then
    EXPECT_EQ(glcb::nativeExtensionName("OES_x"), "GL_OES_x");
    EXPECT_EQ(glcb::nativeExtensionName(""), "GL_");
}

}  // namespace
