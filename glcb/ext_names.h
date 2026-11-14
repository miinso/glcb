// ext_names.h — the optional extensions, by the name a WebGL2 context lists
// them under and by the name a native GLES driver does.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace glcb {

// The optional extensions the device can use. glcb.h says what each is for.
enum class Extension : uint8_t {
    MultiDraw,
    ClipControl,
    PolygonOffsetClamp,
    PolygonMode,
    DepthClamp,
    TimerQuery,
    ColorBufferFloat,
    FloatBlend,
    TextureFloatLinear,
};
constexpr size_t kExtensionCount = 9;

// The name WebGL2 lists the extension under (getSupportedExtensions), which is
// also the name the device asks its extension table for.
constexpr const char* webglExtensionName(Extension e) {
    constexpr std::array<const char*, kExtensionCount> names = {{
        "WEBGL_multi_draw",
        "EXT_clip_control",
        "EXT_polygon_offset_clamp",
        "WEBGL_polygon_mode",
        "EXT_depth_clamp",
        "EXT_disjoint_timer_query_webgl2",
        "EXT_color_buffer_float",
        "EXT_float_blend",
        "OES_texture_float_linear",
    }};
    return names[size_t(e)];
}

// The device asks for extensions by their WebGL names. On native GLES (ANGLE
// included) the same features are listed as GL_<vendor>_<name>: the WEBGL_
// ones are ANGLE's, and the WebGL2 flavour of an extension has no suffix.
inline std::string nativeExtensionName(const std::string& webglName) {
    constexpr char kWebGl[] = "WEBGL_", kSuffix[] = "_webgl2";
    constexpr size_t webglLength = sizeof kWebGl - 1, suffixLength = sizeof kSuffix - 1;
    std::string name = webglName;
    if (name.compare(0, webglLength, kWebGl) == 0) name.replace(0, webglLength, "ANGLE_");
    if (name.size() >= suffixLength && name.compare(name.size() - suffixLength, suffixLength, kSuffix) == 0)
        name.erase(name.size() - suffixLength);
    return "GL_" + name;
}

}  // namespace glcb
