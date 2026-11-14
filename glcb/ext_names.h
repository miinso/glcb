// ext_names.h — WebGL extension names as a native GLES driver spells them.
#pragma once

#include <cstddef>
#include <string>

namespace glcb {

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
