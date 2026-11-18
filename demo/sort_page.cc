// Demo: demo/sort.h on the WebGL2 context of a page: sorts pairs on the GPU,
// compares them with std::sort, and says how long the passes took.
//
//   bazel build --config=wasm //demo:sort_wasm
//   python3 -m http.server 8000        # from the workspace root, then open /demo/sort.html
#include "demo/sort_run.h"

#include <emscripten/emscripten.h>
#include <emscripten/html5.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

void say(bool ok, const std::string& text) {
    EM_ASM({ sortSays($0 !== 0, UTF8ToString($1)); }, ok ? 1 : 0, text.c_str());
}

}  // namespace

int main() {
    EmscriptenWebGLContextAttributes attributes;
    emscripten_webgl_init_context_attributes(&attributes);
    attributes.majorVersion = 2;
    attributes.enableExtensionsByDefault = false;
    attributes.powerPreference = EM_WEBGL_POWER_PREFERENCE_HIGH_PERFORMANCE;
    const EMSCRIPTEN_WEBGL_CONTEXT_HANDLE context = emscripten_webgl_create_context("#canvas", &attributes);
    if (context <= 0 || emscripten_webgl_make_context_current(context) != EMSCRIPTEN_RESULT_SUCCESS) {
        say(false, "no WebGL2 context");
        return 1;
    }
    glcb::Device dev;
    bool ok = true;
    std::string text;
    for (const uint32_t n : {1u << 10, 1u << 16, 1u << 20, 1u << 20}) {
        const sorting::Sorted sorted(dev, n);
        const bool same = sorted.result != 0 && sorted.got == sorted.want;
        std::string why;
        const int64_t wrong = sorted.result ? sorting::rangesWrong(dev, sorted, n / 4, &why) : -1;
        char line[200];
        std::snprintf(line, sizeof line, "%8u pairs, %3u passes: %8.2f ms, %s, runs of %u keys: %s\n", unsigned(n),
                      unsigned(sorting::passes(n)), sorted.ms, same ? "as std::sort" : ("NOT sorted " + sorted.why).c_str(),
                      unsigned(n / 4), wrong == 0 ? "as the CPU's" : ("WRONG " + why).c_str());
        text += line;
        ok = ok && same && wrong == 0;
    }
    const GLenum error = glGetError();
    if (error != GL_NO_ERROR) text += "GL error " + std::to_string(error) + "\n";
    text += "copies of a gathered array: " + std::to_string(dev.gatherCopies());
    say(ok && error == GL_NO_ERROR && dev.gatherCopies() == 0, text);
    return 0;
}
