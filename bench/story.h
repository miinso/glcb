// What a benchmark story is and what it leaves in its two arrays, worked out
// on the CPU: the reference every element a GPU computed is compared with.
// No GL here: the suite is //test/unit:story_test. The kernels and the device
// side are in stories.h.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bench {

constexpr uint32_t kStart = 7;  // what element 0 holds before the first step; element i holds i more

struct Story {
    bool grid;     // arrays in textures
    bool gathers;  // the kernel reads the other array through a gather
};

inline std::string name(Story story) {
    return std::string(story.gathers ? "gather" : "step") + (story.grid ? "/grid" : "/feedback");
}

// The arrays after `steps` steps, an even number of at least 2. The last step
// wrote a, where every element is `steps` up. The step before wrote b, one
// step behind, and a gather wrote it back to front. Counts wrap as a uint in
// a shader does.
struct Expected {
    std::vector<uint32_t> a, b;
};

inline Expected expected(Story story, uint32_t n, uint64_t steps) {
    const uint32_t ran = uint32_t(steps);
    Expected e;
    e.a.resize(n);
    e.b.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        e.a[i] = kStart + i + ran;
        e.b[i] = kStart + (story.gathers ? n - 1 - i : i) + ran - 1;
    }
    return e;
}

}  // namespace bench
