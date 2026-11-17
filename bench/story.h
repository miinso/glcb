// What a benchmark story is and what it leaves in its two arrays, worked out
// on the CPU: the reference every element a GPU computed is compared with.
// No GL here: the suite is //test/unit:story_test. The kernels and the device
// side are in stories.h.
#pragma once

#include "bench/accuracy.h"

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
    Expected e{std::vector<uint32_t>(n), std::vector<uint32_t>(n)};
    for (uint32_t i = 0; i < n; ++i) {
        e.a[i] = kStart + i + ran;
        e.b[i] = kStart + (story.gathers ? n - 1 - i : i) + ran - 1;
    }
    return e;
}

// Empty if the two arrays read back are what `steps` steps leave; else how
// many elements of which array are not, and the first of them. A step too
// many or too few, a step that did not reach all of an array, a gather that
// read the wrong element or one element computed wrongly shows here.
inline std::string wrong(Story story, uint32_t n, uint64_t steps, const std::vector<uint32_t>& a,
                         const std::vector<uint32_t>& b) {
    const Expected want = expected(story, n, steps);
    const auto differs = [&](const char* which, const std::vector<uint32_t>& got, const std::vector<uint32_t>& expect) {
        if (got.size() != expect.size())
            return std::string(which) + " holds " + std::to_string(got.size()) + " elements, not " +
                   std::to_string(expect.size());
        const Accuracy found = compare(got.data(), expect.data(), expect.size());
        if (found.ok()) return std::string();
        return "after " + std::to_string(steps) + " steps " + std::to_string(found.wrong) + " of " +
               std::to_string(n) + " elements of " + which + " are wrong, the first at " + std::to_string(found.at) +
               ": " + std::to_string(got[found.at]) + ", not " + std::to_string(expect[found.at]);
    };
    const std::string first = differs("a", a, want.a);
    return first.empty() ? differs("b", b, want.b) : first;
}

}  // namespace bench
