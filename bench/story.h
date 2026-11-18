// What a benchmark story is and what it leaves in its two arrays, worked out
// on the CPU: the reference every element a GPU computed is compared with.
// No GL here: the suite is //test/unit:story_test. The kernels and the device
// side are in stories.h.
#pragma once

#include "bench/accuracy.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace bench {

// What element i of a counted story holds before the first step: a number of
// its own, in no pattern. Not a ramp: a graphics card stores and moves a
// texture of neighbours a step apart, or of one value, faster than arbitrary
// numbers (on the Radeon of CI's gpu job a step over a million of them took
// 122 us from a ramp, 97 us from one value and 214 us from these, the same
// for uints and floats and whatever the kernel computed), and a computation
// worth a GPU has arbitrary numbers. Adding 1 keeps them that. The steps are
// one-to-one, so one element only starts from 0, which is what an element
// nothing was uploaded to holds: element 1640531527, past what a texture of
// 32768 by 32768 holds.
inline uint32_t countStart(uint32_t i) {
    uint32_t h = (i + 0x9e3779b9u) * 2654435761u;
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    return h;
}

struct Story {
    bool grid;            // arrays in textures
    bool gathers;         // the kernel reads the other array through a gather
    bool floats = false;  // the blend story: floats, not counted steps (and no gather)
};

inline std::string name(Story story) {
    const char* kernel = story.floats ? "blend" : story.gathers ? "gather" : "step";
    return std::string(kernel) + (story.grid ? "/grid" : "/feedback");
}

// The arrays after `steps` steps, an even number of at least 2. The last step
// wrote a, where every element is `steps` above its start. The step before
// wrote b, one step behind, and a gather wrote it back to front. Counts wrap
// as a uint in a shader does.
struct Expected {
    std::vector<uint32_t> a, b;
};

inline Expected expected(Story story, uint32_t n, uint64_t steps) {
    const uint32_t ran = uint32_t(steps);
    Expected e{std::vector<uint32_t>(n), std::vector<uint32_t>(n)};
    for (uint32_t i = 0; i < n; ++i) {
        e.a[i] = countStart(i) + ran;
        e.b[i] = countStart(story.gathers ? n - 1 - i : i) + ran - 1;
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

// How many times the device copies an array's buffer into the texture a
// gather reads over `steps` steps from a new stage: once before every step
// that gathers an array in a buffer, because the step before wrote it (and
// before the first nothing had been copied). An array in a texture is
// gathered as it is, and a kernel that gathers nothing has nothing copied.
// It is what makes the gather story over buffers the expensive one.
inline uint64_t copies(Story story, uint64_t steps) { return story.gathers && !story.grid ? steps : 0; }

// Empty if the copies the device says it made (Device::gatherCopies) are the
// ones the steps call for; else both numbers. `extra` makes the story expect
// that many more, for the run that has to fail.
inline std::string miscopied(uint64_t steps, uint64_t made, uint64_t want) {
    if (made == want) return std::string();
    return "over " + std::to_string(steps) + " steps the device copied a gathered array into its texture " +
           std::to_string(made) + " times, not " + std::to_string(want);
}
inline std::string miscopied(Story story, uint64_t steps, uint64_t made, uint64_t extra) {
    return miscopied(steps, made, copies(story, steps) + extra);
}

// The blend story: floats. A step keeps 0.999 of an element and adds the
// element's own share:
//
//   x = x * 0.999 + float(gid % 1021) * 2^-21
//
// It is chosen so that what a GPU may do differently is bounded. Both terms
// are positive, so a shader that fuses the product and the sum into one
// rounding lands within 1 ulp of the two roundings of the reference (with a
// cancellation it could be any number of ulps). The share is a small integer
// times a power of two: exact, however it is computed. Element i starts at
// 1 + (i % 4093) / 4096 and moves towards 1000 times its share, which is
// below a half: a step moves it by thousands of ulps, so a step too many or
// too few is far outside what rounding is allowed. 4093 and 1021 are primes:
// four million elements each go their own way.
constexpr float kBlendKeep = 0.999f;
constexpr uint32_t kBlendStarts = 4093, kBlendShares = 1021;

inline float blendStart(uint32_t i) { return 1.0f + float(i % kBlendStarts) / 4096.0f; }
inline float blendShare(uint32_t i) { return float(i % kBlendShares) / 2097152.0f; }
inline float blendStep(float x, uint32_t i) { return mulAdd(x, kBlendKeep, blendShare(i)); }

// The array after `steps` steps, by the reference.
inline std::vector<float> blend(uint32_t n, uint64_t steps) {
    std::vector<float> x(n);
    for (uint32_t i = 0; i < n; ++i) {
        x[i] = blendStart(i);
        for (uint64_t step = 0; step < steps; ++step) x[i] = blendStep(x[i], i);
    }
    return x;
}

// How far a GPU may be from the reference: 1 ulp for one step from the same
// element (the fused rounding), and after `steps` steps from the start 4 a
// step: the step's own ulp, one more for the reference rounding a slightly
// different element, and twice that where an element falls below a power of
// two and its ulps halve.
constexpr uint32_t kUlpsAStep = 1;
constexpr uint32_t ulpsAllowedAfter(uint32_t steps) { return 4 * steps; }

// What judging an array of floats against the reference found: `wrong` is
// empty if every element is within `allowed` ulps, and `worst` and `off` say
// how far the GPU was from the reference either way.
struct Drift {
    std::string wrong;
    uint32_t    worst = 0;  // the largest distance, in ulps
    size_t      off = 0;    // elements that are not exactly the reference
};

// What is said of floats too far from the reference: how many, and the worst.
inline std::string tooFar(const char* which, const std::vector<float>& got, const std::vector<float>& want,
                          uint32_t allowed, const Accuracy& found) {
    char values[64];
    std::snprintf(values, sizeof values, "%.9g, not %.9g", double(got[found.at]), double(want[found.at]));
    return std::to_string(found.wrong) + " of " + std::to_string(want.size()) + " elements of " + which +
           " are more than " + std::to_string(allowed) + " ulp from the CPU's, the worst " +
           std::to_string(found.worst) + " ulps at " + std::to_string(found.at) + ": " + values;
}

inline Drift judge(const char* which, const std::vector<float>& got, const std::vector<float>& want,
                   uint32_t allowed) {
    if (got.size() != want.size())
        return Drift{std::string(which) + " holds " + std::to_string(got.size()) + " elements, not " +
                         std::to_string(want.size()),
                     0, 0};
    const Accuracy found = compare(got.data(), want.data(), want.size(), allowed);
    return Drift{found.ok() ? std::string() : tooFar(which, got, want, allowed, found), found.worst, found.off};
}

// The blend story is judged twice, over every element.
//
// Before anything is timed, after kAccuracySteps steps from the start, against
// the same steps by the reference: how far a device drifts over a run, and a
// step too many or too few, or one that missed part of the array, is far
// outside it. `extraSteps` makes the reference take that many more, for the
// run that has to fail.
constexpr uint32_t kAccuracySteps = 64;

inline Drift driftAfterRun(const std::vector<float>& a, uint32_t n, uint32_t extraSteps) {
    return judge("a", a, blend(n, uint64_t(kAccuracySteps) + extraSteps), ulpsAllowedAfter(kAccuracySteps));
}

// And after the timing, in one more step from wherever the timed runs left
// the elements, against that one step by the reference: however many steps
// were timed, the device still computes every element to within kUlpsAStep.
// `extraSteps` is for a run that has to fail on this check alone.
inline Drift driftOfStep(const std::vector<float>& before, const std::vector<float>& after, uint32_t extraSteps) {
    std::vector<float> want(before);
    for (size_t i = 0; i < want.size(); ++i)
        for (uint32_t step = 0; step <= extraSteps; ++step) want[i] = blendStep(want[i], uint32_t(i));
    return judge("b", after, want, kUlpsAStep);
}

}  // namespace bench
