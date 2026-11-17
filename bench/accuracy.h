// How far what a GPU computed is from what the CPU expects.
//
// Integers have to be the same. Floats are measured in ulps, the number of
// floats between the two: a shader may fuse a product and a sum into one
// rounding, and a driver's division or square root is allowed a few ulps by
// the conformance suites, so "equal" is the wrong question and an absolute
// epsilon means something else at every magnitude. No GL here: the suite is
// //test/unit:accuracy_test.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace bench {

// The number of floats between two floats: 0 for one value (the two zeros are
// one), 1 for neighbours, counted across zero and up to the infinities. A NaN
// is as far as can be from any number and no distance from another NaN.
inline uint32_t ulps(float a, float b) {
    if (std::isnan(a) || std::isnan(b))
        return std::isnan(a) && std::isnan(b) ? 0 : std::numeric_limits<uint32_t>::max();
    // Floats of one sign are ordered as their bits are; the negative ones run the other way.
    const auto place = [](float f) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof bits);
        const int64_t size = int64_t(bits & 0x7fffffffu);
        return (bits >> 31) != 0 ? -size : size;
    };
    const int64_t apart = place(a) - place(b);
    return uint32_t(apart < 0 ? -apart : apart);
}

// What comparing two arrays found.
struct Accuracy {
    size_t   count = 0;  // elements compared
    size_t   off = 0;    // those that are not exactly what was expected
    size_t   wrong = 0;  // those further off than allowed
    uint32_t worst = 0;  // the largest distance, in ulps (floats only)
    size_t   at = 0;     // the first element that far off; for integers, the first that differs

    [[nodiscard]] bool ok() const { return wrong == 0; }
};

// Floats, each allowed to be `allowed` ulps from what was expected.
inline Accuracy compare(const float* got, const float* want, size_t n, uint32_t allowed) {
    Accuracy a;
    a.count = n;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t apart = ulps(got[i], want[i]);
        if (apart == 0) continue;
        ++a.off;
        if (apart > allowed) ++a.wrong;
        if (apart > a.worst) {
            a.worst = apart;
            a.at = i;
        }
    }
    return a;
}

// Integers: the same, or wrong.
inline Accuracy compare(const uint32_t* got, const uint32_t* want, size_t n) {
    Accuracy a;
    a.count = n;
    for (size_t i = 0; i < n; ++i) {
        if (got[i] == want[i]) continue;
        if (a.off == 0) a.at = i;
        ++a.off;
        ++a.wrong;
    }
    return a;
}

// x * a + b as IEEE single precision gives it when the product is rounded and
// then the sum: the reference a GPU's result is measured from. Written through
// doubles, where the product of two floats is exact, so that no compiler flag
// can fuse the two operations into one rounding here.
inline float mulAdd(float x, float a, float b) {
    const float product = float(double(x) * double(a));
    return float(double(product) + double(b));
}

}  // namespace bench
