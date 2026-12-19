// How far what a GPU computed is from what the CPU expects.
//
// Integers have to be the same. Floats are measured in ulps, the number of
// floats between the two: a shader may fuse a product and a sum into one
// rounding, and a driver's division or square root is allowed a few ulps by
// the conformance suites, so "equal" is the wrong question and an absolute
// epsilon means something else at every magnitude. No GL here: the suite is
// //test/unit:accuracy_test.
#pragma once

#include <algorithm>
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

// Floats judged by the largest of what was expected: each element's distance
// is counted in ulps of the largest magnitude among `want`, rounded up, so
// that any difference is at least 1. It is the measure for the solution of a
// linear system, where an element near zero is the difference of large terms
// and its own ulps say nothing. A result that is not finite where a number
// was expected, or the other way round, is as far off as can be counted; an
// expected value that is not finite is not the largest.
inline Accuracy compareToLargest(const float* got, const float* want, size_t n, uint32_t allowed) {
    const uint32_t farthest = std::numeric_limits<uint32_t>::max();
    float largest = 0.0f;
    for (size_t i = 0; i < n; ++i)
        if (std::isfinite(want[i])) largest = std::max(largest, std::fabs(want[i]));
    const double ulp = double(std::nextafter(largest, std::numeric_limits<float>::infinity())) - double(largest);
    Accuracy a;
    a.count = n;
    for (size_t i = 0; i < n; ++i) {
        if (got[i] == want[i] || (std::isnan(got[i]) && std::isnan(want[i]))) continue;
        // Infinite or not a number if either of the two is not finite: not below the farthest either way.
        const double ulps = std::ceil(std::fabs(double(got[i]) - double(want[i])) / ulp);
        const uint32_t apart = ulps < double(farthest) ? uint32_t(ulps) : farthest;
        ++a.off;
        if (apart > allowed) ++a.wrong;
        if (apart > a.worst) {
            a.worst = apart;
            a.at = i;
        }
    }
    return a;
}

// x * a + b as IEEE single precision gives it when the product is rounded and
// then the sum: the reference a GPU's result is measured from. The product
// goes through a volatile, which has to hold the rounded float, so that no
// compiler flag can fuse the two operations into one rounding here. Writing
// it through doubles did not do: GCC with -mfma reads that as x * a + b in
// floats again and emits one fused instruction. Only its own product: b is
// what the caller computed, and where that is a product GCC fuses it with
// this addition once mulAdd is inlined.
inline float mulAdd(float x, float a, float b) {
    volatile float product = x * a;
    return product + b;
}

}  // namespace bench
