// Which of two ways of rounding a device took for an operation.
//
// The float stories say how far a device's result is from the CPU's
// (accuracy.h). This says why: an operation is run once, over elements in no
// pattern, and every element of the result is compared with two candidates
// worked out on the CPU, such as a product rounded before it is added and
// the same fused into one rounding. Where the two candidates differ, the
// element has the bits of one of them, or of neither. No GL here: the suite
// is //test/unit:rounding_test.
#pragma once

#include "bench/accuracy.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace bench {

// What telling two candidates apart found.
struct Choice {
    size_t count = 0;    // elements compared
    size_t open = 0;     // those where the candidates differ: only these can tell
    size_t first = 0;    // of those, the ones that are the first candidate
    size_t second = 0;   // and the ones that are the second
    size_t neither = 0;  // elements that are neither candidate, where the candidates agree too
    uint32_t worst = 0;  // the furthest of those from the first candidate, in ulps
    size_t at = 0;       // the first element that far off
};

// Every element of `got` against the two candidates. Two values are the same
// if no float is between them: the two zeros are, and so are two NaNs.
inline Choice choose(const float* got, const float* first, const float* second, size_t n) {
    Choice c;
    c.count = n;
    for (size_t i = 0; i < n; ++i) {
        const bool open = ulps(first[i], second[i]) != 0;
        const uint32_t apart = ulps(got[i], first[i]);
        if (open) ++c.open;
        if (apart == 0) {
            if (open) ++c.first;
        } else if (ulps(got[i], second[i]) == 0) {  // not the first, so the candidates differ
            ++c.second;
        } else {
            ++c.neither;
            if (apart > c.worst) {
                c.worst = apart;
                c.at = i;
            }
        }
    }
    return c;
}

// A choice in one line, the candidates by their names.
inline std::string said(const char* what, const Choice& c, const char* first, const char* second) {
    std::string line = std::string(what) + ": " + std::to_string(c.first) + " " + first + ", " +
                       std::to_string(c.second) + " " + second + " of the " + std::to_string(c.open) + " of " +
                       std::to_string(c.count) + " that can tell";
    if (c.neither != 0)
        line += "; " + std::to_string(c.neither) + " are neither, the worst " + std::to_string(c.worst) + " ulps from " +
                first + " at " + std::to_string(c.at);
    return line;
}

// a / b taken as a times the rounded 1 / b: two roundings where a division
// has one. What a device computes if it turns a division into a product.
inline float quotientByReciprocal(float a, float b) {
    const float reciprocal = 1.0f / b;
    return mulAdd(a, reciprocal, 0.0f);
}

}  // namespace bench
