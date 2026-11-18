// Demo parts: sorting (key, number) pairs with a network of compares, and the
// table of where each key's run starts and ends in the sorted array. Both are
// kernels that only gather: nothing is written at an index of its choosing.
//
// After aadebdeb/WebGL2_BitonicSort and WebGL2_GPGPU_NeighborSearch
// (demo/studies/aadebdeb-sort.md): the network is theirs, one pass per step;
// here a pass finds its place in the network from `iter`, so one repeat
// command drives all of them, and equal keys are told apart by their number,
// so the result is the one std::sort gives.
#pragma once

#include "glcb/kernel.h"

#include <cstdint>

namespace sorting {

// log2 of a power of two.
inline uint32_t log2of(uint32_t n) {
    uint32_t bits = 0;
    while ((1u << bits) < n) ++bits;
    return bits;
}

// Passes of the network over n = 2^L elements: L (L + 1) / 2.
inline uint32_t passes(uint32_t n) {
    const uint32_t bits = log2of(n);
    return bits * (bits + 1) / 2;
}

// One pass of the network. item.x is the key and item.y the element's number;
// `items` is the same array, gathered at the partner's index.
inline glcb::kernel::Kernel bitonicKernel() {
    using glcb::kernel::Scalar;
    const glcb::kernel::Type pair{Scalar::U32, 2};
    glcb::kernel::Kernel k;
    k.name = "bitonic";
    k.in = k.out = {{"item", pair}};
    k.gather = {{"items", pair}};
    k.body =
        // Pass `iter` is step (iter - first) of stage `stage`; stage s has s + 1 steps.
        "int stage = 0, first = 0;\n"
        "while (first + stage + 1 <= iter) { first += stage + 1; ++stage; }\n"
        "int d = 1 << (stage - (iter - first));\n"
        "bool low = (gid & d) == 0;\n"
        "bool up = (((gid >> stage) & 2) == 0) == low;\n"
        "uvec2 other = load_items(low ? gid | d : gid & ~d);\n"
        "bool greater = s.item.x > other.x || (s.item.x == other.x && s.item.y > other.y);\n"
        "if (greater == up) s.item = other;";
    return k;
}

// Element c of the launch is key c: range.x is the index of the first sorted
// item with that key and range.y one past the last. No input array.
inline glcb::kernel::Kernel rangeKernel() {
    using glcb::kernel::Scalar;
    glcb::kernel::Kernel k;
    k.name = "ranges";
    k.out = {{"range", glcb::kernel::Type{Scalar::I32, 2}}};
    k.gather = {{"items", glcb::kernel::Type{Scalar::U32, 2}}};
    k.body =
        "uint key = uint(gid);\n"
        "int lo = 0, hi = size_items();\n"
        "while (lo < hi) { int mid = (lo + hi) >> 1; if (load_items(mid).x < key) lo = mid + 1; else hi = mid; }\n"
        "int start = lo;\n"
        "hi = size_items();\n"
        "while (lo < hi) { int mid = (lo + hi) >> 1; if (load_items(mid).x <= key) lo = mid + 1; else hi = mid; }\n"
        "s.range = ivec2(start, lo);";
    return k;
}

}  // namespace sorting
