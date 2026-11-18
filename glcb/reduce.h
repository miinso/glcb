// reduce.h — a sum over an array, folded a window at a time. C++17, no GL
// dependency: this describes kernels (glcb/kernel.h) and adds up on the CPU.
//
// A kernel writes one element per launched element, so a sum of n elements is
// taken in stages: the first leaves one element for every `window` terms, the
// next one for every `window` of those, until one element is left. That
// element is an array of one, which a later kernel gathers as a scalar
// (load_<name>(0)): nothing comes back to the CPU.
//
//   stages(1 << 20, 64)   ->   16384, 256, 4, 1
#pragma once

#include "glcb/kernel.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>

namespace glcb {
namespace reduce {

// How many elements each stage leaves when `count` terms are folded `window`
// at a time: the last entry is 1. A sum of nothing is still one stage, whose
// one element holds zero.
inline std::vector<uint32_t> stages(uint32_t count, uint32_t window) {
    assert(window >= 2 && "a window folds at least two terms into one");
    std::vector<uint32_t> left;
    do {
        count = std::max(1u, count / window + (count % window != 0));
        left.push_back(count);
    } while (count > 1);
    return left;
}

}  // namespace reduce
}  // namespace glcb
