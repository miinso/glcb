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
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace glcb {
namespace reduce {

// How many elements each stage leaves when `count` terms are folded `window`
// at a time: the last entry is 1. A sum of nothing is still one stage, whose
// one element holds zero.
inline std::vector<uint32_t> stages(uint32_t count, uint32_t window) {
    assert(window >= 2 && "a window folds at least two terms into one");
    const auto fold = [window](uint32_t terms) { return std::max(1u, terms / window + (terms % window != 0)); };
    std::vector<uint32_t> left{fold(count)};
    while (left.back() > 1) left.push_back(fold(left.back()));
    return left;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

// One stage as a kernel. It reads no array of its own: element g of the
// launch is the sum, for k from 0 to window - 1, of `term` at i = g * window
// + k, and `term` is a GLSL expression in i over the gathered arrays
// (load_<name>(i)). A term whose i is past the end of the first gathered
// array is left out, so the last window may be short. The terms are added one
// at a time in the order of i: folded() below adds them in that order too.
//
//   stage("dot", f32, {{"a", f32}, {"b", f32}}, "load_a(i) * load_b(i)", 64)
//
// The output is the array `sum`, of `type`; launch it over as many elements
// as stages() says the stage leaves.
inline kernel::Kernel stage(std::string name, kernel::Type type, std::vector<kernel::Var> gather, const std::string& term,
                            uint32_t window) {
    assert(!gather.empty() && "a stage gathers the array its terms come from");
    assert(window >= 2 && "a window folds at least two terms into one");
    const std::string w = std::to_string(window);
    kernel::Kernel k;
    k.name = std::move(name);
    k.out = {{"sum", type}};
    k.body = "s.sum = " + kernel::glslType(type) + "(0);\n"
             "for (int k = 0; k < " + w + "; ++k) {\n"
             "  int i = gid * " + w + " + k;\n"
             "  if (i < size_" + gather.front().name + "()) s.sum += " + term + ";\n"
             "}";
    k.gather = std::move(gather);
    return k;
}

// A stage after the first: it sums what the stage before left, gathered as `part`.
inline kernel::Kernel sumStage(std::string name, kernel::Type type, uint32_t window) {
    return stage(std::move(name), type, {{"part", type}}, "load_part(i)", window);
}

// What the stages leave, added up on the CPU in their order: `count` terms,
// term(i) for i from 0, folded `window` at a time until one is left. T is the
// type the device adds in (float, int32_t or uint32_t), so a float result is
// the one a device gets if its shader adds as written.
template <class T, class Term>
T folded(uint32_t count, uint32_t window, Term term) {
    assert(window >= 2 && "a window folds at least two terms into one");
    std::vector<T> parts;
    for (uint64_t first = 0; first < count; first += window) {
        T sum = T(0);
        for (uint64_t i = first; i < std::min<uint64_t>(first + window, count); ++i) sum += term(uint32_t(i));
        parts.push_back(sum);
    }
    if (parts.empty()) parts.push_back(T(0));
    while (parts.size() > 1) {
        std::vector<T> next;
        for (size_t first = 0; first < parts.size(); first += window) {
            T sum = T(0);
            for (size_t i = first; i < std::min<size_t>(first + window, parts.size()); ++i) sum += parts[i];
            next.push_back(sum);
        }
        parts.swap(next);
    }
    return parts.front();
}

}  // namespace reduce
}  // namespace glcb
