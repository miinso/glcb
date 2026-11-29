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
//
// A window is `window` terms next to each other in the index, a run, or,
// where the array takes enough rows of its texture, a square block of it: a
// graphics card reads 64 texels of an 8 by 8 block several times faster than
// 64 of one row (docs/measurements.md has the times). The two add the same terms in
// another order, so the sum depends on how long a row of the context's
// textures is: windows() says which a stage takes, and folded() follows it.
#pragma once

#include "glcb/kernel.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace glcb {
namespace reduce {

// The windows of one stage over `count` elements.
struct Windows {
    uint32_t count = 1;  // how many: the elements the stage leaves
    uint32_t side = 0;   // 0: window g is the run of terms from g * window on. Else it is a block of
    uint32_t row = 0;    //    side by side texels of the texture the elements lie in, `row` of them a row
};

// The windows of a stage that folds `count` elements `window` at a time, in a
// context whose textures may be `maxSide` texels a side. They are blocks where
// the window is a square, side * side, the elements take at least `side` rows
// of their texture (kernel::fold) and blocks of that side fill a row of it;
// runs otherwise. Blocks are counted along a row and then down, and the rows
// that do not fill the last blocks still take them. A sum of nothing is one
// window.
inline Windows windows(uint32_t count, uint32_t window, uint32_t maxSide = kernel::kMaxRow) {
    assert(window >= 2 && "a window folds at least two terms into one");
    uint64_t side = 2;  // 64 bits: the square of 65536 is past 32
    while (side * side < window) ++side;
    const kernel::Fold lies = kernel::fold(count, maxSide);
    if (side * side != window || lies.rows < side || lies.width % side != 0)
        return {std::max(1u, count / window + (count % window != 0)), 0, 0};
    const uint32_t s = uint32_t(side);
    return {lies.width / s * ((lies.rows + s - 1) / s), s, lies.width};
}

// Calls visit(i) with the index of each term of window g, in the order a
// stage adds its terms: a run in the order of the index, a block row by row
// from the top, each row in the order of the index. An index may be past the
// end of the elements.
template <class Visit>
void eachTerm(const Windows& of, uint32_t window, uint32_t g, Visit visit) {
    if (of.side == 0) {
        for (uint32_t k = 0; k < window; ++k) visit(uint64_t(g) * window + k);
        return;
    }
    const uint32_t across = of.row / of.side;  // blocks in a row
    const uint64_t corner = uint64_t(g / across) * of.side * of.row + uint64_t(g % across) * of.side;
    for (uint32_t dy = 0; dy < of.side; ++dy)
        for (uint32_t dx = 0; dx < of.side; ++dx) visit(corner + uint64_t(dy) * of.row + dx);
}

// The windows of every stage of a sum of `count` terms folded `window` at a
// time, in a context whose textures may be `maxSide` a side: each stage folds
// what the one before left, and the last leaves one element. A sum of nothing
// is still one stage, whose one element holds zero.
inline std::vector<Windows> plan(uint32_t count, uint32_t window, uint32_t maxSide = kernel::kMaxRow) {
    std::vector<Windows> stages{windows(count, window, maxSide)};
    while (stages.back().count > 1) stages.push_back(windows(stages.back().count, window, maxSide));
    return stages;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

// How many elements each stage of that plan leaves: the last entry is 1.
inline std::vector<uint32_t> stages(uint32_t count, uint32_t window, uint32_t maxSide = kernel::kMaxRow) {
    std::vector<uint32_t> left;
    for (const Windows& stage : plan(count, window, maxSide)) left.push_back(stage.count);
    return left;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

// One stage as a kernel. It reads no array of its own: element g of the
// launch is the sum of `term` at the indices i of window g, and `term` is a
// GLSL expression in i over the gathered arrays (load_<name>(i)). The windows
// are `over`, as windows() gives them for the first gathered array; told
// nothing, they are runs, i = g * window + k for k from 0 to window - 1. A
// term whose i is past the end of the first gathered array is left out, so a
// window may be short: a run asks of every term, a block once of its last
// texel and of every term only if that is past the end. The terms are added
// one at a time in the order of eachTerm(): folded() below adds them in that
// order too.
//
//   stage("dot", f32, {{"a", f32}, {"b", f32}}, "load_a(i) * load_b(i)", 64)
//
// The output is the array `sum`, of `type`; launch it over as many elements
// as the windows count.
inline kernel::Kernel stage(std::string name, kernel::Type type, std::vector<kernel::Var> gather, const std::string& term,
                            uint32_t window, const Windows& over = Windows{}) {
    assert(!gather.empty() && "a stage gathers the array its terms come from");
    assert(window >= 2 && "a window folds at least two terms into one");
    assert((over.side == 0 || over.side * over.side == window) && "a block holds as many terms as the window");
    const std::string sized = "size_" + gather.front().name + "()";
    const std::string add = "s.sum += " + term + ";\n", addInside = "if (i < " + sized + ") " + add;
    kernel::Kernel k;
    k.name = std::move(name);
    k.out = {{"sum", type}};
    k.body = "s.sum = " + kernel::glslType(type) + "(0);\n";
    if (over.side == 0) {
        const std::string w = std::to_string(window);
        k.body += "for (int k = 0; k < " + w + "; ++k) {\n"
                  "  int i = gid * " + w + " + k;\n"
                  "  " + addInside + "}";
    } else {
        const auto log2 = [](uint32_t powerOfTwo) {
            uint32_t bits = 0;
            while ((1u << bits) < powerOfTwo) ++bits;
            return std::to_string(bits);
        };
        const uint32_t across = over.row / over.side;  // blocks in a row
        const std::string side = std::to_string(over.side), last = std::to_string(over.side - 1), row = log2(over.row);
        const auto block = [&](const std::string& adds) {
            return "  for (int dy = 0; dy < " + side + "; ++dy)\n"
                   "    for (int dx = 0; dx < " + side + "; ++dx) {\n"
                   "      int i = ((by * " + side + " + dy) << " + row + ") + bx * " + side + " + dx;\n"
                   "      " + adds + "    }\n";
        };
        // The check is made once for the block, not for each of its terms:
        // inside the loops it takes a card longer than the terms do (docs/measurements.md).
        k.body += "int bx = gid & " + std::to_string(across - 1) + ", by = gid >> " + log2(across) + ";\n"
                  "if (((by * " + side + " + " + last + ") << " + row + ") + bx * " + side + " + " + last + " < " + sized + ") {\n" +
                  block(add) + "} else {\n" + block(addInside) + "}";
    }
    k.gather = std::move(gather);
    return k;
}

// A stage after the first: it sums what the stage before left, gathered as `part`.
inline kernel::Kernel sumStage(std::string name, kernel::Type type, uint32_t window, const Windows& over = Windows{}) {
    return stage(std::move(name), type, {{"part", type}}, "load_part(i)", window, over);
}

// What one stage leaves of `count` terms, on the CPU: element g is the sum of
// the terms of window g of `of`, term i added to it as add(sum, i) says, in
// the order of eachTerm(). T is the type the device adds in (float, int32_t
// or uint32_t).
template <class T, class Add>
std::vector<T> staged(const Windows& of, uint32_t count, uint32_t window, Add add) {
    std::vector<T> sums(of.count, T(0));
    for (uint32_t g = 0; g < of.count; ++g)
        eachTerm(of, window, g, [&](uint64_t i) {
            if (i < count) sums[g] = add(sums[g], uint32_t(i));
        });
    return sums;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

// What the stages leave, added up on the CPU in their order: `count` terms
// folded `window` at a time until one is left, in a context whose textures
// may be `maxSide` a side. The first stage adds term i to the sum of its
// window as add(sum, i) says; the later stages add what the stage before
// left.
template <class T, class Add>
T foldedBy(uint32_t count, uint32_t window, uint32_t maxSide, Add add) {
    std::vector<T> parts = staged<T>(windows(count, window, maxSide), count, window, add);
    while (parts.size() > 1) {
        const uint32_t left = uint32_t(parts.size());
        parts = staged<T>(windows(left, window, maxSide), left, window,
                          [&](T sum, uint32_t i) { return T(sum + parts[i]); });
    }
    return parts.front();
}

// The same where a term is added as it is: term(i) for i from 0. A float
// result is the one a device gets if its shader adds as written.
template <class T, class Term>
T folded(uint32_t count, uint32_t window, Term term, uint32_t maxSide = kernel::kMaxRow) {
    return foldedBy<T>(count, window, maxSide, [&](T sum, uint32_t i) { return T(sum + term(i)); });
}

}  // namespace reduce
}  // namespace glcb
