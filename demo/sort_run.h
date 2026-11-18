// Demo parts: demo/sort.h run on a device, for the test of it and for the
// page: the pairs sorted by one repeat command, read back and compared with
// what std::sort gives.
#pragma once

#include "demo/sort.h"
#include "glcb/glcb.h"
#include "glcb/kernel.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace sorting {

using glcb::kernel::Home;
using glcb::kernel::Scalar;

// The first n texels of an array that lives in a texture, four lanes each.
template <class T>
std::vector<T> texels(const glcb::Device& dev, glcb::ArrayId array, uint32_t n) {
    const glcb::kernel::Fold fold = glcb::kernel::fold(n, dev.caps().textureSize);
    const uint32_t rows = glcb::kernel::rowsOf(fold, n);
    std::vector<T> lanes(size_t(fold.width) * rows * 4);
    GLuint f = 0;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dev.texture(array), 0);
    const bool floats = std::is_floating_point<T>::value;
    const GLenum type = floats ? GL_FLOAT : std::is_signed<T>::value ? GL_INT : GL_UNSIGNED_INT;
    glReadPixels(0, 0, GLsizei(fold.width), GLsizei(rows), floats ? GL_RGBA : GL_RGBA_INTEGER, type, lanes.data());
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &f);
    lanes.resize(size_t(n) * 4);
    return lanes;
}

// Keys in no pattern, many of them equal: n keys below n / 4.
inline std::vector<uint32_t> pairsOf(uint32_t n) {
    std::vector<uint32_t> pairs(size_t(n) * 2);
    uint32_t x = 2463534242u;
    for (uint32_t i = 0; i < n; ++i) {
        x ^= x << 13, x ^= x >> 17, x ^= x << 5;
        pairs[size_t(i) * 2] = x % (n / 4);
        pairs[size_t(i) * 2 + 1] = i;
    }
    return pairs;
}

// The pairs sorted on the device by one repeat command; what the driver and the device said.
struct Sorted {
    Sorted(glcb::Device& dev, uint32_t n) {
        const glcb::kernel::Type pair{Scalar::U32, 2};
        const glcb::kernel::Kernel kernel = sorting::bitonicKernel();
        const glcb::kernel::Program program{{&kernel}};
        glcb::kernel::Layout layout;
        layout.in = layout.out = {Home::Texture};
        const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, layout, &why);
        const std::vector<uint32_t> start = pairsOf(n);
        const glcb::ArrayId a = dev.createArray(pair, n, start.data(), Home::Texture, &why);
        const glcb::ArrayId b = dev.createArray(pair, n, nullptr, Home::Texture, &why);
        const glcb::BindGroupId there = dev.createBindGroup(pipeline, {{"item", a}}, {{"item", b}}, {{"items", a}}, &why);
        const glcb::BindGroupId back = dev.createBindGroup(pipeline, {{"item", b}}, {{"item", a}}, {{"items", b}}, &why);
        if (!pipeline || !a || !b || !there || !back) return;
        const uint32_t steps = sorting::passes(n);
        glcb::PassDesc pass;
        pass.raster = false;
        glcb::CommandBuffer cb(dev.caps().uboAlign);
        cb.setComputePipeline(pipeline);
        cb.repeat(steps, {there, back}, n, 1);
        const auto from = std::chrono::steady_clock::now();
        dev.submit(pass, cb);
        result = steps % 2 == 1 ? b : a;
        (void)texels<uint32_t>(dev, result, 1);  // comes back when the passes have run: the only wait a page has
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
        const std::vector<uint32_t> lanes = texels<uint32_t>(dev, result, n);
        for (uint32_t i = 0; i < n; ++i) got.emplace_back(lanes[size_t(i) * 4], lanes[size_t(i) * 4 + 1]);
        for (uint32_t i = 0; i < n; ++i) want.emplace_back(start[size_t(i) * 2], start[size_t(i) * 2 + 1]);
        std::sort(want.begin(), want.end());
    }
    std::string why;
    glcb::ArrayId result = 0;
    double ms = 0.0;
    std::vector<std::pair<uint32_t, uint32_t>> got, want;
};

// The table of each key's run in the sorted pairs, made on the device by a
// kernel with no input, against the one the CPU finds: how many of its 2 *
// keys numbers differ, or -1 with `why` if it could not be made.
inline int64_t rangesWrong(glcb::Device& dev, const Sorted& sorted, uint32_t keys, std::string* why) {
    const glcb::kernel::Kernel kernel = rangeKernel();
    const glcb::kernel::Program program{{&kernel}};
    glcb::kernel::Layout layout;
    layout.out = {Home::Texture};
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, layout, why);
    const glcb::ArrayId ranges = dev.createArray({Scalar::I32, 2}, keys, nullptr, Home::Texture, why);
    const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"range", ranges}}, {{"items", sorted.result}}, why);
    if (!group) return -1;
    glcb::PassDesc pass;
    pass.raster = false;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(pipeline);
    cb.setBindGroup(group);
    cb.dispatch(keys, 1);
    dev.submit(pass, cb);
    const std::vector<int32_t> got = texels<int32_t>(dev, ranges, keys);
    int64_t wrong = 0;
    for (uint32_t key = 0; key < keys; ++key) {
        const auto first = std::lower_bound(sorted.want.begin(), sorted.want.end(), std::make_pair(key, 0u));
        const auto last = std::lower_bound(sorted.want.begin(), sorted.want.end(), std::make_pair(key + 1, 0u));
        wrong += got[size_t(key) * 4] != int32_t(first - sorted.want.begin()) ? 1 : 0;
        wrong += got[size_t(key) * 4 + 1] != int32_t(last - sorted.want.begin()) ? 1 : 0;
    }
    return wrong;
}

}  // namespace sorting
