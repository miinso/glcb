// What the benchmarks compute, for the program on a native driver
// (dispatch_bench.cc) and for the page in a browser (dispatch_page.cc): one
// workload on both, so that their numbers can be read side by side.
//
// A story is a kernel stepped back and forth between two arrays of n
// elements, where element i starts at kStart + i. Every step adds 1 to every
// element, so afterwards the arrays say how many steps were run, and every
// element of both is compared with what the CPU expects (wrong(), story.h).
//
//   step     adds 1 to its element
//   gather   reads the other array back to front and adds 1; over buffers the
//            device copies the array into a texture before every step
//   feedback | grid   arrays in buffers (transform feedback) or in textures (a triangle)
#pragma once

#include "bench/accuracy.h"
#include "bench/story.h"
#include "glcb/glcb.h"
#include "glcb/kernel.h"

#include <cstdint>
#include <string>
#include <vector>

namespace bench {

// Adds 1 to its element.
inline glcb::kernel::Kernel stepKernel() {
    glcb::kernel::Kernel k;
    k.name = "step";
    k.in = k.out = {{"x", {glcb::kernel::Scalar::U32, 1}}};
    k.body = "s.x = s.x + 1u;";
    return k;
}

// Element i becomes the element at the other end of the array it gathers, plus 1.
inline glcb::kernel::Kernel gatherKernel() {
    glcb::kernel::Kernel k;
    k.name = "mirror";
    k.gather = {{"src", {glcb::kernel::Scalar::U32, 1}}};
    k.out = {{"x", {glcb::kernel::Scalar::U32, 1}}};
    k.body = "s.x = load_src(size_src() - 1 - gid) + 1u;";
    return k;
}

// What a story runs on. `there` reads a and writes b, `back` the other way:
// an even number of steps ends in a.
struct Stage {
    Story story{};
    uint32_t n = 0;
    glcb::ComputePipelineId pipeline = 0;
    glcb::ArrayId a = 0, b = 0;
    glcb::BindGroupId there = 0, back = 0;
    std::string why;  // why there is none, when ok() is false

    [[nodiscard]] bool ok() const { return why.empty(); }
};

inline Stage stage(glcb::Device& dev, Story story, uint32_t n) {
    using glcb::kernel::Home;
    const glcb::kernel::Type u32{glcb::kernel::Scalar::U32, 1};
    const glcb::kernel::Kernel kernel = story.gathers ? gatherKernel() : stepKernel();
    const glcb::kernel::Program program{{&kernel}};
    const Home home = story.grid ? Home::Texture : Home::Buffer;
    glcb::kernel::Layout layout;
    layout.in.assign(kernel.in.size(), home);
    layout.out.assign(kernel.out.size(), home);

    Stage s;
    s.story = story;
    s.n = n;
    std::string why;
    s.pipeline = dev.createComputePipeline(program, layout, &why);
    if (!s.pipeline) {
        s.why = "no pipeline: " + why;
        return s;
    }
    std::vector<uint32_t> start(n);
    for (uint32_t i = 0; i < n; ++i) start[i] = kStart + i;
    s.a = dev.createArray(u32, n, start.data(), home, &why);
    s.b = dev.createArray(u32, n, nullptr, home, &why);
    if (!s.a || !s.b) {
        s.why = "no array: " + why;
        return s;
    }
    const std::vector<glcb::Bind> none, isA{{"x", s.a}}, isB{{"x", s.b}}, fromA{{"src", s.a}}, fromB{{"src", s.b}};
    s.there = story.gathers ? dev.createBindGroup(s.pipeline, none, isB, fromA, &why)
                            : dev.createBindGroup(s.pipeline, isA, isB, none, &why);
    s.back = story.gathers ? dev.createBindGroup(s.pipeline, none, isA, fromB, &why)
                           : dev.createBindGroup(s.pipeline, isB, isA, none, &why);
    if (!s.there || !s.back) s.why = "no bind group: " + why;
    return s;
}

// The steps of one run: as one repeat command, or as a bind group and a
// dispatch each.
inline void record(glcb::CommandBuffer& cb, const Stage& s, uint32_t steps, bool oneRepeat) {
    cb.setComputePipeline(s.pipeline);
    if (oneRepeat) {
        cb.repeat(steps, {s.there, s.back}, s.n, 1);
        return;
    }
    for (uint32_t step = 0; step < steps; ++step) {
        cb.setBindGroup(step % 2 == 0 ? s.there : s.back);
        cb.dispatch(s.n, 1);
    }
}

// Every element of an array, read from where it lives. The call comes back
// when the GPU has computed them. A texture is read a row at a time: a
// framebuffer hands an integer texel back as four lanes, and a row of those
// is a buffer of a sensible size where the whole array is not. Leaves
// GL_COPY_READ_BUFFER and the framebuffer unbound.
inline std::vector<uint32_t> all(const glcb::Device& dev, glcb::ArrayId array, uint32_t n) {
    std::vector<uint32_t> x(n);
    if (dev.home(array) == glcb::kernel::Home::Buffer) {
        glBindBuffer(GL_COPY_READ_BUFFER, dev.buffer(array));
        glcb::readBoundBuffer(GL_COPY_READ_BUFFER, n * 4, reinterpret_cast<uint8_t*>(x.data()));
        glBindBuffer(GL_COPY_READ_BUFFER, 0);
        return x;
    }
    const glcb::kernel::Fold fold = glcb::kernel::fold(n, dev.caps().textureSize);
    GLuint f = 0;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dev.texture(array), 0);
    std::vector<uint32_t> row(size_t(fold.width) * 4);
    for (uint32_t done = 0; done < n; done += fold.width) {
        const uint32_t count = n - done < fold.width ? n - done : fold.width;
        glReadPixels(0, GLint(done / fold.width), GLsizei(count), 1, GL_RGBA_INTEGER, GL_UNSIGNED_INT, row.data());
        for (uint32_t i = 0; i < count; ++i) x[done + i] = row[size_t(i) * 4];
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &f);
    return x;
}

// The first element only: the cheapest read that waits for a run.
inline uint32_t first(const glcb::Device& dev, glcb::ArrayId array) {
    uint32_t x = 0;
    if (dev.home(array) == glcb::kernel::Home::Buffer) {
        glBindBuffer(GL_COPY_READ_BUFFER, dev.buffer(array));
        glcb::readBoundBuffer(GL_COPY_READ_BUFFER, 4, reinterpret_cast<uint8_t*>(&x));
        glBindBuffer(GL_COPY_READ_BUFFER, 0);
        return x;
    }
    GLuint f = 0;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dev.texture(array), 0);
    uint32_t texel[4] = {};
    glReadPixels(0, 0, 1, 1, GL_RGBA_INTEGER, GL_UNSIGNED_INT, texel);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &f);
    return texel[0];
}

// Empty if every element of both arrays is what `steps` steps leave there, an
// even number of at least 2; else how many are not and the first of them. A
// step too many or too few, a step that did not reach all of an array, or one
// element computed wrongly anywhere in it shows here.
inline std::string wrong(const glcb::Device& dev, const Stage& s, uint64_t steps) {
    const Expected want = expected(s.story, s.n, steps);
    const auto differs = [&](const char* which, glcb::ArrayId array, const std::vector<uint32_t>& expect) {
        const std::vector<uint32_t> got = all(dev, array, s.n);
        const Accuracy found = compare(got.data(), expect.data(), s.n);
        if (found.ok()) return std::string();
        return "after " + std::to_string(steps) + " steps " + std::to_string(found.wrong) + " of " +
               std::to_string(s.n) + " elements of " + which + " are wrong, the first at " +
               std::to_string(found.at) + ": " + std::to_string(got[found.at]) + ", not " +
               std::to_string(expect[found.at]);
    };
    const std::string a = differs("a", s.a, want.a);
    return a.empty() ? differs("b", s.b, want.b) : a;
}

}  // namespace bench
