// What the benchmarks compute, for the program on a native driver
// (dispatch_bench.cc) and for the page in a browser (dispatch_page.cc): one
// workload on both, so that their numbers can be read side by side.
//
// A story is a kernel stepped back and forth between two arrays of n
// elements, where element i starts at kStart + i. Every step adds 1 to every
// element, so afterwards both arrays say how many steps were run, and their
// two ends that all of every array was computed (wrong()).
//
//   step     adds 1 to its element
//   gather   reads the other array back to front and adds 1; over buffers the
//            device copies the array into a texture before every step
//   feedback | grid   arrays in buffers (transform feedback) or in textures (a triangle)
#pragma once

#include "glcb/glcb.h"
#include "glcb/kernel.h"

#include <cstdint>
#include <string>
#include <vector>

namespace bench {

constexpr uint32_t kStart = 7;  // what element 0 holds before the first step; element i holds i more

struct Story {
    bool grid;     // arrays in textures
    bool gathers;  // the kernel reads the other array through a gather
};

inline std::string name(Story story) {
    return std::string(story.gathers ? "gather" : "step") + (story.grid ? "/grid" : "/feedback");
}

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

// Elements of an array, read from where it lives. The call comes back when
// the GPU has computed them: a page has no other way to wait for that.
// Leaves GL_COPY_READ_BUFFER and the framebuffer unbound.
struct Ends {
    uint32_t first = 0, last = 0;
};

inline Ends read(const glcb::Device& dev, glcb::ArrayId array, uint32_t n, bool both) {
    Ends ends;
    if (dev.home(array) == glcb::kernel::Home::Buffer) {
        std::vector<uint32_t> x(both ? n : 1);
        glBindBuffer(GL_COPY_READ_BUFFER, dev.buffer(array));
        glcb::readBoundBuffer(GL_COPY_READ_BUFFER, uint32_t(x.size() * 4), reinterpret_cast<uint8_t*>(x.data()));
        glBindBuffer(GL_COPY_READ_BUFFER, 0);
        ends = {x.front(), x.back()};
        return ends;
    }
    const glcb::kernel::Fold fold = glcb::kernel::fold(n, dev.caps().textureSize);
    GLuint f = 0;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dev.texture(array), 0);
    uint32_t texel[4] = {};
    glReadPixels(0, 0, 1, 1, GL_RGBA_INTEGER, GL_UNSIGNED_INT, texel);
    ends.first = ends.last = texel[0];
    if (both) {
        glReadPixels(GLint((n - 1) % fold.width), GLint((n - 1) / fold.width), 1, 1, GL_RGBA_INTEGER, GL_UNSIGNED_INT,
                     texel);
        ends.last = texel[0];
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &f);
    return ends;
}

// The first element only: the cheapest read that waits for a run.
inline uint32_t first(const glcb::Device& dev, glcb::ArrayId array, uint32_t n) {
    return read(dev, array, n, /*both=*/false).first;
}

// The first and the last element.
inline Ends ends(const glcb::Device& dev, glcb::ArrayId array, uint32_t n) { return read(dev, array, n, /*both=*/true); }

// Empty if the arrays hold what `steps` steps leave in them, an even number
// of at least 2; else what they hold instead. The last step wrote a, which
// has every element `steps` up; the one before wrote b, one step behind, and
// a gather wrote it back to front. A step too many or too few, or one that
// did not reach the end of an array, shows in one of the four.
inline std::string wrong(const glcb::Device& dev, const Stage& s, uint64_t steps) {
    const uint32_t ran = uint32_t(steps), far = s.n - 1;
    const Ends a = ends(dev, s.a, s.n), b = ends(dev, s.b, s.n);
    const Ends wantA{kStart + ran, kStart + far + ran};
    const Ends wantB = s.story.gathers ? Ends{kStart + far + ran - 1, kStart + ran - 1}
                                       : Ends{kStart + ran - 1, kStart + far + ran - 1};
    if (a.first == wantA.first && a.last == wantA.last && b.first == wantB.first && b.last == wantB.last) return "";
    const auto text = [](Ends e) { return std::to_string(e.first) + " to " + std::to_string(e.last); };
    return "after " + std::to_string(steps) + " steps the arrays go from " + text(a) + " and from " + text(b) +
           ", not from " + text(wantA) + " and from " + text(wantB);
}

}  // namespace bench
