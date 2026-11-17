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
//   blend    floats: keeps 0.999 of its element and adds the element's share
//            (story.h); judged in ulps from the CPU's result, not counted
//   gather   reads the other array back to front and adds 1; over buffers the
//            device copies the array into a texture before every step
//   feedback | grid   arrays in buffers (transform feedback) or in textures (a triangle)
#pragma once

#include "bench/story.h"
#include "glcb/glcb.h"
#include "glcb/kernel.h"

#include <cstdint>
#include <string>
#include <type_traits>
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

// Keeps 0.999 of its element and adds the element's share: story.h's
// blendStep(), which is what the CPU expects of it.
inline glcb::kernel::Kernel blendKernel() {
    glcb::kernel::Kernel k;
    k.name = "blend";
    k.in = k.out = {{"x", {glcb::kernel::Scalar::F32, 1}}};
    k.body = "s.x = s.x * 0.999 + float(gid % 1021) * 4.76837158203125e-07;";  // 2 to the minus 21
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
    const glcb::kernel::Type type{story.floats ? glcb::kernel::Scalar::F32 : glcb::kernel::Scalar::U32, 1};
    const glcb::kernel::Kernel kernel = story.floats ? blendKernel() : story.gathers ? gatherKernel() : stepKernel();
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
    if (story.floats) {
        const std::vector<float> start = blend(n, 0);
        s.a = dev.createArray(type, n, start.data(), home, &why);
    } else {
        std::vector<uint32_t> start(n);
        for (uint32_t i = 0; i < n; ++i) start[i] = kStart + i;
        s.a = dev.createArray(type, n, start.data(), home, &why);
    }
    s.b = dev.createArray(type, n, nullptr, home, &why);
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

// How a framebuffer hands back a texel of T: always four lanes.
template <class T>
void readTexels(GLint row, GLsizei count, T* lanes) {
    const bool floats = std::is_floating_point<T>::value;
    glReadPixels(0, row, count, 1, floats ? GL_RGBA : GL_RGBA_INTEGER, floats ? GL_FLOAT : GL_UNSIGNED_INT, lanes);
}

// The first `count` elements of an array of T (uint32_t or float), read from
// where it lives. The call comes back when the GPU has computed them: a page
// has no other way to wait for that. A texture is read a row at a time: a
// row of four-lane texels is a buffer of a sensible size where the whole
// array is not. Leaves GL_COPY_READ_BUFFER and the framebuffer unbound.
template <class T>
std::vector<T> some(const glcb::Device& dev, glcb::ArrayId array, uint32_t n, uint32_t count) {
    std::vector<T> x(count);
    if (dev.home(array) == glcb::kernel::Home::Buffer) {
        glBindBuffer(GL_COPY_READ_BUFFER, dev.buffer(array));
        glcb::readBoundBuffer(GL_COPY_READ_BUFFER, count * 4, reinterpret_cast<uint8_t*>(x.data()));
        glBindBuffer(GL_COPY_READ_BUFFER, 0);
        return x;
    }
    const glcb::kernel::Fold fold = glcb::kernel::fold(n, dev.caps().textureSize);
    GLuint f = 0;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dev.texture(array), 0);
    std::vector<T> row(size_t(fold.width) * 4);
    for (uint32_t done = 0; done < count; done += fold.width) {
        const uint32_t width = count - done < fold.width ? count - done : fold.width;
        readTexels(GLint(done / fold.width), GLsizei(width), row.data());
        for (uint32_t i = 0; i < width; ++i) x[done + i] = row[size_t(i) * 4];
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &f);
    return x;
}

// Every element.
template <class T>
std::vector<T> all(const glcb::Device& dev, glcb::ArrayId array, uint32_t n) {
    return some<T>(dev, array, n, n);
}

// The first element only: the cheapest read that waits for a run.
template <class T>
T first(const glcb::Device& dev, glcb::ArrayId array, uint32_t n) {
    return some<T>(dev, array, n, 1).front();
}

// Empty if every element of both arrays is what `steps` steps leave there, an
// even number of at least 2; else what story.h's wrong() says of them.
inline std::string wrong(const glcb::Device& dev, const Stage& s, uint64_t steps) {
    return wrong(s.story, s.n, steps, all<uint32_t>(dev, s.a, s.n), all<uint32_t>(dev, s.b, s.n));
}

// The blend story is judged twice, in ulps from what the CPU computes
// (story.h), over every element.
//
// Before anything is timed: kAccuracySteps steps from the start, against the
// same steps on the CPU. That is how far a device drifts over a run, and it
// would show a step too many or too few, or one that missed part of the array.
// `extraSteps` makes the CPU take that many more, for the run that has to
// fail. Call it on a stage nothing has stepped yet; the arrays are left
// kAccuracySteps on, which is as good a place to start timing from as any.
constexpr uint32_t kAccuracySteps = 64;

inline Drift accuracyRun(glcb::Device& dev, const Stage& s, uint32_t extraSteps) {
    glcb::PassDesc pass;
    pass.raster = false;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    record(cb, s, kAccuracySteps, /*oneRepeat=*/true);
    dev.submit(pass, cb);
    const Drift drift = judge("a", all<float>(dev, s.a, s.n), blend(s.n, uint64_t(kAccuracySteps) + extraSteps),
                              ulpsAllowedAfter(kAccuracySteps));
    dev.invalidate();  // the read bound things of its own
    return drift;
}

// After the timing: one more step from wherever the timed runs left the
// elements, against that one step on the CPU. However many steps were timed,
// the device still computes every element to within kUlpsAStep.
inline Drift oneMoreStep(glcb::Device& dev, const Stage& s) {
    const std::vector<float> before = all<float>(dev, s.a, s.n);
    dev.invalidate();
    glcb::PassDesc pass;
    pass.raster = false;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    cb.setComputePipeline(s.pipeline);
    cb.setBindGroup(s.there);
    cb.dispatch(s.n, 1);
    dev.submit(pass, cb);
    std::vector<float> want(s.n);
    for (uint32_t i = 0; i < s.n; ++i) want[i] = blendStep(before[i], i);
    const Drift drift = judge("b", all<float>(dev, s.b, s.n), want, kUlpsAStep);
    dev.invalidate();
    return drift;
}

}  // namespace bench
