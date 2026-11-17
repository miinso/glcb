// Benchmark: compute dispatches on a real GLES 3.0 driver (headless ANGLE
// with WebGL2's validation on, as in //test/real_gl).
//
//   bazel run -c opt //bench:dispatch_bench
//   bazel run -c opt //bench:dispatch_bench -- --benchmark_filter=grid
//
// Method, after ANGLE's own perf tests (src/tests/perf_tests): the steps of
// an iteration are recorded, submitted back to back and followed by one
// glFinish, and the clock is the wall's. An iteration is therefore a frame
// that does `steps` dispatches over `n` elements: recording, replay and the
// driver's work until everything has been drawn. A first iteration runs
// before the clock starts, for whatever the driver does on the first draw.
//
// Two sizes ask two questions. With few elements and many steps the time is
// what a step costs whatever it computes (s/step). With many elements it is
// how fast elements go through (items_per_second, an item being one element
// in one step).
//
// A name says what is run:
//   step     a kernel that adds 1 to every element, ping-ponged between two arrays
//   gather   one that reads the other array back to front and adds 1; over
//            buffers the device copies the array into a texture before every step
//   feedback | grid         arrays in buffers (transform feedback) or in textures (a triangle)
//   repeat | dispatches     the steps as one repeat command, or as a bind group and a dispatch each
//
// Every benchmark checks the numbers it produced and the GL error flag, and
// the program exits with 1 if one of them is wrong: a benchmark of a
// computation that did not happen measures nothing. --expect_extra_step makes
// every benchmark expect one step more than it runs; dispatch_bench_test uses
// it to see that exit status.
//
// The driver decides what the numbers mean. On Mesa llvmpipe (this
// repository's CI, any machine without a graphics card) they time a CPU
// rasterizer.
#include "test/real_gl/headless.h"

#include "glcb/glcb.h"
#include "glcb/kernel.h"

#include <benchmark/benchmark.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using glcb::kernel::Home;
using glcb::kernel::Kernel;
using glcb::kernel::Layout;
using glcb::kernel::Program;
using glcb::kernel::Scalar;
using glcb::kernel::Type;

const Type u32{Scalar::U32, 1};
constexpr uint32_t kStart = 7;  // what every element holds before the first step

int g_wrong = 0;           // benchmarks whose result was not what was computed
uint32_t g_extraSteps = 0;  // steps expected beyond the ones run: --expect_extra_step

struct Story {
    bool grid;       // arrays in textures
    bool gathers;    // the kernel reads the other array through a gather
    bool oneRepeat;  // the steps are one repeat command
};

// Adds 1 to its element.
Kernel stepKernel() {
    Kernel k;
    k.name = "step";
    k.in = k.out = {{"x", u32}};
    k.body = "s.x = s.x + 1u;";
    return k;
}

// Element i becomes the element at the other end of the array it gathers, plus 1.
Kernel gatherKernel() {
    Kernel k;
    k.name = "mirror";
    k.gather = {{"src", u32}};
    k.out = {{"x", u32}};
    k.body = "s.x = load_src(size_src() - 1 - gid) + 1u;";
    return k;
}

// The first and the last element of an array, read from where it lives.
struct Ends {
    uint32_t first = 0, last = 0;
};
Ends read(const glcb::Device& dev, glcb::ArrayId array, uint32_t n) {
    Ends ends;
    if (dev.home(array) == Home::Buffer) {
        glBindBuffer(GL_ARRAY_BUFFER, dev.buffer(array));
        const void* p = glMapBufferRange(GL_ARRAY_BUFFER, 0, GLsizeiptr(n) * 4, GL_MAP_READ_BIT);
        if (p) {
            const uint32_t* x = static_cast<const uint32_t*>(p);
            ends = {x[0], x[n - 1]};
        }
        glUnmapBuffer(GL_ARRAY_BUFFER);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        return ends;
    }
    const glcb::kernel::Fold fold = glcb::kernel::fold(n, dev.caps().textureSize);
    GLuint f = 0;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dev.texture(array), 0);
    uint32_t texel[4] = {};
    glReadPixels(0, 0, 1, 1, GL_RGBA_INTEGER, GL_UNSIGNED_INT, texel);
    ends.first = texel[0];
    glReadPixels(GLint((n - 1) % fold.width), GLint((n - 1) / fold.width), 1, 1, GL_RGBA_INTEGER, GL_UNSIGNED_INT, texel);
    ends.last = texel[0];
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &f);
    return ends;
}

void fail(benchmark::State& state, const std::string& why) {
    ++g_wrong;
    state.SkipWithError(why);
}

void run(benchmark::State& state, Story story) {
    const uint32_t n = uint32_t(state.range(0)), steps = uint32_t(state.range(1));
    const Kernel kernel = story.gathers ? gatherKernel() : stepKernel();
    const Program program{{&kernel}};
    const Home home = story.grid ? Home::Texture : Home::Buffer;
    Layout layout;
    layout.in.assign(kernel.in.size(), home);
    layout.out.assign(kernel.out.size(), home);

    glcb::Device dev;
    std::string why;
    const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, layout, &why);
    if (!pipeline) return fail(state, "no pipeline: " + why);
    const std::vector<uint32_t> start(n, kStart);
    const glcb::ArrayId a = dev.createArray(u32, n, start.data(), home, &why);
    const glcb::ArrayId b = dev.createArray(u32, n, nullptr, home, &why);
    if (!a || !b) return fail(state, "no array: " + why);
    // There reads a and writes b, back the other way: an even number of steps ends in a.
    const std::vector<glcb::Bind> none, isA{{"x", a}}, isB{{"x", b}}, fromA{{"src", a}}, fromB{{"src", b}};
    const glcb::BindGroupId there = story.gathers ? dev.createBindGroup(pipeline, none, isB, fromA, &why)
                                                  : dev.createBindGroup(pipeline, isA, isB, none, &why);
    const glcb::BindGroupId back = story.gathers ? dev.createBindGroup(pipeline, none, isA, fromB, &why)
                                                 : dev.createBindGroup(pipeline, isB, isA, none, &why);
    if (!there || !back) return fail(state, "no bind group: " + why);

    glcb::PassDesc pass;
    pass.raster = false;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const auto frame = [&] {
        cb.reset();
        cb.setComputePipeline(pipeline);
        if (story.oneRepeat) {
            cb.repeat(steps, {there, back}, n, 1);
        } else {
            for (uint32_t s = 0; s < steps; ++s) {
                cb.setBindGroup(s % 2 == 0 ? there : back);
                cb.dispatch(n, 1);
            }
        }
        dev.submit(pass, cb);
        glFinish();
    };

    frame();  // not timed
    for (auto _ : state) frame();

    const uint64_t frames = uint64_t(state.iterations()) + 1;
    const uint32_t want = kStart + uint32_t(frames * steps) + g_extraSteps;
    const Ends got = read(dev, a, n);
    const GLenum error = glGetError();
    if (error != GL_NO_ERROR) return fail(state, "GL error " + std::to_string(error));
    if (got.first != want || got.last != want)
        return fail(state, "after " + std::to_string(frames * steps) + " steps the array starts with " +
                               std::to_string(got.first) + " and ends with " + std::to_string(got.last) + ", not " +
                               std::to_string(want));
    state.SetItemsProcessed(int64_t(state.iterations()) * n * steps);
    state.counters["s/step"] = benchmark::Counter(double(state.iterations()) * steps,
                                                  benchmark::Counter::kIsRate | benchmark::Counter::kInvert);
}

void add(const std::string& name, Story story) {
    benchmark::RegisterBenchmark(name, [story](benchmark::State& state) { run(state, story); })
        ->ArgNames({"n", "steps"})
        ->Args({1 << 10, 64})   // what a step costs
        ->Args({1 << 16, 16})
        ->Args({1 << 20, 4})    // how fast elements go through
        ->UseRealTime()
        ->Unit(benchmark::kMicrosecond);
}

}  // namespace

int main(int argc, char** argv) {
    const realgl::Headless context(/*webglCompatible=*/true, 64, 64);
    if (!context.ok()) {
        std::fprintf(stderr, "no GL context: %s\n", context.error().c_str());
        return 1;
    }
    benchmark::AddCustomContext("gl_renderer", reinterpret_cast<const char*>(glGetString(GL_RENDERER)));
    benchmark::AddCustomContext("gl_version", reinterpret_cast<const char*>(glGetString(GL_VERSION)));
    for (const bool grid : {false, true}) {
        const std::string backend = grid ? "/grid" : "/feedback";
        add("step" + backend + "/repeat", {grid, false, true});
        add("step" + backend + "/dispatches", {grid, false, false});
        add("gather" + backend + "/repeat", {grid, true, true});
    }
    // The program's own flag, taken out before the library reads the rest.
    int kept = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--expect_extra_step") == 0) g_extraSteps = 1;
        else argv[kept++] = argv[i];
    }
    argc = kept;
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    if (g_wrong != 0) std::fprintf(stderr, "%d benchmark(s) did not compute what they timed\n", g_wrong);
    return g_wrong == 0 ? 0 : 1;
}
