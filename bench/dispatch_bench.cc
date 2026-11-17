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
// A name says what is run: a story of bench/stories.h (step | gather, over
// feedback | grid), then
//   repeat | dispatches     the steps as one repeat command, or as a bind group and a dispatch each
//
// The blend story steps floats, and reports how far the device is from the
// CPU's result: ulp/64 after 64 steps from the start, ulp/step in the one step
// after the timed ones (bench/story.h has what is allowed and why).
//
// Every benchmark checks the numbers it produced and the GL error flag, and
// the program exits with 1 if one of them is wrong: a benchmark of a
// computation that did not happen measures nothing. --expect_extra_step makes
// every benchmark expect one step more than it runs, and
// --expect_extra_last_step does the same to the blend story's step after the
// timing alone; dispatch_bench_test uses them to see that exit status.
//
// The driver decides what the numbers mean. On Mesa llvmpipe (this
// repository's CI, any machine without a graphics card) they time a CPU
// rasterizer.
#include "bench/stories.h"
#include "glcb/angle.h"
#include "test/real_gl/headless.h"

#include <benchmark/benchmark.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_wrong = 0;            // benchmarks whose result was not what was computed
uint32_t g_extraSteps = 0;  // steps expected beyond the ones run: --expect_extra_step
uint32_t g_extraLastSteps = 0;  // and in the blend story's step after the timing: --expect_extra_last_step

void fail(benchmark::State& state, const std::string& why) {
    ++g_wrong;
    state.SkipWithError(why);
}

void run(benchmark::State& state, bench::Story story, bool oneRepeat) {
    const uint32_t n = uint32_t(state.range(0)), steps = uint32_t(state.range(1));
    // A WebGL-compatible context has its extensions off until the device asks:
    // the blend story over textures draws into float textures.
    glcb::Device dev(glcb::angle::api([](const char* name) { return eglGetProcAddress(name); }));
    const bench::Stage stage = bench::stage(dev, story, n);
    if (!stage.ok()) return fail(state, stage.why);

    glcb::PassDesc pass;
    pass.raster = false;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const auto frame = [&] {
        cb.reset();
        bench::record(cb, stage, steps, oneRepeat);
        dev.submit(pass, cb);
        glFinish();
    };

    bench::Drift drift;  // the blend story: how far the device is from the CPU after a run of steps
    if (story.floats) {
        drift = bench::accuracyRun(dev, stage, g_extraSteps);
        if (!drift.wrong.empty()) return fail(state, drift.wrong);
    }
    frame();  // not timed
    for (auto _ : state) frame();

    const uint64_t frames = uint64_t(state.iterations()) + 1;
    bench::Drift last;  // and in the one step after the timed ones
    if (story.floats) last = bench::oneMoreStep(dev, stage, g_extraLastSteps);
    const std::string wrong = story.floats ? last.wrong : bench::wrong(dev, stage, frames * steps + g_extraSteps);
    const GLenum error = glGetError();
    if (error != GL_NO_ERROR) return fail(state, "GL error " + std::to_string(error));
    if (!wrong.empty()) return fail(state, wrong);
    if (story.floats) {
        state.counters["ulp/" + std::to_string(bench::kAccuracySteps)] = double(drift.worst);
        state.counters["ulp/step"] = double(last.worst);
    }
    state.SetItemsProcessed(int64_t(state.iterations()) * n * steps);
    state.counters["s/step"] = benchmark::Counter(double(state.iterations()) * steps,
                                                  benchmark::Counter::kIsRate | benchmark::Counter::kInvert);
}

void add(bench::Story story, bool oneRepeat) {
    const std::string name = bench::name(story) + (oneRepeat ? "/repeat" : "/dispatches");
    benchmark::RegisterBenchmark(name, [=](benchmark::State& state) { run(state, story, oneRepeat); })
        ->ArgNames({"n", "steps"})
        ->Args({1 << 10, 64})   // what a step costs
        ->Args({1 << 16, 16})
        ->Args({1 << 20, 4})    // how fast elements go through
        ->UseRealTime()
        ->Unit(benchmark::kMicrosecond);
}

// TEMPORARY PROBE (not to be merged): why is the blend story over textures
// slower than the step story on a graphics card, and only at large sizes?
// Times a kernel over textures from a chosen start; checks only the GL error.
struct Probe {
    const char* name;
    bool floats;
    const char* body;
    int start;       // 0 ordered (as the stories), 1 scrambled, 2 one value everywhere
    bool readFirst;  // read every element back before the clock starts, as the blend story's accuracy run does
};

uint32_t scrambled(uint32_t i) {
    uint32_t h = i * 2654435761u;
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    return h;
}

void probe(benchmark::State& state, Probe p) {
    using glcb::kernel::Home;
    const uint32_t n = uint32_t(state.range(0)), steps = uint32_t(state.range(1));
    glcb::Device dev(glcb::angle::api([](const char* name) { return eglGetProcAddress(name); }));
    const glcb::kernel::Type type{p.floats ? glcb::kernel::Scalar::F32 : glcb::kernel::Scalar::U32, 1};
    glcb::kernel::Kernel kernel;
    kernel.name = "probe";
    kernel.in = kernel.out = {{"x", type}};
    kernel.body = p.body;
    const glcb::kernel::Program program{{&kernel}};
    glcb::kernel::Layout layout;
    layout.in.assign(1, Home::Texture);
    layout.out.assign(1, Home::Texture);
    bench::Stage s;
    s.n = n;
    std::string why;
    s.pipeline = dev.createComputePipeline(program, layout, &why);
    if (!s.pipeline) return fail(state, "no pipeline: " + why);
    if (p.floats) {
        std::vector<float> start(n);
        for (uint32_t i = 0; i < n; ++i)
            start[i] = p.start == 0 ? bench::blendStart(i)
                       : p.start == 1 ? 1.0f + float(scrambled(i) & 0x7fffffu) / 8388608.0f
                                      : 1.5f;
        s.a = dev.createArray(type, n, start.data(), Home::Texture, &why);
    } else {
        std::vector<uint32_t> start(n);
        for (uint32_t i = 0; i < n; ++i) start[i] = p.start == 0 ? bench::kStart + i : p.start == 1 ? scrambled(i) : 7u;
        s.a = dev.createArray(type, n, start.data(), Home::Texture, &why);
    }
    s.b = dev.createArray(type, n, nullptr, Home::Texture, &why);
    if (!s.a || !s.b) return fail(state, "no array: " + why);
    const std::vector<glcb::Bind> none, isA{{"x", s.a}}, isB{{"x", s.b}};
    s.there = dev.createBindGroup(s.pipeline, isA, isB, none, &why);
    s.back = dev.createBindGroup(s.pipeline, isB, isA, none, &why);
    if (!s.there || !s.back) return fail(state, "no bind group: " + why);

    glcb::PassDesc pass;
    pass.raster = false;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const auto frame = [&] {
        cb.reset();
        bench::record(cb, s, steps, /*oneRepeat=*/true);
        dev.submit(pass, cb);
        glFinish();
    };
    if (p.readFirst) {
        frame();
        if (p.floats) (void)bench::all<float>(dev, s.a, n);
        else (void)bench::all<uint32_t>(dev, s.a, n);
        dev.invalidate();
    }
    frame();  // not timed
    for (auto _ : state) frame();
    const GLenum error = glGetError();
    if (error != GL_NO_ERROR) return fail(state, "GL error " + std::to_string(error));
    state.SetItemsProcessed(int64_t(state.iterations()) * n * steps);
    state.counters["s/step"] = benchmark::Counter(double(state.iterations()) * steps,
                                                  benchmark::Counter::kIsRate | benchmark::Counter::kInvert);
}

void addProbes() {
    struct Body {
        const char* name;
        bool floats;
        const char* body;
    };
    const Body bodies[] = {
        {"u_copy", false, "s.x = s.x;"},
        {"u_add", false, "s.x = s.x + 1u;"},
        {"u_mod", false, "s.x = s.x + uint(gid % 1021 == 2000 ? 2 : 1);"},
        {"f_copy", true, "s.x = s.x;"},
        {"f_add", true, "s.x = s.x + 1.0;"},
        {"f_scale", true, "s.x = s.x * 0.999 + 4.76837158203125e-07;"},
        {"f_blend", true, "s.x = s.x * 0.999 + float(gid % 1021) * 4.76837158203125e-07;"},
    };
    const char* starts[] = {"ordered", "scrambled", "same"};
    for (const Body& body : bodies)
        for (int start = 0; start < 3; ++start)
            for (const bool readFirst : {false, true}) {
                if (readFirst && start != 0) continue;
                const Probe p{body.name, body.floats, body.body, start, readFirst};
                const std::string name =
                    std::string("probe/") + body.name + "/" + starts[start] + (readFirst ? "/read_first" : "");
                benchmark::RegisterBenchmark(name, [=](benchmark::State& state) { probe(state, p); })
                    ->ArgNames({"n", "steps"})
                    ->Args({1 << 16, 16})
                    ->Args({1 << 20, 4})
                    ->Args({1 << 22, 4})
                    ->UseRealTime()
                    ->Unit(benchmark::kMicrosecond);
            }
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
        add({grid, /*gathers=*/false}, /*oneRepeat=*/true);
        add({grid, /*gathers=*/false}, /*oneRepeat=*/false);
        add({grid, /*gathers=*/true}, /*oneRepeat=*/true);
        add({grid, /*gathers=*/false, /*floats=*/true}, /*oneRepeat=*/true);
    }
    addProbes();
    // The program's own flag, taken out before the library reads the rest.
    int kept = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--expect_extra_step") == 0) g_extraSteps = 1;
        else if (std::strcmp(argv[i], "--expect_extra_last_step") == 0) g_extraLastSteps = 1;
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
