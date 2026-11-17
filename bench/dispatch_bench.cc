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
// Every benchmark checks the numbers it produced and the GL error flag, and
// the program exits with 1 if one of them is wrong: a benchmark of a
// computation that did not happen measures nothing. --expect_extra_step makes
// every benchmark expect one step more than it runs; dispatch_bench_test uses
// it to see that exit status.
//
// The driver decides what the numbers mean. On Mesa llvmpipe (this
// repository's CI, any machine without a graphics card) they time a CPU
// rasterizer.
#include "bench/stories.h"
#include "test/real_gl/headless.h"

#include <benchmark/benchmark.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

using bench::kStart;

int g_wrong = 0;            // benchmarks whose result was not what was computed
uint32_t g_extraSteps = 0;  // steps expected beyond the ones run: --expect_extra_step

void fail(benchmark::State& state, const std::string& why) {
    ++g_wrong;
    state.SkipWithError(why);
}

void run(benchmark::State& state, bench::Story story, bool oneRepeat) {
    const uint32_t n = uint32_t(state.range(0)), steps = uint32_t(state.range(1));
    glcb::Device dev;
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

    frame();  // not timed
    for (auto _ : state) frame();

    const uint64_t frames = uint64_t(state.iterations()) + 1;
    const uint32_t want = kStart + uint32_t(frames * steps) + g_extraSteps;
    const bench::Ends got = bench::ends(dev, stage.a, n);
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
