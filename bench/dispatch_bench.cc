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
// copies/step is how often a step had the device copy a gathered array's
// buffer into its texture (Device::gatherCopies): 1 for the gather story over
// buffers, which is why that one is slow, and 0 for the others.
//
// Every benchmark checks the numbers it produced, the copies the device
// counted and the GL error flag, and the program exits with 1 if one of them
// is wrong: a benchmark of a computation that did not happen measures
// nothing. --expect_extra_step makes every benchmark expect one step more
// than it runs, --expect_extra_last_step does the same to the blend story's
// step after the timing alone, and --expect_extra_copy makes every benchmark
// expect one copy more than its steps call for; dispatch_bench_test uses them
// to see that exit status.
//
// --angle_backend=gl makes ANGLE draw with the desktop OpenGL driver instead
// of what it picks itself (on Windows, Direct3D 11): the same card, another
// driver. --angle_backend=gles is ANGLE on the system's EGL, which needs no
// display. The program exits with 1 if the backend does not start, and for a
// name it does not know.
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
#include <memory>
#include <optional>
#include <string>

namespace {

int g_wrong = 0;            // benchmarks whose result was not what was computed
uint32_t g_extraSteps = 0;  // steps expected beyond the ones run: --expect_extra_step
uint32_t g_extraLastSteps = 0;  // and in the blend story's step after the timing: --expect_extra_last_step
uint32_t g_extraCopies = 0;     // copies expected beyond the ones the steps call for: --expect_extra_copy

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
    // The steps of the frames. The blend story ran more, before and after
    // them, but a story that gathers nothing has no copy to count in any.
    const uint64_t ran = frames * steps;
    const std::string miscopied = bench::miscopied(dev, stage, ran, g_extraCopies);
    if (!miscopied.empty()) return fail(state, miscopied);
    state.counters["copies/step"] = double(dev.gatherCopies()) / double(ran);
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

// The name after --angle_backend= if `argument` is that flag, else null.
const char* backendIn(const char* argument) {
    const char* const flag = "--angle_backend=";
    const size_t length = std::strlen(flag);
    return std::strncmp(argument, flag, length) == 0 ? argument + length : nullptr;
}

// The backend the arguments name, the last if there are several, or null.
const char* backendAskedFor(int argc, char** argv) {
    const char* name = nullptr;
    for (int i = 1; i < argc; ++i)
        if (backendIn(argv[i])) name = backendIn(argv[i]);
    return name;
}

}  // namespace

int main(int argc, char** argv) {
    // The context comes first: the benchmarks' context lines are read from it.
    const char* const asked = backendAskedFor(argc, argv);
    const std::optional<realgl::Backend> backend = asked ? realgl::backendNamed(asked) : std::nullopt;
    if (asked && !backend) {
        std::fprintf(stderr, "--angle_backend=%s: no such backend (gl and gles are the ones to name)\n", asked);
        return 1;
    }
    const std::unique_ptr<const realgl::Headless> made =
        backend ? std::make_unique<const realgl::Headless>(*backend, /*webglCompatible=*/true, 64, 64)
                : std::make_unique<const realgl::Headless>(/*webglCompatible=*/true, 64, 64);
    const realgl::Headless& context = *made;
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
    // The program's own flag, taken out before the library reads the rest.
    int kept = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--expect_extra_step") == 0) g_extraSteps = 1;
        else if (std::strcmp(argv[i], "--expect_extra_last_step") == 0) g_extraLastSteps = 1;
        else if (std::strcmp(argv[i], "--expect_extra_copy") == 0) g_extraCopies = 1;
        else if (backendIn(argv[i])) continue;  // read above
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
