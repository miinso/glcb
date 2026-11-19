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
// The solve stories (bench/solvers.h) take a Poisson problem through Jacobi
// steps (relax) or conjugate gradient iterations (cg), all in textures. Their
// steps come in solves of 16 from zero, a restart before each, so `steps` is
// a multiple of 16 and s/step has a sixteenth of a restart in it. After the
// last frame x is compared with the CPU's solve:
// Jacobi to the bit, conjugate gradients in ulps of the largest element of x
// (bench/solve.h has what is allowed and why), which ulp_of_largest/16
// reports. Every solve leaves the same x, so the restarts also count the
// solves on the device, and the count is compared with the steps that were
// timed.
//
// relax/eigen and cg/eigen are the same solves on the CPU, by Eigen
// (bench/eigen_solve.h): no device, and a sparse matrix where a device has a
// kernel. relax/eigen_stencil and cg/eigen_stencil are Eigen with no matrix,
// the stencil written out a row at a time, which is about the best a CPU does
// on a grid. They are what a device's s/step is set against, on the machine
// the program runs on; the context lines say which instruction sets Eigen
// was compiled for and how many threads it takes. Both are one thread and
// SSE2 unless the program is built with --config=cpu_best (AVX2 with fused
// multiply-adds, and OpenMP). x is compared
// with the same reference, to what Eigen is allowed, and the steps Eigen
// says it took with the steps the time is divided by.
//
// cg/grid/again/<part> is the solve by conjugate gradients with one of the
// five parts of an iteration (bench/solve.h) taken four times more. A part
// writes nothing it reads, so x is the same x and is checked the same; what
// the row has more than cg/grid/dispatches is four times that part. s/part
// is that difference by four: what the part takes of an iteration. It is
// there when the plain solve of that size ran earlier in the same run.
// draws/step on a solve's row is how many dispatches the device drew a step
// (Device::dispatches), the restarts' among them, and is held to what the
// steps call for.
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
// expect one copy more than its steps call for (the solves by Eigen have no
// device to copy on, and ignore it), --expect_extra_solve
// makes a solve story expect one solve more than it restarted, and
// --expect_extra_draw one dispatch more than the device drew for it;
// dispatch_bench_test uses them to see that exit status. The program also
// exits with 1 if no benchmark has
// the name asked for: a run of nothing has checked nothing.
//
// --large adds grids of 4096 and 8192 a side (16777216 and 67108864 unknowns)
// to the device's two solves: for a graphics card, and too long on a CPU
// rasterizer to be taken unasked. --texture_side=N holds every device to
// textures of N texels a side where the context allows more, which gives an
// array the rows it has in every context of that size: 67108864 unknowns are
// 8192 rows of 8192 at 8192 a side and 16384 rows of 4096 where a texture
// may be that tall. A solve is judged against the reference folded as the
// device's context folds.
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
#include "bench/eigen_solve.h"
#include "bench/solvers.h"
#include "bench/stories.h"
#include "glcb/angle.h"
#include "test/real_gl/headless.h"

#include <benchmark/benchmark.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <string>

namespace {

int g_wrong = 0;            // benchmarks whose result was not what was computed
bool g_large = false;         // the grids of 4096 and 8192 a side are among the solves: --large
uint32_t g_textureSide = 0;   // the side every device is held to, 0 for the context's own: --texture_side
uint32_t g_extraSteps = 0;  // steps expected beyond the ones run: --expect_extra_step
uint32_t g_extraLastSteps = 0;  // and in the blend story's step after the timing: --expect_extra_last_step
uint32_t g_extraCopies = 0;     // copies expected beyond the ones the steps call for: --expect_extra_copy
uint32_t g_extraSolves = 0;     // solves expected beyond the ones a solve story restarted: --expect_extra_solve
uint32_t g_extraDraws = 0;      // dispatches expected beyond the ones a solve story's steps call for: --expect_extra_draw

constexpr uint32_t kTakenAgain = 4;  // times more a part is taken in the rows that time it
// Seconds a plain iteration of conjugate gradients took in this run, by its
// unknowns: what the rows with a part taken again are taken from.
std::map<uint32_t, double> g_plainIteration;

void fail(benchmark::State& state, const std::string& why) {
    ++g_wrong;
    state.SkipWithError(why);
}

// Elements a second through the steps, and the time of a step.
void rates(benchmark::State& state, uint32_t n, uint32_t steps) {
    state.SetItemsProcessed(int64_t(state.iterations()) * n * steps);
    state.counters["s/step"] = benchmark::Counter(double(state.iterations()) * steps,
                                                  benchmark::Counter::kIsRate | benchmark::Counter::kInvert);
}

void run(benchmark::State& state, bench::Story story, bool oneRepeat) {
    const uint32_t n = uint32_t(state.range(0)), steps = uint32_t(state.range(1));
    // A WebGL-compatible context has its extensions off until the device asks:
    // the blend story over textures draws into float textures.
    glcb::Device dev(glcb::angle::api([](const char* name) { return eglGetProcAddress(name); }), g_textureSide);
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
    rates(state, n, steps);
}

// A solve story: a frame is steps / 16 solves. With a part of the iteration
// taken again the solve is the same and its time is the part's more.
void runSolve(benchmark::State& state, bench::Solver solver, bench::Again again = bench::Again{}) {
    const uint32_t n = uint32_t(state.range(0)), steps = uint32_t(state.range(1));
    glcb::Device dev(glcb::angle::api([](const char* name) { return eglGetProcAddress(name); }), g_textureSide);
    const bench::SolveStage stage = bench::solveStage(dev, solver, n);
    if (!stage.ok()) return fail(state, stage.why);

    glcb::PassDesc pass;
    pass.raster = false;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const uint32_t solves = steps / bench::kSolveSteps;
    uint64_t frames = 0;
    const auto frame = [&] {
        cb.reset();
        bench::record(cb, stage, frames++ * solves, solves, again);
        dev.submit(pass, cb);
        glFinish();
    };

    frame();  // not timed
    const auto start = std::chrono::steady_clock::now();
    for (auto _ : state) frame();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const bench::Drift last = bench::judgeSolve(dev, stage, g_extraSteps);
    const GLenum error = glGetError();
    if (error != GL_NO_ERROR) return fail(state, "GL error " + std::to_string(error));
    if (!last.wrong.empty()) return fail(state, last.wrong);
    // The steps the time is divided by, and the solves the device counted.
    const uint64_t ran = (uint64_t(state.iterations()) + 1) * steps;
    const std::string mistallied = bench::mistallied(dev, stage, ran, g_extraSolves);
    if (!mistallied.empty()) return fail(state, mistallied);
    const std::string miscopied = bench::miscopied(dev, stage, ran, g_extraCopies);
    if (!miscopied.empty()) return fail(state, miscopied);
    const std::string misdrawn = bench::misdrawn(solver, n, ran, dev.dispatches(), again, g_extraDraws);
    if (!misdrawn.empty()) return fail(state, misdrawn);
    state.counters["copies/step"] = double(dev.gatherCopies()) / double(ran);
    state.counters["draws/step"] = double(dev.dispatches()) / double(ran);
    state.counters["ulp_of_largest/" + std::to_string(bench::kSolveSteps)] = double(last.worst);
    rates(state, n, steps);
    if (solver != bench::Solver::Cg) return;
    // What the timed steps took each, kept or taken from the plain solve's.
    const double iteration = seconds / (double(state.iterations()) * steps);
    if (again.extra == 0) g_plainIteration[n] = iteration;
    else if (g_plainIteration.count(n) != 0)
        state.counters["s/part"] = bench::spent(g_plainIteration[n], iteration, again.extra);
}

// The same solves on the CPU, by Eigen with a matrix (eigen::Solve) or with
// none (eigen::StencilSolve): a frame is steps / 16 solves.
template <class AnySolve>
void runEigen(benchmark::State& state, bench::Solver solver) {
    const uint32_t n = uint32_t(state.range(0)), steps = uint32_t(state.range(1));
    AnySolve solve(solver, n);
    const uint32_t solves = steps / bench::kSolveSteps;
    const auto frame = [&] {
        for (uint32_t i = 0; i < solves; ++i) solve.run();
    };

    frame();  // not timed
    for (auto _ : state) frame();
    const bench::Drift last = bench::eigen::judge(solve, g_extraSteps);
    if (!last.wrong.empty()) return fail(state, last.wrong);
    // The steps the time is divided by, and the steps Eigen says it took.
    const uint64_t ran = (uint64_t(state.iterations()) + 1) * steps;
    const std::string miscounted = bench::eigen::miscounted(solve.steps(), ran, g_extraSolves);
    if (!miscounted.empty()) return fail(state, miscounted);
    state.counters["ulp_of_largest/" + std::to_string(bench::kSolveSteps)] = double(last.worst);
    state.SetLabel(solve.method());  // the row says what ran, whatever its name
    rates(state, n, steps);
}

benchmark::Benchmark* timed(benchmark::Benchmark* made) {
    return made->ArgNames({"n", "steps"})->UseRealTime()->Unit(benchmark::kMicrosecond);
}

void add(bench::Story story, bool oneRepeat) {
    const std::string name = bench::name(story) + (oneRepeat ? "/repeat" : "/dispatches");
    timed(benchmark::RegisterBenchmark(name, [=](benchmark::State& state) { run(state, story, oneRepeat); }))
        ->Args({1 << 10, 64})   // what a step costs
        ->Args({1 << 16, 16})
        ->Args({1 << 20, 4});   // how fast elements go through
}

// The grids of a solve: 32, 256, 1024 and 2048 a side.
benchmark::Benchmark* solves(benchmark::Benchmark* made) {
    return timed(made)
        ->Args({1 << 10, 4 * bench::kSolveSteps})  // what a step costs
        ->Args({1 << 16, bench::kSolveSteps})
        ->Args({1 << 20, bench::kSolveSteps})
        ->Args({1 << 22, bench::kSolveSteps});     // how fast elements go through
}

// On the device Jacobi's steps are one repeat command a solve, an iteration
// of conjugate gradients is dispatches. Then the same solver by Eigen, with
// a matrix and with none.
void add(bench::Solver solver) {
    const std::string name = bench::name(solver) + (solver == bench::Solver::Relax ? "/repeat" : "/dispatches");
    solves(benchmark::RegisterBenchmark(name, [=](benchmark::State& state) { runSolve(state, solver); }));
    if (g_large)  // 4096 and 8192 a side
        timed(benchmark::RegisterBenchmark(name, [=](benchmark::State& state) { runSolve(state, solver); }))
            ->Args({1 << 24, bench::kSolveSteps})
            ->Args({1 << 26, bench::kSolveSteps});
    if (solver == bench::Solver::Cg)
        for (const bench::Part part : bench::kParts)
            solves(benchmark::RegisterBenchmark(
                bench::name(solver) + "/again/" + bench::name(part),
                [=](benchmark::State& state) { runSolve(state, solver, bench::Again{part, kTakenAgain}); }));
    const std::string byEigen = std::string(solver == bench::Solver::Relax ? "relax" : "cg") + "/eigen";
    solves(benchmark::RegisterBenchmark(
        byEigen, [=](benchmark::State& state) { runEigen<bench::eigen::Solve>(state, solver); }));
    solves(benchmark::RegisterBenchmark(
        byEigen + "_stencil", [=](benchmark::State& state) { runEigen<bench::eigen::StencilSolve>(state, solver); }));
}

// The side after --texture_side= if `argument` is that flag, else null.
const char* textureSideIn(const char* argument) {
    const char* const flag = "--texture_side=";
    return std::strncmp(argument, flag, std::strlen(flag)) == 0 ? argument + std::strlen(flag) : nullptr;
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
    benchmark::AddCustomContext("eigen_simd", Eigen::SimdInstructionSetsInUse());
    benchmark::AddCustomContext("eigen_threads", std::to_string(Eigen::nbThreads()));
    // The program's own flags, taken out before the library reads the rest,
    // and before the benchmarks are made: two of them say which there are.
    int kept = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--expect_extra_step") == 0) g_extraSteps = 1;
        else if (std::strcmp(argv[i], "--expect_extra_last_step") == 0) g_extraLastSteps = 1;
        else if (std::strcmp(argv[i], "--expect_extra_copy") == 0) g_extraCopies = 1;
        else if (std::strcmp(argv[i], "--expect_extra_solve") == 0) g_extraSolves = 1;
        else if (std::strcmp(argv[i], "--expect_extra_draw") == 0) g_extraDraws = 1;
        else if (std::strcmp(argv[i], "--large") == 0) g_large = true;
        else if (const char* const side = textureSideIn(argv[i])) {
            char* end = nullptr;
            const unsigned long asked = std::strtoul(side, &end, 10);
            if (asked == 0 || asked > 0xffffffffu || *end != '\0') {
                std::fprintf(stderr, "--texture_side=%s: a side is a number of texels, 1 or more\n", side);
                return 1;
            }
            g_textureSide = uint32_t(asked);
        } else if (backendIn(argv[i])) continue;  // read above
        else argv[kept++] = argv[i];
    }
    argc = kept;
    GLint contextSide = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &contextSide);
    const uint32_t side = g_textureSide != 0 && g_textureSide < uint32_t(contextSide) ? g_textureSide : uint32_t(contextSide);
    benchmark::AddCustomContext("texture_side", std::to_string(side));  // of every device of the run
    for (const bool grid : {false, true}) {
        add({grid, /*gathers=*/false}, /*oneRepeat=*/true);
        add({grid, /*gathers=*/false}, /*oneRepeat=*/false);
        add({grid, /*gathers=*/true}, /*oneRepeat=*/true);
        add({grid, /*gathers=*/false, /*floats=*/true}, /*oneRepeat=*/true);
    }
    add(bench::Solver::Relax);
    add(bench::Solver::Cg);
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    const size_t matched = benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    if (g_wrong != 0) std::fprintf(stderr, "%d benchmark(s) did not compute what they timed\n", g_wrong);
    if (matched == 0) std::fprintf(stderr, "no benchmark has that name: nothing was run\n");
    return g_wrong == 0 && matched != 0 ? 0 : 1;
}
