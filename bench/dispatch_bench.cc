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
#include <memory>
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

// TEMPORARY PROBE (not to be merged): what does it cost to get what a capture
// wrote into a texture, and is there a cheaper way than glTexSubImage2D from
// the buffer? Raw GL: a capture that adds 1, then the copy.
GLuint shader(GLenum type, const std::string& src) {
    const GLuint s = glCreateShader(type);
    const char* text = src.c_str();
    glShaderSource(s, 1, &text, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(s, sizeof log, nullptr, log);
        std::fprintf(stderr, "shader: %s\n%s\n", log, text);
    }
    return s;
}

GLuint program(const std::string& vs, const std::string& fs, const char* capture) {
    const GLuint p = glCreateProgram();
    glAttachShader(p, shader(GL_VERTEX_SHADER, vs));
    glAttachShader(p, shader(GL_FRAGMENT_SHADER, fs));
    if (capture) glTransformFeedbackVaryings(p, 1, &capture, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(p, sizeof log, nullptr, log);
        std::fprintf(stderr, "program: %s\n", log);
        return 0;
    }
    return p;
}

// A program that draws `quads` uvec4 attributes of an instance, 4 * quads
// elements, as one strip of that many texels in a row.
GLuint stripProgram(int quads) {
    const std::string k = std::to_string(quads * 4);
    std::string vs = "#version 300 es\n", fs = "#version 300 es\nprecision highp float;\nprecision highp int;\n";
    for (int q = 0; q < quads; ++q) {
        vs += "layout(location = " + std::to_string(q) + ") in uvec4 a" + std::to_string(q) + ";\n";
        vs += "flat out uvec4 v" + std::to_string(q) + ";\n";
        fs += "flat in uvec4 v" + std::to_string(q) + ";\n";
    }
    vs += "uniform ivec2 shape;\nvoid main() {\n  int first = gl_InstanceID * " + k +
          ";\n  int row = first / shape.x, col = first - row * shape.x;\n"
          "  float x = float(col + ((gl_VertexID & 1) == 0 ? 0 : " + k + "));\n"
          "  float y = float(row + ((gl_VertexID & 2) == 0 ? 0 : 1));\n"
          "  gl_Position = vec4(2.0 * x / float(shape.x) - 1.0, 2.0 * y / float(shape.y) - 1.0, 0.0, 1.0);\n";
    for (int q = 0; q < quads; ++q) vs += "  v" + std::to_string(q) + " = a" + std::to_string(q) + ";\n";
    vs += "}\n";
    fs += "layout(location = 0) out uint o;\nvoid main() {\n  int x = int(gl_FragCoord.x) & " +
          std::to_string(quads * 4 - 1) + ";\n  uvec4 q = v0;\n";
    for (int q = 1; q < quads; ++q) fs += "  if ((x >> 2) == " + std::to_string(q) + ") q = v" + std::to_string(q) + ";\n";
    fs += "  o = q[x & 3];\n}\n";
    return program(vs, fs, nullptr);
}

enum class Copy { None, Pbo, Points, Strips4, Strips8, Strips16, Strips32 };

void copyProbe(benchmark::State& state, Copy how, bool stepped) {
    const uint32_t n = uint32_t(state.range(0)), steps = uint32_t(state.range(1));
    GLint maxSide = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxSide);
    const glcb::kernel::Fold fold = glcb::kernel::fold(n, uint32_t(maxSide));
    const auto w = GLsizei(fold.width), h = GLsizei(fold.rows);
    if (uint32_t(w) * uint32_t(h) != n || w % 32 != 0) return fail(state, "the probe wants full rows of a multiple of 32");
    const int quads = how == Copy::Strips4 ? 1 : how == Copy::Strips8 ? 2 : how == Copy::Strips16 ? 4 : 8;

    std::vector<uint32_t> start(n);
    for (uint32_t i = 0; i < n; ++i) start[i] = bench::countStart(i);
    GLuint buf[2], stepVao[2], stripVao[2], tex = 0, fbo = 0;
    glGenBuffers(2, buf);
    glGenVertexArrays(2, stepVao);
    glGenVertexArrays(2, stripVao);
    for (int b = 0; b < 2; ++b) {
        glBindBuffer(GL_ARRAY_BUFFER, buf[b]);
        glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(n) * 4, b == 0 ? start.data() : nullptr, GL_DYNAMIC_COPY);
        glBindVertexArray(stepVao[b]);
        glEnableVertexAttribArray(0);
        glVertexAttribIPointer(0, 1, GL_UNSIGNED_INT, 0, nullptr);
        glBindVertexArray(stripVao[b]);
        for (int q = 0; q < quads; ++q) {
            glEnableVertexAttribArray(GLuint(q));
            // NOLINTNEXTLINE(performance-no-int-to-ptr)
            glVertexAttribIPointer(GLuint(q), 4, GL_UNSIGNED_INT, quads * 16, reinterpret_cast<const void*>(uintptr_t(q) * 16));
            glVertexAttribDivisor(GLuint(q), 1);
        }
    }
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glActiveTexture(GL_TEXTURE0);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, w, h);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    const std::string nothing = "#version 300 es\nprecision highp float;\nvoid main() {}\n";
    const std::string one = "#version 300 es\nprecision highp float;\nprecision highp int;\nflat in uint v;\n"
                            "layout(location = 0) out uint o;\nvoid main() { o = v; }\n";
    const GLuint step = program("#version 300 es\nlayout(location = 0) in uint x;\nflat out uint y;\n"
                                "void main() { y = x + 1u; gl_Position = vec4(0.0); }\n",
                                nothing, "y");
    const GLuint points = program("#version 300 es\nlayout(location = 0) in uint x;\nuniform ivec2 shape;\nflat out uint v;\n"
                                  "void main() {\n  int row = gl_VertexID / shape.x, col = gl_VertexID - row * shape.x;\n"
                                  "  gl_Position = vec4((float(col) + 0.5) * 2.0 / float(shape.x) - 1.0,\n"
                                  "                     (float(row) + 0.5) * 2.0 / float(shape.y) - 1.0, 0.0, 1.0);\n"
                                  "  gl_PointSize = 1.0;\n  v = x;\n}\n",
                                  one, nullptr);
    const GLuint strips = stripProgram(quads);
    if (!step || !points || !strips) return fail(state, "a probe program did not link");
    for (const GLuint p : {points, strips}) {
        glUseProgram(p);
        glUniform2i(glGetUniformLocation(p, "shape"), w, h);
    }
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_CULL_FACE);
    glDisable(GL_STENCIL_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

    uint32_t done = 0;
    int cur = 0;  // the buffer that holds the elements
    const auto frame = [&] {
        for (uint32_t s = 0; s < steps; ++s) {
            if (stepped) {
                glUseProgram(step);
                glBindVertexArray(stepVao[cur]);
                glEnable(GL_RASTERIZER_DISCARD);
                glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, buf[1 - cur]);
                glBeginTransformFeedback(GL_POINTS);
                glDrawArrays(GL_POINTS, 0, GLsizei(n));
                glEndTransformFeedback();
                glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, 0);
                glDisable(GL_RASTERIZER_DISCARD);
                cur = 1 - cur;
                ++done;
            }
            if (how == Copy::Pbo) {
                glBindVertexArray(0);
                glBindBuffer(GL_PIXEL_UNPACK_BUFFER, buf[cur]);
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RED_INTEGER, GL_UNSIGNED_INT, nullptr);
                glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
            } else if (how != Copy::None) {
                glBindFramebuffer(GL_FRAMEBUFFER, fbo);
                glViewport(0, 0, w, h);
                if (how == Copy::Points) {
                    glUseProgram(points);
                    glBindVertexArray(stepVao[cur]);
                    glDrawArrays(GL_POINTS, 0, GLsizei(n));
                } else {
                    glUseProgram(strips);
                    glBindVertexArray(stripVao[cur]);
                    glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, GLsizei(n / (uint32_t(quads) * 4)));
                }
                glBindFramebuffer(GL_FRAMEBUFFER, 0);
            }
        }
        glFinish();
    };
    frame();  // not timed
    for (auto _ : state) frame();

    std::string wrong;
    if (how != Copy::None) {
        glBindVertexArray(0);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        std::vector<uint32_t> row(size_t(w) * 4);
        size_t bad = 0;
        for (GLint y = 0; y < h; ++y) {
            glReadPixels(0, y, w, 1, GL_RGBA_INTEGER, GL_UNSIGNED_INT, row.data());
            for (GLint x = 0; x < w; ++x)
                bad += row[size_t(x) * 4] != start[size_t(y) * size_t(w) + size_t(x)] + done ? 1 : 0;
        }
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        if (bad) wrong = std::to_string(bad) + " of " + std::to_string(n) + " texels are not what the buffer holds";
    }
    const GLenum error = glGetError();
    glDeleteProgram(step);
    glDeleteProgram(points);
    glDeleteProgram(strips);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(2, stepVao);
    glDeleteVertexArrays(2, stripVao);
    glDeleteBuffers(2, buf);
    glEnable(GL_RASTERIZER_DISCARD);
    glDisable(GL_RASTERIZER_DISCARD);
    if (error != GL_NO_ERROR) return fail(state, "GL error " + std::to_string(error));
    if (!wrong.empty()) return fail(state, wrong);
    state.SetItemsProcessed(int64_t(state.iterations()) * n * steps);
    state.counters["s/step"] = benchmark::Counter(double(state.iterations()) * steps,
                                                  benchmark::Counter::kIsRate | benchmark::Counter::kInvert);
}

void addCopyProbes() {
    struct How {
        const char* name;
        Copy how;
    };
    const How hows[] = {{"none", Copy::None}, {"pbo", Copy::Pbo}, {"points", Copy::Points},
                        {"strips4", Copy::Strips4}, {"strips8", Copy::Strips8},
                        {"strips16", Copy::Strips16}, {"strips32", Copy::Strips32}};
    for (const bool stepped : {true, false})
        for (const How& h : hows) {
            if (!stepped && h.how == Copy::None) continue;
            const Copy how = h.how;
            const std::string name = std::string("copyprobe/") + (stepped ? "step+" : "only_") + h.name;
            benchmark::RegisterBenchmark(name, [=](benchmark::State& state) { copyProbe(state, how, stepped); })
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
    // TEMPORARY PROBE: --angle_backend=gl|vulkan picks what ANGLE draws with.
    std::unique_ptr<realgl::Headless> owned;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--angle_backend=gl") == 0)
            owned = std::make_unique<realgl::Headless>(realgl::Backend::OpenGl, true, 64, 64);
        if (std::strcmp(argv[i], "--angle_backend=vulkan") == 0)
            owned = std::make_unique<realgl::Headless>(realgl::Backend::Vulkan, true, 64, 64);
    }
    if (!owned) owned = std::make_unique<realgl::Headless>(/*webglCompatible=*/true, 64, 64);
    const realgl::Headless& context = *owned;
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
    addCopyProbes();
    // The program's own flag, taken out before the library reads the rest.
    int kept = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--expect_extra_step") == 0) g_extraSteps = 1;
        else if (std::strcmp(argv[i], "--expect_extra_last_step") == 0) g_extraLastSteps = 1;
        else if (std::strncmp(argv[i], "--angle_backend=", 16) == 0) continue;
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
