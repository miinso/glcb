# glcb

A WebGPU-style command buffer over WebGL2 / GLES 3.0. C++17, header-only.

| Path | What |
| --- | --- |
| `glcb/stream.h` `arena.h` `cached.h` `ring.h` `cache.h` `hash.h` | Units: command byte stream, uniform staging arena, state-filter slot, query slot ring, keyed cache, FNV-1a. No GL dependency |
| `glcb/ext_names.h` | Unit: the optional extensions, each by the name WebGL lists it under and by the name a native GLES/ANGLE driver does |
| `glcb/readback.h` | Unit: in-flight read requests of one slot and the latest delivered payload. No GL dependency |
| `glcb/program_desc.h` | Unit: plain-data description of a GL program and its cache key; `feedbackProgram(chain)` |
| `glcb/program.h` | Builds a GL program from a description: compile, link, transform feedback varyings, fixed bindings |
| `glcb/glcb.h` | Recorder (`CommandBuffer`) and replayer (`Device`) built from the units: state filter, per-submit UBO, program cache, transform feedback, async readback, optional WebGL2 extensions |
| `glcb/angle.h` | The extension table for a context made by ANGLE, the desktop target: `glcb::Device dev(glcb::angle::api(eglGetProcAddress))`. Requests each extension the context offers and finds the entry points through the application's loader |
| `glcb/glcb_flecs.h` | Flecs v4 module: one stream per pass per stage, replay in a `Submit` phase |
| `glcb/shader.h` | Fuses a chain of pointwise stages into one transform-feedback vertex shader, with a cache key |
| `glcb/kernel.h` | Describes a kernel (arrays read and written, parameters, a GLSL body) and plans the program that runs it. A name the shader could not hold (a word of GLSL such as `flat` for an array or a parameter, a `gl_` prefix, two underscores in a row) is refused when the program is planned, with the name and the rule, instead of by the compiler's log. Kernels are fused in order into one program, which may also gather: read arrays held in textures at any index through `load_<name>(i)`. With its arrays in buffers the program is a transform feedback draw; with its arrays in textures it is one triangle over a framebuffer, an element per texel (`Backend::Grid`). `Device::createArray`, `createComputePipeline` and `createBindGroup` in `glcb.h` run it: `CommandBuffer::dispatch` is one captured draw of points, or that triangle, with the launch and each kernel's parameters in the frame's uniform buffer. The captured draw runs with the rasterizer off, and the device leaves it off until something has to rasterize (a draw, the triangle, a capture that keeps its primitives) or the pass ends: captures in a row turn it off once. A bind group also names the arrays to gather: the device keeps a texture per gathered array, folded into rows of a power of two, and before a dispatch copies the array's buffer into it on the GPU (a pixel unpack buffer upload) if the array was written since. So a dispatch may gather the array it writes, and sees it as it was. An array can also be made in a texture from the start (`Home::Texture`, a texel per element, four-lane texels for a three-lane type so a framebuffer can draw into them): it is gathered as it is, with no copy. A bind group of a program over textures owns a framebuffer with the arrays it writes as colour attachments; a dispatch binds it, sets the viewport to the rows its elements take and draws with culling, depth test, blending and wireframe off, and the compute pass ends with the canvas bound again. The arrays it reads and writes are folded alike, and none of those it writes is one it reads or gathers: two groups ping-pong between two arrays. `CommandBuffer::repeat(steps, {there, back}, x, y, params...)` records that as one command: step s is a dispatch through group s modulo their number, with its own block in the frame's uniform buffer, and the kernels read s as `iter`; after the first step a step is that block bound, the group's inputs and target, and its draw |
| `test/unit/` | Small cases, one unit per suite |
| `test/integration/` | Recorder + device against `test/mock_gl` (a fake GLES3 that logs calls as WebGL2 JavaScript), and the Flecs module on a real world. `core_profile_test` builds without the WebGL extension layer, as on native GLES 3.0, and `angle_test` runs ANGLE's extension table against a fake loader |
| `test/real_gl/` | The same library on a real GLES 3.0 driver: headless ANGLE with WebGL validation on. Asserts on read-back bytes and pixels |
| `bench/` | What a compute dispatch costs and how fast elements go through it, over buffers and over textures, measured twice with one workload (`stories.h`): `dispatch_bench`, Google Benchmark on that driver (and, built for Windows, on Direct3D 11 through ANGLE), and `dispatch_page`, a page for a browser's WebGL2. Each compares every element of the arrays it stepped with what the CPU expects (`story.h`, `accuracy.h`) and fails on one that differs: counted steps have to be the same, and the floats of the `blend` story are measured in ulps from the CPU's result and reported; `dispatch_bench_test` runs the program once and reads its exit status |
| `tools/replay/` | Replays the mock's log in a real browser to check the call sequences are legal WebGL2 |
| `test/wasm/` | The library built by emcc: a page that compares the device's capabilities with the browser's extension list, draws (plain, indexed and multi-draw) and runs transform feedback through the Flecs module on that WebGL2 context, and reads pixels and a buffer back |
| `tools/gpu/` | `run.js`: the replay, the smoke page and the benchmark page again with hardware WebGL2, in each of Chrome, Edge, Brave and Firefox that is installed; fails on a CPU rasterizer or a browser that alters `readPixels`. CI runs it on a self-hosted Windows machine |
| `tools/wasm/` | `node_test.bzl`: the test rule that runs an emcc-built program under node. `run.sh`: the wasm tests, the tag checks, and the smoke page and the benchmark page (cut short) in headless Chrome |

## How the tests are grown

1. Unit first. A new piece of behaviour starts as a small case in `test/unit/` against one unit, written before the code (it fails to build or fails, then passes).
2. Integration after. Once the units exist, a case in `test/integration/` covers how they combine, asserting on the GL call trace.
3. Every case carries its Gherkin (`Scenario / Given / When / Then`) as a comment above it.
4. Coverage closes the loop. An uncovered line means a missing case, dead code to delete, or, if no test can reach it, an `LCOV_EXCL_*` marker with the reason next to it.

## Run

    bazel test //...                              # everything
    bazel test --test_tag_filters=unit //...      # or integration, real_gl
    bazel test --config=asan //...
    bazel run -c opt //bench:dispatch_bench       # timings on the real driver; -- --benchmark_filter=grid for some

The `real_gl` tests use the prebuilt ANGLE and glad2 from `miinso/gl-boilerplate` (fetched by git, see `MODULE.bazel`). They are Linux x86_64 only for now, running ANGLE's GLES backend on the system EGL (Mesa llvmpipe works, no display needed). The context is created with `EGL_ANGLE_create_context_webgl_compatibility`, so WebGL2's stricter rules are enforced natively.

The benchmarks in `bench/` run on the same context. A frame of `steps` dispatches over `n` elements is recorded, submitted and followed by one `glFinish`, on the wall's clock, after one frame that is not timed: the method of ANGLE's own perf tests. With few elements the time is what a step costs (`s/step`); with many it is how fast elements go through (`items_per_second`). The counted stories start every element from a number of its own, in no pattern, because what an array holds decides how fast a graphics card moves it: on the Radeon of CI's `gpu` job a step over a million elements in textures took 122 us when they started as a ramp (7, 8, 9, ...), 97 us when all held one value and 214 us from arbitrary numbers, the same for uints and floats and whatever the kernel computed, and the same at 65536 elements whatever they held. Arrays in buffers showed no such difference. A computation worth a GPU has arbitrary numbers, so those are what is timed. The `gather` story over buffers is the expensive one, and by more than its kernel: an array in a buffer is copied into a texture before a step that gathers it after a write (`glTexSubImage2D` from the buffer), and on Direct3D 11 ANGLE makes that copy through a second buffer and a draw of one point per texel. On the same Radeon a step over a million elements took 0.57 ms and the copy another 1.57 ms (0.97 ms from a buffer nothing had been captured into since the last copy), where `gather/grid` took 0.21 ms a step with no copy. Drawing the buffer into the texture in the device's own way was tried and is nothing to rely on: a point per element took 2.14 ms, and an instanced strip that carries 4, 8, 16 or 32 elements took 1.42, 0.84, 2.28 and 2.42 ms, so one width in four beats the copy and its neighbours do not (the strip is a `GL_TRIANGLE_STRIP` of four vertices drawn once per instance, a row of texels as wide as the elements it carries; the elements are `uvec4` attributes of the instance, read from the buffer with a divisor of 1 and handed on as flat varyings, and the fragment shader picks the lane by its x; the 8 of two attributes halved the copy, which is worth knowing if a card ever needs it, and the probe that measured it is in the history of pull request 41); on Mesa llvmpipe the draws took 19 to 65 ms where the copy took 0.3 ms. What the copy costs is the backend's doing. With ANGLE on the same card's OpenGL driver (`EGL_PLATFORM_ANGLE_TYPE_OPENGL_ANGLE`) the copy took 0.22 ms and the `gather` story over buffers 0.86 ms a step instead of 2.18, the other stories running 4 to 15 percent slower than on Direct3D 11; a browser on Windows draws with Direct3D 11. `dispatch_bench --angle_backend=gl` is that run (`gles` names ANGLE on the system's EGL, the backend that needs no display), and the program exits with 1 rather than fall back if the backend does not start. So an array that is gathered step after step belongs in a texture (`Home::Texture`); a buffer is for an array that is drawn from, or gathered while it rarely changes. The `blend` story steps floats (`x = x * 0.999 + its share`, both terms positive so that a shader fusing them into one rounding stays within 1 ulp) and adds two numbers to its line, the largest distance of any element from the CPU's result: `ulp/64` after 64 steps from the start, taken before the timing and allowed 4 ulps a step, and `ulp/step` in one more step after the timing, allowed 1. The measure is the one the WebGL conformance suite uses for arithmetic in a shader (a reference in higher precision and a count of ulps); taking it in a pass of its own, against the CPU, beside the timing is what tfjs's benchmark page does. On Mesa llvmpipe these time a CPU rasterizer, so nothing in CI compares a time with a limit.

The context and the benchmark program also build on Windows x64 with MSVC, where ANGLE draws with Direct3D 11. The prebuilt ANGLE is two DLLs there, with no import library to link against, so they are attached as `miinso/simpac` attaches them: imported (`cc_import`), which makes Bazel copy them beside the program, and loaded at run time, here through glad's EGL loader (`REALGL_GLAD_EGL` in `test/real_gl`). CI's `windows` job builds the program on a hosted runner and runs one iteration of every benchmark on Direct3D's software rasterizer, plus the run that has to fail; the `gpu` job then runs what it built on the runner's graphics card, once on Direct3D 11 and once with `--angle_backend=gl` on the card's OpenGL driver. Those two steps' logs are where the native times of a card are: GLES 3.0 on ANGLE with no browser between.

`bench/dispatch_page.html` runs the same stories in a browser, over 1024 to 4194304 elements, and that is where a graphics card's times come from: CI's `gpu` job prints its table for each browser on the runner. A page cannot hand its loop to a benchmark library, so it follows tfjs's benchmarks instead. A run is timed from its recording until an element it computed has been read back (a page has no other way to wait for the GPU), one run a frame; a first run is not counted; the steps of a run are doubled until it takes 100 ms, a browser's clock being coarse on purpose; then five samples are taken, each also on a GPU timer where the browser has `EXT_disjoint_timer_query_webgl2`. The table gives the least and the mean of both clocks, and from the least the time per step and the elements per second. The page passes or fails on what it computed, never on a time, and its table has the same two ulp columns for the `blend` story. `?quick` cuts it down to seconds for a CPU rasterizer; `?expect_extra_step` makes it fail, and `tools/wasm/run.sh` runs it both ways.

Optional extensions reach the device through `glcb::ext::Api`, a table of entry points: WebGL's under Emscripten, empty by default elsewhere, and `glcb/angle.h` for ANGLE (it requests each extension first, as a browser would; these tests hand it `eglGetProcAddress`). On this backend ANGLE does not offer polygon mode, so that one test reports SKIPPED.

## WebAssembly

    bazel build --config=wasm //...   # only the targets tagged "wasm", built by emcc (emsdk module)
    bazel test --config=wasm //...    # and their tests, run under node
    tools/wasm/run.sh                 # the tests, the tag checks, the smoke page and the benchmark page in headless Chrome

Targets tagged `wasm` are built by emcc; `.bazelrc` filters them out of every other build and test run, so `bazel test //...` never runs the Emscripten toolchain. The `emsdk` module is still resolved there, which costs a host build a few small module downloads, not the compiler, node or Python. There are four kinds:

- `//test/unit:<suite>_wasm`: each GL-free unit suite again, built by emcc (`<suite>_wasm_bin`: `<suite>.js` + `<suite>.wasm`) and run under node as a Bazel test. Arguments pass through: `--test_arg=--gtest_filter=Stream.*`. Bazel's own `--test_filter`, sharding and per-case XML do not reach the suite (it sees neither the environment nor the host's files).
- `//test/wasm:exit_status_wasm`: the case for the test rule itself (`tools/wasm/node_test.bzl`): a program's exit status reaches the test. Its counterpart `exit_status_mismatch` has to fail, so it is tagged `manual` and `tools/wasm/run.sh` runs it and requires the failure.
- `//test/wasm:smoke_wasm`: recorder, device and Flecs module against Emscripten's own GL headers. `test/wasm/smoke.html` runs it. One scenario at start-up: the context is created with no extension enabled, and each of the device's nine optional capabilities has to be on exactly when the browser lists its extension. Twelve scenarios a frame, on a device that was asked for zero-to-one depth at start-up: one triangle over a 16 x 16 canvas with the centre pixel read back through `readPixels`; over it, three 16-bit indices drawn from index 3 of a buffer that holds two wedges, with the middle row read back to see that only the second wedge was drawn; one `multiDrawIndexed` of the first and third of three triangles, with the middle column read back to see that the one between them was skipped (through `WEBGL_multi_draw` where the browser has it, the title says which); a triangle whose first pixel column samples a texture on unit 1 and whose other columns sample a texture on unit 2 that is only complete through its sampler object, with two pixels read back; a square drawn with a wireframe pipeline, where a pixel on an edge is drawn and one inside a triangle is not; a block at z = -0.5, which zero-to-one depth clips; a block at z = 2, which a depth-clamp pipeline draws all the same; a block pushed away from the viewer by a huge depth bias, which passes a block behind it without a clamp and stops short of it with one; a quad uploaded from the CPU, moved by a two-stage chain through transform feedback and read back through `readBuffer`; four compute dispatches that grow 65536 elements there and back between two buffers and gather them back to front; three dispatches that do the same to 1048576 elements in float textures, a triangle each, with a `repeat` of four steps between them whose kernel reads the step number, brought back by a capture that gathers the last texture into a buffer (where the browser lacks `EXT_color_buffer_float` the pipeline has to be refused with the extension named); and two passes on GPU timer slots, one that draws over the canvas 500 times and one that is empty, where the first has to report at least ten times the GPU time of the second and no more than has passed on the page's clock. Where the browser lacks one of those five extensions the scenario expects what the fallback does instead (a filled square, an unclipped block, a clipped block, an unclamped bias, no GPU time) and the title says so. The page title carries the result, one part per scenario.
- `//bench:dispatch_page_wasm`: the benchmark page's program (see the benchmarks above). `tools/wasm/run.sh` runs `bench/dispatch_page.html?quick`, which has to pass, the same with `&expect_extra_step`, which has to fail in every story, and with `&expect_extra_last_step`, which has to fail in the `blend` story alone.

`tools/wasm/run.sh` also checks the tags themselves: the targets and tests a plain build selects and those `--config=wasm` selects add up to everything, and every rule that builds or runs WebAssembly carries the tag.

All of them are single-threaded (`threads = "off"`), like the page they target; googletest keys on that too. A program that creates a Flecs world needs more than emcc's default 64 KB stack (`-sSTACK_SIZE=1mb` on the smoke).

`tools/wasm/page.js` waits for the page on the real clock. Chrome's `--virtual-time-budget`, which the replay uses, is no good here: a GPU fence signals after an arbitrary number of virtual frames.

## Readback

`cb.readBuffer(slot, buffer, offset, size)` and `cb.readPixels(slot, x, y, w, h)` never wait for the GPU. Replay copies into a staging buffer the device owns (`copyBufferSubData`, or `readPixels` into a pack buffer), leaves a fence and flushes once per submit. Each later submit asks the oldest fence of every slot with a zero timeout and, once it has signaled, fetches the bytes; `dev.readback(slot)` returns the latest payload and a `sequence` that grows with each delivery. A slot keeps four requests in flight and drops further ones.

The fetch is the one call WebGL2 and GLES 3.0 do not share: `getBufferSubData` under Emscripten (which cannot map for reading), `glMapBufferRange(GL_MAP_READ_BIT)` elsewhere. `glcb::readBoundBuffer` picks at compile time; both paths have a mock test, the native one also runs on ANGLE and the WebGL one in the browser replay.

With the Flecs module, a `readPixels` that must see every thread's draws goes into a pass of its own (same framebuffer, no clear, later `order`): inside the drawing pass it would sit in one thread's stream, ahead of the others.

## Coverage

    bazel coverage //test/...                     # gcov; writes bazel-out/_coverage/_coverage_report.dat
    python3 tools/coverage.py --show-branches     # per-header summary, applies LCOV_EXCL markers
    python3 tools/coverage.py --fail-under 100

Markers in use: `LCOV_EXCL_LINE`, `LCOV_EXCL_START/STOP`, `LCOV_EXCL_BR_LINE`, `LCOV_EXCL_BR_START/STOP`. Branches on `assert(` lines are not counted. Each marker in the headers has its reason next to it.

## Browser replay

The mock cannot tell whether a GL call sequence is valid. This can:

    tools/replay/run.sh       # records the trace, replays it in headless Chrome, prints PASS or FAIL

By hand: `bazel run //tools/replay:dump_trace -- "$PWD/tools/replay/trace.js"`, then open `tools/replay/index.html`.

## Editor and lint

    python3 tools/compile_commands.py    # compile_commands.json for clangd; re-run after BUILD changes
    python3 tools/tidy.py                # clang-tidy (.clang-tidy) over the library headers; exit 1 on findings
    buildifier -lint=warn -r .

`.clang-tidy` is the standing lint set (bugprone, cert, cppcoreguidelines, misc, modernize, performance, readability, minus the checks listed there with reasons). `-Weffc++` is not enabled: on this code it only reports members that default-construct themselves.

`hedron_compile_commands` is not used: its HEAD calls `native.py_binary`, which Bazel 9 removed.

## Working on this repo

`CLAUDE.md` holds the working rules (TDD order, Gherkin comments, coverage markers, commands). `.github/workflows/ci.yml` runs the three test configurations, coverage, lint, the browser replay and the wasm build on every pull request. `tools/cloud/setup.sh` is the setup script for a Claude Code cloud environment, with the extra domains the builds need listed at its top.

## Not built here yet

On the wasm build thirteen scenarios run in a browser: the optional extensions are turned on and compared with the browser's list, a draw with a pixel readback, an indexed draw, a multi-draw, a draw that samples two textures, what polygon mode, clip control, depth clamp and the clamped depth bias each do to a draw, a transform feedback capture with a buffer readback, compute dispatches that ping-pong 65536 elements and gather them back to front, before and after, the same over 1048576 elements in float textures with four repeated steps in between, and the GPU time of a pass. Headless Chrome has all nine extensions, so what each scenario expects without its extension has not run in a browser.

Readback limits: RGBA8 pixels only, no multisampled source, and under WebGL2 no index buffer as a `readBuffer` source (a WebGL buffer cannot change between index and non-index use).
