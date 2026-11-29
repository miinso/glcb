# Testing

The tiers, what each can judge, and the tools around them.

## How the tests are grown

1. Unit first. A new piece of behaviour starts as a small case in `test/unit/` against one unit, written before the code (it fails to build or fails, then passes).
2. Integration after. Once the units exist, a case in `test/integration/` covers how they combine, asserting on the GL call trace.
3. Every case carries its Gherkin (`Scenario / Given / When / Then`) as a comment above it.
4. Coverage closes the loop. An uncovered line means a missing case, dead code to delete, or, if no test can reach it, an `LCOV_EXCL_*` marker with the reason next to it.

## The real driver

The `real_gl` tests use the prebuilt ANGLE and glad2 from `miinso/gl-boilerplate` (fetched by git, see `MODULE.bazel`). They are Linux x86_64 only for now, running ANGLE's GLES backend on the system EGL (Mesa llvmpipe works, no display needed). The context is created with `EGL_ANGLE_create_context_webgl_compatibility`, so WebGL2's stricter rules are enforced natively.

Optional extensions reach the device through `glcb::ext::Api`, a table of entry points: WebGL's under Emscripten, empty by default elsewhere, and `glcb/angle.h` for ANGLE (it requests each extension first, as a browser would; these tests hand it `eglGetProcAddress`). On this backend ANGLE does not offer polygon mode, so that one test reports SKIPPED.

## WebAssembly

    bazel build --config=wasm //...   # only the targets tagged "wasm", built by emcc (emsdk module)
    bazel test --config=wasm //...    # and their tests, run under node
    tools/wasm/run.sh                 # the tests, the tag checks, the smoke page and the benchmark page in headless Chrome

Targets tagged `wasm` are built by emcc; `.bazelrc` filters them out of every other build and test run, so `bazel test //...` never runs the Emscripten toolchain. The `emsdk` module is still resolved there, which costs a host build a few small module downloads, not the compiler, node or Python. There are four kinds:

- `//test/unit:<suite>_wasm`: each GL-free unit suite again, built by emcc (`<suite>_wasm_bin`: `<suite>.js` + `<suite>.wasm`) and run under node as a Bazel test. Arguments pass through: `--test_arg=--gtest_filter=Stream.*`. Bazel's own `--test_filter`, sharding and per-case XML do not reach the suite (it sees neither the environment nor the host's files).
- `//test/wasm:exit_status_wasm`: the case for the test rule itself (`tools/wasm/node_test.bzl`): a program's exit status reaches the test. Its counterpart `exit_status_mismatch` has to fail, so it is tagged `manual` and `tools/wasm/run.sh` runs it and requires the failure.
- `//test/wasm:smoke_wasm`: recorder, device and Flecs module against Emscripten's own GL headers. `test/wasm/smoke.html` runs it. One scenario at start-up: the context is created with no extension enabled, and each of the device's nine optional capabilities has to be on exactly when the browser lists its extension. Thirteen scenarios a frame, on a device that was asked for zero-to-one depth at start-up: one triangle over a 16 x 16 canvas with the centre pixel read back through `readPixels`; over it, three 16-bit indices drawn from index 3 of a buffer that holds two wedges, with the middle row read back to see that only the second wedge was drawn; one `multiDrawIndexed` of the first and third of three triangles, with the middle column read back to see that the one between them was skipped (through `WEBGL_multi_draw` where the browser has it, the title says which); a triangle whose first pixel column samples a texture on unit 1 and whose other columns sample a texture on unit 2 that is only complete through its sampler object, with two pixels read back; a square drawn with a wireframe pipeline, where a pixel on an edge is drawn and one inside a triangle is not; a block at z = -0.5, which zero-to-one depth clips; a block at z = 2, which a depth-clamp pipeline draws all the same; a block pushed away from the viewer by a huge depth bias, which passes a block behind it without a clamp and stops short of it with one; a quad uploaded from the CPU, moved by a two-stage chain through transform feedback and read back through `readBuffer`; four compute dispatches that grow 65536 elements there and back between two buffers and gather them back to front; three dispatches that do the same to 1048576 elements in float textures, a triangle each, with a `repeat` of four steps between them whose kernel reads the step number, brought back by a capture that gathers the last texture into a buffer (where the browser lacks `EXT_color_buffer_float` the pipeline has to be refused with the extension named); a sum and a dot product of 1048576 floats in no pattern, folded 64 at a time by `Device::createReduction`, whose two results a capture gathers into a buffer: the sum has to have the bits of the CPU's fold (`reduce::folded`), and the dot product those of the fold with every product rounded to a float, or those of the fold with every product of the first stage fused into its addition, which GLSL ES 3.0 cannot forbid a driver to do; the title says which (without `EXT_color_buffer_float` the reduction has to be refused with the extension named); and two passes on GPU timer slots, one that draws over the canvas 500 times and one that is empty, where the first has to report at least ten times the GPU time of the second and no more than has passed on the page's clock. Where the browser lacks one of those five extensions the scenario expects what the fallback does instead (a filled square, an unclipped block, a clipped block, an unclamped bias, no GPU time) and the title says so. The page title carries the result, one part per scenario.
- `//bench:dispatch_page_wasm`: the benchmark page's program (see [benchmarks.md](benchmarks.md)). `tools/wasm/run.sh` runs `bench/dispatch_page.html?quick`, which has to pass, the same with `&expect_extra_step`, which has to fail in every story, with `&expect_extra_last_step`, which has to fail in the `blend` story alone, with `&expect_extra_copy`, which has to fail in every story again, and with `&expect_extra_solve`, which has to fail in the two solve stories alone. The report of the run that passes has to have a row for each solve story and, under the table, the lines on how the driver rounds an iteration.

`tools/wasm/run.sh` also checks the tags themselves: the targets and tests a plain build selects and those `--config=wasm` selects add up to everything, and every rule that builds or runs WebAssembly carries the tag.

All of them are single-threaded (`threads = "off"`), like the page they target; googletest keys on that too. A program that creates a Flecs world needs more than emcc's default 64 KB stack (`-sSTACK_SIZE=1mb` on the smoke).

`tools/wasm/page.js` waits for the page on the real clock. Chrome's `--virtual-time-budget`, which the replay uses, is no good here: a GPU fence signals after an arbitrary number of virtual frames.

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

## What has not run

On the wasm build fourteen scenarios run in a browser: the optional extensions are turned on and compared with the browser's list, a draw with a pixel readback, an indexed draw, a multi-draw, a draw that samples two textures, what polygon mode, clip control, depth clamp and the clamped depth bias each do to a draw, a transform feedback capture with a buffer readback, compute dispatches that ping-pong 65536 elements and gather them back to front, before and after, the same over 1048576 elements in float textures with four repeated steps in between, a sum and a dot product folded on the device and compared with the CPU's bit for bit, and the GPU time of a pass. Headless Chrome has all nine extensions, so what each scenario expects without its extension has not run in a browser.
