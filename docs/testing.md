# Testing

Four tiers judge the library. Each tier judges what the one before it cannot.

| Tier | Where | What it judges |
| --- | --- | --- |
| Unit | `test/unit/` | One header, with no GL |
| Integration | `test/integration/` | The GL call trace that `test/mock_gl` logs |
| Real driver | `test/real_gl/` | Whether ANGLE accepts the calls under WebGL validation |
| Browser | `tools/replay/`, `test/wasm/` | Whether a browser accepts the calls, and what it draws |

A sentence with "shall" is a rule in EARS form. The scenarios come from the suites, word for word.

## How the tests grow

1. **Unit first.** A new behaviour starts as one small case in `test/unit/`, against one unit. The case comes before the code: it fails, then passes.
2. **Integration after.** Once the units exist, a case in `test/integration/` covers how they combine. It asserts on the GL call trace.
3. **Gherkin on every case.** Each case carries its `Scenario / Given / When / Then` as a comment above it.
4. **Coverage closes the loop.** An uncovered line is a missing case, dead code to delete, or a line no test can reach. Only the last takes an `LCOV_EXCL_*` marker, with the reason next to it.

## The real driver

- The `real_gl` tests use the prebuilt ANGLE and glad2 from `miinso/gl-boilerplate`. Bazel fetches them by git (`MODULE.bazel`).
- The tier runs where `tools/angle_hosts.bzl` says: Linux x86_64 and Windows x64.
- On Linux it runs ANGLE's GLES backend on the system EGL. Mesa llvmpipe works, and it needs no display.
- On Windows it runs ANGLE on Direct3D 11. On CI's hosted runner that is a software rasterizer.
- The tests create the context with `EGL_ANGLE_create_context_webgl_compatibility`. So ANGLE enforces WebGL2's stricter rules natively.

### Extensions

Optional extensions reach the device through `glcb::ext::Api`, a table of entry points.

| Build | The table |
| --- | --- |
| Emscripten | WebGL's entry points |
| Any other, by default | Empty |
| With `glcb/angle.h` | ANGLE's entry points |

- `glcb/angle.h` requests each extension first, as a browser does. These tests hand it `eglGetProcAddress`.
- On Linux's GLES renderer ANGLE does not offer polygon mode. So that one test reports SKIPPED there.

### The suite that stays on Linux

`compute_test` runs on Linux only, until the prebuilt ANGLE is a newer one.

- The prebuilt ANGLE is M130 (`fffbc739779a`). Its Direct3D 11 backend uses freed memory.
- A transform feedback binding keeps its buffer after the device unbinds it (`TransformFeedback11::getSOBuffers`). ANGLE's `main` clears the slot.
- So a capture of fewer arrays after one of more hands Direct3D the old buffer, deleted or not.
- `compute_test` makes one device per case in one context, with captures of one, two and three arrays. It crashes in a different case each run.
- The other suites and `dispatch_bench` ran clean under full page heap.

## WebAssembly

    bazel build --config=wasm //...   # only the targets tagged "wasm", built by emcc (emsdk module)
    bazel test --config=wasm //...    # and their tests, run under node
    tools/wasm/run.sh                 # the tests, the tag checks, the smoke page and the benchmark page in headless Chrome

- emcc builds the targets tagged `wasm`. `.bazelrc` filters them out of every other build and test run.
- So `bazel test //...` never runs the Emscripten toolchain.
- Bazel still resolves the `emsdk` module there. That costs a host build small module downloads, but not the compiler, node or Python.

There are four kinds of target.

| Target | What it is |
| --- | --- |
| `//test/unit:<suite>_wasm` | A GL-free unit suite again, built by emcc and run under node |
| `//test/wasm:exit_status_wasm` | The case for the test rule itself |
| `//test/wasm:smoke_wasm` | Recorder, device and Flecs module against Emscripten's own GL headers |
| `//bench:dispatch_page_wasm` | The benchmark page's program ([benchmarks.md](benchmarks.md)) |

### A unit suite under node

- emcc builds `<suite>_wasm_bin`: `<suite>.js` and `<suite>.wasm`. Node runs it as a Bazel test.
- Arguments pass through: `--test_arg=--gtest_filter=Stream.*`.
- The suite sees neither the environment nor the host's files.
- So Bazel's own `--test_filter`, sharding and per-case XML do not reach it.

### The test rule

The rule is `tools/wasm/node_test.bzl`. Its case shows that a program's exit status reaches the test.

- When `tools/wasm/run.sh` runs `exit_status_mismatch`, the test shall fail the run.

That counterpart carries the `manual` tag, so nothing else runs it. The script requires the failure.

### The smoke page

`test/wasm/smoke.html` runs `smoke_wasm`. The program carries fourteen scenarios, with their Gherkin, in `test/wasm/smoke.cc`. The table names them by their titles there.

- The first scenario runs once, at start-up.
- The other thirteen run every frame, on a device that asked for zero-to-one depth at start-up.
- The page title carries the result, one part per scenario.

| | Scenario | Without its extension |
| --- | --- | --- |
| 1 | `the device turns on the extensions the browser has` | |
| 2 | `a triangle drawn through the Flecs module is read back` | |
| 3 | `an indexed draw starts at the index it was given` | |
| 4 | `one multi-draw draws the ranges it was given and nothing between them` | The same picture, without `WEBGL_multi_draw` |
| 5 | `a draw samples the textures bound to its units` | |
| 6 | `a wireframe pipeline draws edges only` | A filled square |
| 7 | `zero-to-one depth moves the near plane to z = 0` | An unclipped block |
| 8 | `depth clamp draws what lies beyond the far plane` | A clipped block |
| 9 | `a depth bias stops at its clamp` | An unclamped bias |
| 10 | `what a chain captured is read back from the GPU` | |
| 11 | `two dispatches ping-pong an array and a third gathers it back to front` | |
| 12 | `a million elements ping-pong between float textures and are gathered back to front` | The device refuses the pipeline and names the extension |
| 13 | `a sum and a dot product folded on the device have the bits the CPU folds` | The device refuses the reduction and names the extension |
| 14 | `a timed pass reports how long the GPU took` | No GPU time |

The title says which path a scenario took.

Notes on four of them:

- **1.** The context starts with no extension enabled. Each of the device's nine optional capabilities must be on exactly when the browser lists its extension.
- **12.** Three dispatches work on 1048576 elements, a triangle each. A `repeat` of four steps runs between them, and its kernel reads the step number.
- **13.** The floats are in no pattern, and the device folds them 64 at a time. GLSL ES 3.0 cannot forbid a driver to fuse a product into its addition.
- **14.** One pass draws over the canvas 500 times and one pass is empty. The first must report at least ten times the GPU time of the second.

Two of the scenarios, as the program carries them:

```gherkin
Scenario: a triangle drawn through the Flecs module is read back
  Given a device on the WebGL2 context of the page's canvas
  And a system that draws a triangle over the whole canvas in one colour
    and asks for the centre pixel
  When the world progresses until the readback is delivered
  Then the pixel has that colour

Scenario: depth clamp draws what lies beyond the far plane
  Given a system that draws a block at z = 2 with a depth-clamp pipeline
  When the world progresses until the readback is delivered
  Then with depth clamp the block is drawn
  But without it the block is clipped: the fill shows
```

### The benchmark page

`tools/wasm/run.sh` runs `bench/dispatch_page.html` five ways.

| Query | What the script requires |
| --- | --- |
| `?quick` | The page passes |
| `?quick&expect_extra_step` | Every story fails |
| `?quick&expect_extra_last_step` | The `blend` story alone fails |
| `?quick&expect_extra_copy` | Every story fails |
| `?quick&expect_extra_solve` | The two solve stories alone fail |

The report of the run that passes must hold two more things.

- A row for each solve story.
- Under the table, the lines on how the driver rounds an iteration.

### The race's page

`demo/race.html` runs `race_wasm`: Jacobi steps and conjugate gradient iterations without a preconditioner and with Jacobi's, on one problem across a slab of water (`?medium=vacuum` takes it away), side by side. With `?report` it judges its first race once the preconditioned conjugate gradients get no further (`race::wrong` in `demo/race_pace.h`, whose suite is `test/unit/race_pace_test.cc`). `tools/wasm/run.sh` runs it six ways, on a grid of 64 a side but one.

| Query | What the script requires |
| --- | --- |
| `?side=64&report` | The page passes |
| `?side=64&medium=vacuum&report` | The page passes |
| `?side=8&report` | The page passes on a grid of 32 a side, the smallest it races: below that, conjugate gradients reach r.z = 0, and then 0 / 0, before they are judged to get no further |
| `?side=64&report&expect_jacobi_x_for_cg` | The page fails on the residual of conjugate gradients without a preconditioner, which it holds to Jacobi's x |
| `?side=64&report&expect_cg_x_for_jacobi` | The page fails on the residual of Jacobi, which it holds to the x of conjugate gradients without a preconditioner |
| `?side=64&report&expect_cg_x_for_pcg` | The page fails on the residual of conjugate gradients with Jacobi's preconditioner, which it holds to the x of those without |

`tools/gpu/run.js` opens `?report` and `?medium=vacuum&report`, on the page's own grid of 256 a side, on the graphics cards of the `gpu` jobs. The times the page shows are of its own kernels, which take A through the faces between cells; the benchmark's take it as 4 and -1.

### The tags

`tools/wasm/run.sh` also checks the tags themselves.

- The targets a plain build selects and the targets `--config=wasm` selects add up to everything.
- Every rule that builds or runs WebAssembly carries the tag.

### Things to know

- Every target runs on one thread (`threads = "off"`), like the page it targets. googletest keys on that too.
- A program that creates a Flecs world needs more than emcc's default stack of 64 KB. The smoke program has `-sSTACK_SIZE=1mb`.
- `tools/wasm/page.js` waits for the page on the real clock.
- Chrome's `--virtual-time-budget`, which the replay uses, does not work here. A GPU fence signals after an arbitrary number of virtual frames.

## Coverage

    bazel coverage //test/...                     # gcov; writes bazel-out/_coverage/_coverage_report.dat
    python3 tools/coverage.py --show-branches     # per-header summary, applies LCOV_EXCL markers
    python3 tools/coverage.py --fail-under 100

- The markers in use are `LCOV_EXCL_LINE`, `LCOV_EXCL_START/STOP`, `LCOV_EXCL_BR_LINE` and `LCOV_EXCL_BR_START/STOP`.
- The summary does not count branches on `assert(` lines.
- Each marker in the headers has its reason next to it.

## Browser replay

The mock cannot tell whether a sequence of GL calls is valid. The replay can.

    tools/replay/run.sh       # records the trace, replays it in headless Chrome, prints PASS or FAIL

By hand: run `bazel run //tools/replay:dump_trace -- "$PWD/tools/replay/trace.js"`, then open `tools/replay/index.html`.

## Editor and lint

    python3 tools/compile_commands.py    # compile_commands.json for clangd; re-run after BUILD changes
    python3 tools/tidy.py                # clang-tidy (.clang-tidy) over the library headers; exit 1 on findings
    buildifier -lint=warn -r .

- `.clang-tidy` is the standing lint set: bugprone, cert, cppcoreguidelines, misc, modernize, performance and readability.
- The file lists each check it turns off, with the reason.
- The build does not turn on `-Weffc++`. On this code it only reports members that default-construct themselves.
- The repo does not use `hedron_compile_commands`. Its HEAD calls `native.py_binary`, which Bazel 9 removed.

## What has not run

- Headless Chrome has all nine extensions.
- So no browser has run what a scenario expects without its extension.
