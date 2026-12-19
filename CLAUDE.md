# glcb

A WebGPU-style command buffer over WebGL2 / GLES 3.0. Header-only C++17 with a Flecs v4 module. Targets the browser (Emscripten) and the desktop (ANGLE). `README.md` has the layout, and `docs/` the design notes and the measurements; this file is how to work here.

## Hard rules

- C++17. Not C++20: no concepts, ranges, designated initializers, `<span>`, `<bit>`.
- Never push to `main`. Work on a branch and open a pull request.
- No `-Weffc++`. Lint is `.clang-tidy`; a disabled check is listed there with its reason.
- No custom coverage macros. Coverage is `bazel coverage` plus lcov's `LCOV_EXCL_*` markers.
- If a download is refused by the network policy, report the host. Do not route around it.

## How a change is made

1. Unit first. One small case in `test/unit/` against one header, written before the code. Run it and see it fail (a build failure counts) before implementing. An unobserved red is not a red.
2. Integration only after the units exist: `test/integration/` asserts on the GL call trace of `test/mock_gl`.
3. Anything whose legality the mock cannot judge also gets a case in `test/real_gl/` (headless ANGLE with WebGL validation on) and, if it changes the frame, in the browser replay.
4. Every test carries its Gherkin as a comment, and the body is split the same way:

   ```cpp
   // Scenario: an empty arena adds nothing to the frame
   //   Given a frame that already holds 8 bytes
   //   When an empty arena is appended
   //   Then the frame is still 8 bytes
   TEST(UniformArena, EmptyArenaDoesNotPadTheFrame) {
       // Given
       // When
       // Then
   }
   ```

   The scenario describes the situation, not the code. A suite file starts with `// Unit: ...` or `// Feature: ...`.
5. Close the loop with coverage. An uncovered line or branch is a missing case, dead code to delete, or, only if no test can reach it, an `LCOV_EXCL_*` marker with the reason on the same line. Branches on `assert(` lines are not counted; contract violations get death tests. Lines must stay at 100% (CI gates on it). In Bazel's report the untaken branches that remain are the compiler's exception edges; a new untaken branch on a line with a condition of yours is a missing case.
6. Check the tests have teeth: seed a few defects in the new code (flip a condition, drop a call, off by one), confirm a suite fails for each, restore. A survivor is a missing case.

## Commits and pull requests

Conventional Commits, as the `bazel-contrib` repositories write them: `type(scope): summary`, lower case, imperative, no full stop. Pull requests are squash-merged, so the pull request title is the commit title and takes the same form.

    feat: add texture uploads to the command buffer
    fix(flecs): reset the streams when the stage count changes
    test(wasm): read a buffer back on the smoke page
    ci: cache with bazel-contrib/setup-bazel
    chore(deps): update emsdk to 7.0.1

Types: `feat`, `fix`, `test`, `refactor`, `perf`, `docs`, `build` (Bazel files and toolchains), `ci`, `chore`. The scope is optional: a unit or a tier (`arena`, `flecs`, `wasm`, `real_gl`, `replay`), or `deps` for a version change.

A pull request that is marked ready gets a review from Claude, as comments on its lines, and another with every push after that (`.github/workflows/review.yml`). A draft gets none, and neither does a pull request from a fork; a review of a draft can be asked for by hand, with its number. The job runs Claude Code itself (`claude -p` with `/code-review`), not the Claude Code GitHub Action: the monthly API credit of a plan pays for the first and not for the second, which the API refuses with "Credit balance is too low". No key is stored: the job trades GitHub's token for one, by a federation rule whose ids are secrets of the repository. The job that runs Claude holds a token that only reads, and a second job posts what it found. A review of a small pull request cost about half a dollar of that credit, so a pull request stays a draft until it is worth reading. A finding is advice: answer it or fix it, and say which. `docs/review.md` has how to ask for a review, what it costs and how another job spends the same credit.

One branch per pull request, named after the work as `type/short-topic`: `test/wasm-texture-sampling`, `fix/flecs-stage-count`, `ci/apt-cache`. A merged branch is deleted; the next one starts from `main`.

## Commands

    bazel test //...                                   # everything
    bazel test //... --test_tag_filters=unit           # or integration, real_gl
    bazel test //... --config=asan
    bazel test //... -c opt                            # NDEBUG: death tests compile out
    bazel coverage //test/... && python3 tools/coverage.py --show-branches
    bazel run -c opt //bench:dispatch_bench            # timings on the real driver (Google Benchmark)
    bazel run -c opt //bench:dispatch_bench -- --angle_backend=gl   # ANGLE on the desktop OpenGL driver (needs a display on Linux)
    bazel run -c opt --config=cpu_best //bench:dispatch_bench -- --benchmark_filter=eigen   # the CPU's rows with AVX2, FMA and OpenMP
    bazel test -c opt --config=cpu_best //...          # the reference must not change with those flags
    tools/replay/run.sh                                # mock trace replayed in headless Chrome
    bazel test --config=wasm //...                     # the targets tagged "wasm": built by emcc, tests run under node
    tools/wasm/run.sh                                  # those tests, the tag checks, and the smoke and benchmark pages in headless Chrome
    node tools/gpu/run.js                              # the replay, the smoke page and the benchmark page on this machine's GPU (after the two scripts above)
    python3 tools/compile_commands.py && python3 tools/tidy.py
    buildifier -lint=fix -r . && buildifier -mode=check -lint=warn -r .

Before calling work done: fastbuild, `-c opt` and `--config=asan` pass; tidy reports 0 findings; buildifier is clean; the replay says PASS if replayed code changed; `tools/wasm/run.sh` says PASS if the library, a GL-free unit suite, `test/wasm` or the benchmark page changed.

## Things that bite

- `test/mock_gl` logs every GL call as a WebGL2 JavaScript statement. The same log is what the browser replay executes, so a mock function must log valid JavaScript (or a `native.` line for calls WebGL2 does not have, which makes that trace unreplayable on purpose).
- `GLCB_WEBGL_EXT=1` stands for an Emscripten build in the mock (`//test/mock_gl:mock_gl`); `mock_gl_core` is native GLES 3.0. Code that differs between the two needs a case in both `test/integration/core_profile_test.cc` and a WebGL-side suite.
- WebGL2 rejects call sequences native GLES accepts: a buffer bound as a transform feedback target must not be bound anywhere else, and a buffer cannot change between index and non-index use. `test/real_gl` and the replay exist to catch these.
- Targets tagged `wasm` are built and tested only by `--config=wasm`; `.bazelrc` filters them out everywhere else, builds and tests separately. Every `wasm_cc_binary` and `wasm_node_test` needs the tag (`tools/wasm/run.sh` checks). A new GL-free unit suite gets its `_wasm` twin from the `UNITS` table in `test/unit/BUILD.bazel`. Keep them `threads = "off"`: googletest links `-pthread` otherwise, against objects built without it.
- A unit suite's wasm twin has 16 MB of memory and cannot grow it. Eigen's matrix over 262144 unknowns does not fit beside a suite's vectors: keep a unit case at 65536 or fewer, and leave the large grids to `dispatch_bench`.
- A CPU reference is compiled with whatever flags the build has. With `-mfma` GCC fuses `x * a + b` into one rounding, also when it is written through doubles; `bench::mulAdd` keeps the two roundings with a volatile, and a reference that multiplies and then adds goes through it. It keeps only its own product apart: a product passed to it as the addend is fused with its addition once it is inlined, so a sum of two products rounds each through a volatile (`race::squared`). CI's `cpu_best` job runs everything with those flags.
- OpenMP's `reduction` adds the threads' shares in no fixed order, so a float sum differs from run to run. `StencilSolve` keeps a share per row and adds the rows in order; do the same for any sum a result is judged by.
- A suite under node sees neither the environment nor the host's files: no `--test_filter`, no sharding, no per-case XML. Pass `--test_arg=--gtest_filter=...`.
- A wasm program that creates a Flecs world needs `-sSTACK_SIZE` above emcc's 64 KB default, or world creation overflows the stack.
- A page that waits for a GPU fence cannot be timed with Chrome's `--virtual-time-budget` (it passes or fails by luck); `tools/wasm/page.js` waits on the real clock.
- Only CI's `gpu`, `gpu-macos` and `gpu-native` jobs draw with a graphics card; everything else is a CPU rasterizer. `gpu` is a self-hosted Windows runner (a Radeon: the pages in the browsers installed there); `gpu-macos` is a self-hosted Mac (Intel UHD 630: Brave, on ANGLE's Metal, and Firefox, whose textures end at 8192 a side there) and runs the browser pages too. Neither waits for the `windows` job. `gpu-native` does: it runs the benchmark program that job built, on the Radeon, after it. `tools/gpu/run.js` refuses to pass on a CPU rasterizer. A result that depends on the hardware (float blending order, NaN bits, filter weights, timings) is not settled until those jobs have run it.
- A browser on the Mac that starts and never asks for its page is waiting on a window: Brave's updater asks whether to check for updates from its second start in an account, headless or not. The `gpu-macos` job answers it with `defaults write` before the pages; the login session was not the cause.
- The `real_gl` tier runs where the prebuilt ANGLE of `miinso/gl-boilerplate` has been run (`tools/angle_hosts.bzl`): Linux x86_64, on Mesa llvmpipe, and Windows x64 with MSVC, on Direct3D 11, which is a software rasterizer on CI's hosted runner. On Windows EGL is loaded at run time through glad (`REALGL_GLAD_EGL`: the Windows ANGLE is two DLLs and no import library). Only CI's `windows` job builds and runs that side, so a change to `test/real_gl`, `bench/` or their BUILD files is not settled until that job has run it: a case written on llvmpipe has met one rasterizer. A fence that llvmpipe signals within a sleep of 2 ms, Direct3D's software rasterizer once did not, and a slot that fills drops the next read: a case waits for a fence with `glFinish`, not with a sleep. A header that reaches `<windows.h>` meets its macros (`near`, `far`, `min`, `max`).
- Every suite outside the `wasm` tag is also built and run by MSVC: CI's `windows` job runs `bazel test //...` there, fastbuild and as the benchmark program is built, and Bazel skips what is marked Linux's (`dispatch_bench_test`, which starts the program through a POSIX shell, and `//test/real_gl:compute_test`, see below). Nothing else compiles them with MSVC, so what GCC and Clang take and MSVC does not (a GNU extension, a flag in `copts`) shows in that job only. The warnings every suite is compiled with are in `tools/warnings.bzl`, where MSVC has its own.
- The prebuilt ANGLE (M130, `fffbc739779a`) has a use of freed memory in its Direct3D 11 backend: a transform feedback binding keeps its buffer after it is unbound (`TransformFeedback11::getSOBuffers`; ANGLE's `main` clears it), so a capture of fewer arrays after one of more hands Direct3D the old buffer, deleted or not. `//test/real_gl:compute_test` does that across the devices it makes in one context and dies in another place each run, which is why it is Linux's until that ANGLE is replaced; its cases pass one at a time. Freed memory mostly still reads, so this shows as a rare crash: to see it at once, run the program with the page heap on (`gflags /p /enable <program>.exe /full`), as was done for the other programs of the tier and `dispatch_bench`, which came out clean.
- `//bench` runs on that tier's context, so its times are llvmpipe's: good for before and after on one machine, not for what a graphics card does. A benchmark checks what it computed and the program exits with 1 if that is wrong; keep it that way when adding one. `bench/dispatch_page.html` is the same workload in a browser. The logs of the `gpu` and `gpu-native` jobs are the only place a graphics card's times appear: in the first the page's table for each browser, and in the second the tables of the Windows build of `dispatch_bench`, native on ANGLE: one on Direct3D 11 and one on the card's OpenGL driver (`--angle_backend=gl`), which is not what a browser draws with. Both fail on a wrong result, never on a time. A graphics card moves a texture of a ramp or of one value up to twice as fast as one of arbitrary numbers (`docs/benchmarks.md` has the Radeon's times), so a story starts from numbers in no pattern (`countStart` in `bench/story.h`) and a new one must too, or its time flatters the card. The `blend` story's floats are judged in ulps from the CPU's result (`bench/story.h` has the bounds and why); how far a card's driver lands from it is only seen in those jobs.
- An array in a buffer that a dispatch gathers is copied into its texture whenever it was written since the last copy. On Direct3D 11 that copy costs about three steps (`docs/benchmarks.md` has the Radeon's times and the draws that were tried instead), so a kernel that gathers what the last step wrote wants its arrays in textures. `Device::gatherCopies()` counts the copies, and a benchmark story says how many its steps call for (`copies()` in `bench/story.h`): a new story must too, and the program and the page fail on any other count.
- A reduction sums an array that takes 8 rows or more of its texture in blocks of 8 by 8 texels, a smaller one in runs of the index (`reduce::windows`). The two orders give other float bits, and which one a stage takes depends on `caps().textureSize`: a CPU reference folds with `reduce::folded(..., textureSize)` or `foldedBy`, never with a loop over `i / window`. Floats can agree in both orders by chance (the first real_gl case's 100000 do), so a case that is about the order asserts on the CPU that its floats tell the two apart.
- An array has rows of 4096 texels wherever it fits a texture of the context in them, and rows of 8192 or more only where it does not (`kernel::fold`): 67108864 floats are 8192 by 8192 where textures may be 8192 a side and 4096 by 16384 where they may be 16384. The order of a large sum follows those rows, so a CPU reference of a solve takes the side too (`conjugate(..., maxSide)`, `judgeSolve(dev, ...)` passes `caps().textureSize`). `Device(api, side)` holds a device to a side and `--texture_side=` the benchmark's devices. The grids of 4096 and 8192 a side are in `dispatch_bench` only with `--large`, and only CI's `gpu-native` job runs them: on llvmpipe a frame of the largest is tens of seconds.
- `Device::dispatches()` counts the dispatches a device drew, and a solve story says how many its steps call for (`draws()` in `bench/solve.h`): the program fails on any other count, so a change to how an iteration is drawn changes that function first. A part of an iteration is timed by taking it again (`cg/grid/again/<part>`, `s/part`); the parts add up to less than the iteration wherever drawing the same thing again is cheaper than drawing it first, so read them as shares, not as a sum.
- CI builds nothing for a pull request of documents alone (or of the review's workflow, which builds nothing), and times the benchmark program on the Radeon (the `gpu-native` job) only where a file of the pull request reaches it. `tools/ci/changes.sh` says which, from the paths, and `tools/ci/changes_test.sh` holds it (the `changes` job runs it first). A path it does not know runs everything, so a new directory that cannot reach the benchmark program wants a line there. Every job that uses Bazel sets it up through `.github/actions/bazel`. `done` is the one check that stands for the hosted jobs.
- A cloud session cannot download GitHub source archives. A new `bazel_dep` fetched that way (emsdk, Google Benchmark) goes into `tools/cloud/github_archives.sh`.
- Flecs 4.2: `it.world()` is the real world, not the stage. Record through `glcb::stream(it, pass)`.
- `user.bazelrc`, `.bazeliskrc` and `MODULE.bazel.lock` are machine-local and ignored. In a sandbox where `bcr.bazel.build` is blocked, `user.bazelrc` may point `--registry` at the registry's GitHub mirror; never check that in.

## Reporting

Result first: test counts and which configurations passed, coverage numbers and how they were measured, seeded defects caught, real-GL and replay outcome. List separately what could not be run. Propose the next cycle as a short unit-then-integration list.
