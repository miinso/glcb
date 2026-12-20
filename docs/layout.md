# Layout

Every path, with what it holds.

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
| `glcb/kernel.h` | Describes a kernel and plans the program that runs it. See [compute.md](compute.md) |
| `glcb/reduce.h` | Unit: a sum over an array, folded a window at a time. See [compute.md](compute.md) |
| `test/unit/` | Small cases, one unit per suite |
| `test/integration/` | Recorder + device against `test/mock_gl` (a fake GLES3 that logs calls as WebGL2 JavaScript), and the Flecs module on a real world. `core_profile_test` builds without the WebGL extension layer, as on native GLES 3.0, and `angle_test` runs ANGLE's extension table against a fake loader |
| `test/real_gl/` | The same library on a real GLES 3.0 driver: headless ANGLE with WebGL validation on. Asserts on read-back bytes and pixels |
| `bench/` | The benchmark program and the benchmark page. See [benchmarks.md](benchmarks.md) |
| `demo/` | Demos of the library, and the problems they work out on the CPU to hold a device to. `race_problem.h`: the charges that Jacobi steps and conjugate gradient iterations race to solve for, the medium round them (vacuum, or a slab of water) and the A it makes, the residual of an x as the device sums it, and both solvers' x as the device takes their steps, conjugate gradients with or without Jacobi's preconditioner. `race_eigen.h`: the same A and conjugate gradients in Eigen, which the race's are held to. `race.h`: the race on a device, Jacobi and conjugate gradients with and without Jacobi's preconditioner on one problem in its medium, their residuals summed there, and the picture of the three side by side, over the water. `race_pace.h`: how its page paces the three and judges a race. `race.html` and `race_page.cc`: the page |
| `tools/replay/` | Replays the mock's log in a real browser to check the call sequences are legal WebGL2 |
| `test/wasm/` | The library built by emcc, and its smoke page. [testing.md](testing.md) lists what the page draws and reads back |
| `tools/gpu/` | `run.js` runs the replay, the smoke page and the benchmark page again on hardware WebGL2. It takes each of Chrome, Edge, Brave and Firefox that it finds. It fails on a CPU rasterizer, and on a browser that alters `readPixels`. CI runs it on a self-hosted Windows machine (the `gpu` job) and on a self-hosted Mac (`gpu-macos`) |
| `tools/wasm/` | `node_test.bzl`: the test rule that runs an emcc-built program under node. `run.sh`: the wasm tests, the tag checks, and the smoke page and the benchmark page (cut short) in headless Chrome |
| `tools/ci/` | `changed.sh` lists the files of a pull request. `changes.sh` says what they call for: a build, and the benchmark program on the graphics card. `changes_test.sh` is the suite of both |
