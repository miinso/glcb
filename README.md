# glcb

glcb is a WebGPU-style command buffer over WebGL2 and GLES 3.0. It is header-only C++17.

You record commands into a `CommandBuffer`. A `Device` replays them in one submit.

## What it does

- **Draws.** The recorder takes pipelines, vertex and index buffers, textures, uniforms and draws. The device skips state that did not change.
- **Compute.** A kernel names its arrays, its parameters and a GLSL body. The device runs it over every element.
- **Two homes for an array.** A buffer makes a dispatch a transform feedback draw. A texture makes it one triangle over a framebuffer.
- **Gather.** A kernel reads any element of another array through `load_<name>(i)`.
- **Reductions.** `createReduction` folds a sum or a dot product on the GPU. A later kernel gathers the result, so nothing returns to the CPU.
- **Readback.** `readBuffer` and `readPixels` never wait for the GPU. The bytes arrive in a later submit.
- **Extensions.** The device turns on nine optional WebGL2 extensions where the context offers them.
- **Flecs.** A Flecs v4 module keeps one stream per pass per stage and replays them in a `Submit` phase.

## Example

This kernel numbers 5000 elements on the GPU.

```cpp
using namespace glcb::kernel;

// A kernel names the arrays it writes and gives a GLSL body.
Kernel number;
number.name = "number";
number.out = {{"id", Type{Scalar::U32, 1}}};
number.body = "s.id = uint(gid) * 3u + 5u;";
const Program program{{&number}};

// The device needs a current WebGL2 or GLES 3.0 context.
glcb::Device dev;
std::string why;  // the reason, when the device refuses something
const glcb::ComputePipelineId pipeline = dev.createComputePipeline(program, Layout{}, &why);
const glcb::ArrayId id = dev.createArray(Type{Scalar::U32, 1}, 5000, nullptr, Home::Texture);
const glcb::BindGroupId group = dev.createBindGroup(pipeline, {}, {{"id", id}}, &why);

// Record, then replay in one submit.
glcb::CommandBuffer cb(dev.caps().uboAlign);
cb.setComputePipeline(pipeline);
cb.setBindGroup(group);
cb.dispatch(5000, 1);

glcb::PassDesc pass;
pass.raster = false;  // a compute pass
dev.submit(pass, cb);
// Element i of the array now holds i * 3 + 5.
```

The headers are `glcb/glcb.h` and `glcb/kernel.h`.

## Where it runs

| Target | Driver | What CI runs there |
| --- | --- | --- |
| Browser (Emscripten) | WebGL2 | The wasm tests, the smoke page, the benchmark page, the replay |
| Linux x86_64 | ANGLE on Mesa llvmpipe | Every suite, the benchmark program |
| Windows x64 (MSVC) | ANGLE on Direct3D 11 | Every suite but two, the benchmark program |
| Windows, a Radeon | Direct3D 11 and the OpenGL driver | The browser pages, the benchmark program |
| macOS, Intel UHD 630 | ANGLE on Metal (Brave), Firefox | The browser pages |

The last two rows run on self-hosted machines. In CI every other row draws with a CPU rasterizer.

## Build and test

glcb builds with Bazel. `.bazelversion` names the release.

    bazel test //...                              # everything
    bazel test --test_tag_filters=unit //...      # or integration, real_gl
    bazel test --config=asan //...
    bazel run -c opt //bench:dispatch_bench       # timings on the real driver; -- --benchmark_filter=grid for some
    bazel test --config=wasm //...                # the targets emcc builds, under node
    tools/replay/run.sh                           # the mock's trace, replayed in headless Chrome
    tools/wasm/run.sh                             # the wasm tests and the pages in headless Chrome

[docs/testing.md](docs/testing.md) covers coverage, lint and the editor setup.

## Layout

| Path | What |
| --- | --- |
| `glcb/stream.h` `arena.h` `cached.h` `ring.h` `cache.h` `hash.h` | Units with no GL dependency: byte stream, uniform arena, state filter, query ring, keyed cache, FNV-1a |
| `glcb/ext_names.h` | Unit: each optional extension under its WebGL name and its native name |
| `glcb/readback.h` | Unit: the read requests in flight for one slot, and the latest payload |
| `glcb/program_desc.h` `program.h` | A plain description of a GL program, its cache key, and the builder |
| `glcb/glcb.h` | The recorder (`CommandBuffer`) and the replayer (`Device`) |
| `glcb/angle.h` | The extension table for a context that ANGLE made |
| `glcb/glcb_flecs.h` | The Flecs v4 module |
| `glcb/shader.h` | Fuses a chain of pointwise stages into one transform feedback shader |
| `glcb/kernel.h` | Describes a kernel and plans the program that runs it |
| `glcb/reduce.h` | Unit: a sum over an array, folded a window at a time |
| `test/unit/` | One suite per unit |
| `test/integration/` | Recorder and device against `test/mock_gl`, a fake GLES3 that logs every call |
| `test/real_gl/` | The same library on headless ANGLE with WebGL validation on |
| `test/wasm/` | The library built by emcc, and its smoke page |
| `bench/` | The benchmark program and the benchmark page, one workload for both |
| `demo/` | Demos of the library, and the problems they work out on the CPU |
| `tools/replay/` | Replays the mock's log in a browser to prove the calls are legal WebGL2 |
| `tools/gpu/` | Runs the replay and the pages on a graphics card |
| `tools/wasm/` | The rule that runs an emcc program under node, and the page runner |

## Documents

- [docs/layout.md](docs/layout.md): every path, with what it holds.
- [docs/compute.md](docs/compute.md): how a kernel becomes a draw, and how a sum stays on the device.
- [docs/readback.md](docs/readback.md): how a read avoids a wait, and its limits.
- [docs/testing.md](docs/testing.md): the tiers, the WebAssembly targets, coverage, the replay and lint.
- [docs/benchmarks.md](docs/benchmarks.md): what the benchmarks time and how they check their results.
- [docs/measurements.md](docs/measurements.md): the times a Radeon gave, beside a CPU on the same machine.
- [docs/review.md](docs/review.md): how to ask Claude for a review of a pull request, and what pays for it.

## Limits

- Readback takes RGBA8 pixels only, and no multisampled source.
- Under WebGL2 an index buffer cannot be a `readBuffer` source.
- A program keeps all its arrays in buffers or all in textures.
- The `real_gl` tier runs on Linux x86_64 and on Windows x64. One suite of it, `compute_test`, runs on Linux only.
- Headless Chrome has all nine extensions. The fallbacks without them have not run in a browser.

## Working on this repo

`CLAUDE.md` holds the working rules: the test-first order, Gherkin comments, coverage markers and the commands. `.github/workflows/ci.yml` runs the tests, coverage, lint, the replay and the wasm build on every pull request. `.github/workflows/review.yml` has Claude review a pull request that is ready. `tools/cloud/setup.sh` sets up a Claude Code cloud environment.
