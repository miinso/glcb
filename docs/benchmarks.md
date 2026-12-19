# Benchmarks

`bench/` times a compute dispatch and checks what the dispatch computed. [measurements.md](measurements.md) has the times a graphics card gave.

A sentence with "shall" is a rule in EARS form.

## Two programs, one workload

| Program | Where it runs |
| --- | --- |
| `dispatch_bench` | Google Benchmark on the context of the `real_gl` tier. Built for Windows, it runs on Direct3D 11 through ANGLE. |
| `dispatch_page` | A browser's WebGL2 |

- Both run the stories of `stories.h`, over buffers and over textures.
- Both report what a dispatch costs and the rate at which elements go through it.

## What a benchmark checks

Each program compares every element it stepped with what the CPU expects (`story.h`, `accuracy.h`).

- If a counted element differs from the CPU's, then the program shall fail the run.
- If a float of the `blend` story lies beyond its bound, then the program shall fail the run.
- If the device made other copies than the story calls for, then the program shall fail the run.
- If the device drew other dispatches than a solve calls for, then the program shall fail the run.
- If a solve lies beyond its bound from the reference, then the program shall fail the run.
- A benchmark shall not judge a time.

`dispatch_bench` fails by exiting with 1. `dispatch_bench_test` runs the program once and reads its exit status.

## The solve stories

The solve stories (`solvers.h`) take a Poisson problem through two solvers.

| Story | A step | What it draws |
| --- | --- | --- |
| `relax` | A Jacobi step | One draw |
| `cg` | An iteration of conjugate gradients | Three kernels and two dot products |

- The device reduces the dot products. The kernels gather the scalars from where the reductions end.
- So nothing comes back to the CPU.
- A solve is 16 steps from zero.
- Each restart adds 1 to a tally on the device. The benchmark holds the run to that tally.

### The reference

`solve.h` is the reference on the CPU.

| Solver | Judged | Allowed |
| --- | --- | --- |
| Jacobi | To the bit | 0 |
| Conjugate gradients | In ulps of the solution's largest element | 256 |

- A driver is free to fuse the dot products and the updates. Its divisions land a handful of ulps off.
- Together those move a solve by at most 33 such ulps.
- One extra iteration moves a solve by a million.
- `solvers_test` holds both solvers to the reference on the real driver.

### Eigen on the CPU

`eigen_solve.h` solves the same problem on the CPU with Eigen 5. It gives a device's time something to stand against.

| Rows of `dispatch_bench` | The solve |
| --- | --- |
| `relax/eigen`, `cg/eigen` | A sparse matrix in rows, on one thread |
| `relax/eigen_stencil`, `cg/eigen_stencil` | `StencilSolve`: no matrix |

The benchmark holds all four to the same reference.

**With a matrix.**

- A Jacobi step is one product with the matrix.
- Conjugate gradients are Eigen's own `ConjugateGradient` with no preconditioner.
- Its Jacobi is 1 to 3 ulps of the largest element from the reference. The cause is the order in which it adds a row's neighbours.
- Its conjugate gradients are 3 to 6 ulps away up to 256 a side. They are 561 away at 1024 a side and 5126 at 2048, with SSE2.
- Eigen adds a dot product of floats up in running sums. A running sum loses more the longer it is.
- The device folds 64 terms at a time instead.
- Against conjugate gradients with exact dot products, the folded ones stay within 7 ulps at every size.
- Eigen's are 5121 away from those at 2048 a side.
- So the benchmark allows Eigen's conjugate gradients 16384 ulps. That is still a thirtieth of what one extra iteration moves.

**With no matrix.**

- `StencilSolve` is about the best a CPU does on a grid.
- The grid is an array with a border of zeros. The stencil is one expression a row.
- Its Jacobi adds in the reference's order. So it is the reference's to the bit.
- Its conjugate gradients add a dot product up a row at a time, and then the rows in their order.
- That keeps them within 27 ulps at every size, and the same whatever the threads do.
- So the benchmark holds them as closely as a driver.

`--config=cpu_best` builds the program with AVX2, fused multiply-adds and OpenMP. OpenMP shares out Eigen's sparse products, and the rows of a grid of 256 a side or more.

### Where a driver's solve is not the reference's

Two tools say why (`rounding.h`).

- `probe` takes an iteration apart, an operation at a time.
- For each operation it counts the elements with the bits of the rounded result, and those with the other candidate's.
- The other candidate is a product fused into its addition, or a quotient by the reciprocal.
- `taken` holds a solve against eight CPU solves, one for each combination of those choices.
- A solve is 0 away from the combination the driver took.

## The native program

`dispatch_bench` runs on the context of the `real_gl` tier ([testing.md](testing.md)).

### The method

- A frame records `steps` dispatches over `n` elements, submits them and calls `glFinish` once.
- The program times the frame on the wall's clock, after one frame that it does not time.
- That is the method of ANGLE's own perf tests.
- On a small array the time is what a step costs (`s/step`).
- On a large array it is the rate of elements (`items_per_second`).
- On Mesa llvmpipe the program times a CPU rasterizer. So nothing in CI compares a time with a limit.

### What an array holds

The counted stories start every element from a number of its own, in no pattern. What an array holds decides the rate at which a graphics card moves it.

The Radeon took these times natively, over a step of a million elements in textures. They came from the `gpu` job, when it still ran the benchmark program; the `gpu-native` job runs it now.

| The elements start as | A step |
| --- | --- |
| A ramp (7, 8, 9, ...) | 122 us |
| One value everywhere | 97 us |
| Arbitrary numbers | 214 us |

- Uints and floats took the same times, whatever the kernel computed.
- At 65536 elements the time was the same whatever the arrays held.
- Arrays in buffers showed no such difference.
- A computation worth a GPU has arbitrary numbers. So the benchmark times those.

### The copy before a gather

The `gather` story over buffers is the expensive one, and by more than its kernel.

- The device copies an array in a buffer into its texture before a step that gathers it after a write.
- The copy is `glTexSubImage2D` from the buffer.
- On Direct3D 11 ANGLE makes that copy through a second buffer and a draw of one point per texel.

The same Radeon took these times over a million elements.

| | Direct3D 11 | The card's OpenGL driver |
| --- | --- | --- |
| A step of `gather` over buffers, without its copy | 0.57 ms | |
| The copy | 1.57 ms | 0.22 ms |
| The copy, from a buffer with no capture since the last copy | 0.97 ms | |
| A step of `gather` over buffers, with its copy | 2.18 ms | 0.86 ms |
| A step of `gather/grid`, which has no copy | 0.21 ms | |

- So the cost of the copy is the backend's doing.
- The other stories ran 4 to 15 percent slower on the OpenGL driver than on Direct3D 11.
- A browser on Windows draws with Direct3D 11.

So an array that a kernel gathers step after step belongs in a texture (`Home::Texture`). A buffer is for an array that draws read, or that changes rarely.

- `Device::gatherCopies()` counts the copies, so a program sees whether it pays one a step.
- The benchmarks print the count as `copies/step`.
- `gather` over buffers calls for one copy a step. Every other story calls for none.

### The draws that did not replace the copy

The device's own draw of the buffer into the texture is nothing to rely on.

| Draw into the texture | Radeon, Direct3D 11 |
| --- | --- |
| A point per element | 2.14 ms |
| An instanced strip that carries 4 elements | 1.42 ms |
| A strip that carries 8 | 0.84 ms |
| A strip that carries 16 | 2.28 ms |
| A strip that carries 32 | 2.42 ms |

- One width in four beats the copy. Its neighbours do not.
- On Mesa llvmpipe the draws took 19 to 65 ms where the copy took 0.3 ms.
- The strip is a `GL_TRIANGLE_STRIP` of four vertices, drawn once per instance.
- It covers a row of texels as wide as the elements it carries.
- The elements are `uvec4` attributes of the instance, read from the buffer with a divisor of 1.
- The vertex shader hands them on as flat varyings. The fragment shader picks the lane by its x.
- The strip of 8, with two attributes, halved the copy. That is worth knowing if a card ever needs it.
- The probe that timed these draws is in the history of pull request 41.

### Backends

| Flag | The backend |
| --- | --- |
| `--angle_backend=gl` | ANGLE on the card's OpenGL driver (`EGL_PLATFORM_ANGLE_TYPE_OPENGL_ANGLE`) |
| `--angle_backend=gles` | ANGLE on the system's EGL, which needs no display |

- If the named backend does not start, then the program shall exit with 1.

The program never falls back to another backend.

### The `blend` story

The `blend` story steps floats: `x = x * 0.999 + its share`.

- Both terms are positive. So a shader that fuses them into one rounding stays within 1 ulp.
- The story adds two numbers to its line. Each is the largest distance of an element from the CPU's result.

| Column | Taken | Allowed |
| --- | --- | --- |
| `ulp/64` | After 64 steps from the start, before the timing | 4 ulps a step |
| `ulp/step` | In one more step, after the timing | 1 ulp |

- The WebGL conformance suite judges a shader's arithmetic this way: a reference in higher precision and a count of ulps.
- tfjs's benchmark page also takes accuracy in a pass of its own, against the CPU, beside the timing.

## Windows

The context and the program also build on Windows x64 with MSVC. ANGLE draws with Direct3D 11 there.

- The prebuilt ANGLE is two DLLs there, with no import library to link against.
- So the build attaches them as `miinso/simpac` does. `cc_import` makes Bazel copy them beside the program.
- The program loads them at run time through glad's EGL loader (`REALGL_GLAD_EGL` in `test/real_gl`).

### The `windows` job

The job runs on a hosted runner, on Direct3D's software rasterizer. That machine has no graphics card.

1. It runs the suites, built by MSVC. The `real_gl` tier is among them.
2. It builds the program.
3. It runs one iteration of every benchmark.
4. It runs the fourteen runs below, one for each check the program makes.
5. It builds the program again with AVX2 and OpenMP (`--config=cpu_best_msvc`).
6. It runs Eigen's rows from that build.

- When a run carries one of these flags, the program shall exit with 1.

| Benchmark, at 1024 elements | Flag |
| --- | --- |
| `step/feedback/repeat` | `--expect_extra_step` |
| `blend/grid/repeat` | `--expect_extra_step` |
| `blend/feedback/repeat` | `--expect_extra_last_step` |
| `gather/feedback/repeat` | `--expect_extra_copy` |
| `relax/grid/repeat` | `--expect_extra_step` |
| `cg/grid/dispatches` | `--expect_extra_step` |
| `cg/grid/dispatches` | `--expect_extra_copy` |
| `relax/grid/repeat` | `--expect_extra_solve` |
| `relax/eigen` | `--expect_extra_step` |
| `cg/eigen` | `--expect_extra_step` |
| `cg/eigen` | `--expect_extra_solve` |
| `relax/eigen_stencil` | `--expect_extra_step` |
| `cg/eigen_stencil` | `--expect_extra_solve` |
| `cg/grid/again/pq` | `--expect_extra_draw` |

### The `gpu-native` job

The `gpu-native` job runs what the `windows` job built, on the runner's graphics card. It runs only where a file of the pull request can reach the program. It is the one job on a graphics card that waits for the `windows` job.

- It runs the program once on Direct3D 11.
- It runs the program once with `--angle_backend=gl`, on the card's OpenGL driver.
- It runs the grids of 4096 and 8192 a side (`--large`), with textures held to 8192 a side, on each of those two.
- It runs Eigen's rows once more from the build with AVX2 and OpenMP.

The logs of those steps hold a card's native times: GLES 3.0 on ANGLE, with no browser between.

## The page

`bench/dispatch_page.html` runs the same stories in a browser, over 1024 to 4194304 elements.

- CI's `gpu` job prints the page's table for each browser on the runner.
- A page cannot hand its loop to a benchmark library. So it follows tfjs's benchmarks.

### The method

1. The page times a run from its recording until it has read back an element the run computed.
2. The page takes one run a frame, and does not count the first run.
3. The page doubles the steps of a run until the run takes 100 ms.
4. Then the page takes five samples.

- A page has no other way to wait for the GPU than a readback.
- A browser's clock is coarse on purpose. That is the reason for the 100 ms.
- Each sample is also on a GPU timer where the browser has `EXT_disjoint_timer_query_webgl2`.

### The table

- The table gives the least and the mean of both clocks.
- From the least it gives the time per step and the elements per second.
- It has the same two ulp columns for the `blend` story.
- Its last column is `copies/step`. The page checks it as the program does.

The solve stories run on the page too, in whole solves.

- `ulp_lg/16` is how far x is from the CPU's after a solve, in ulps of its largest element.
- The page holds the solves the device counted to the steps it timed.

The page judges results only.

- If a story computed a wrong result, then the page shall fail that story.
- The page shall not judge a time.

### Under the table

The page says how the browser's driver rounds an iteration of conjugate gradients. That rounding is what `ulp_lg/16` consists of.

- The probe gives seven lines, an operation each.
- The page gives a solve's distance from each of the eight CPU solves, on the grids up to 256 a side.
- Eight solves on the CPU are what a page has time for.
- The page reports these lines and does not judge them.

### Queries

| Query | What it does |
| --- | --- |
| `?quick` | Cuts the run down to seconds, for a CPU rasterizer |
| `?expect_extra_step` | Makes the page fail |
| `?expect_extra_last_step` | Makes the page fail |
| `?expect_extra_copy` | Makes the page fail |
| `?expect_extra_solve` | Makes the page fail |

`tools/wasm/run.sh` runs the page each way. [testing.md](testing.md) lists which stories each query must fail.
