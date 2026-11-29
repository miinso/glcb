# Measurements

These are times from CI's jobs on the Radeon. The native ones came from the `gpu` job while it ran the benchmark program too, which the `gpu-native` job runs now. [benchmarks.md](benchmarks.md) says how the jobs take them.

- **The machine.** A Radeon beside a Ryzen with sixteen threads. The card is an integrated one and shares the CPU's memory.
- **The drivers.** ANGLE on Direct3D 11, ANGLE on the card's OpenGL driver, and the browsers on the runner.
- **The problem.** A Poisson problem on a square grid, solved by Jacobi steps and by conjugate gradients.
- **The runs.** Each number is one run. Two runs of the same CPU row were up to a third apart.

The tables name a grid by its side.

| Side | Unknowns |
| --- | --- |
| 32 | 1024 |
| 256 | 65536 |
| 1024 | 1048576 |
| 2048 | 4194304 |
| 4096 | 16777216 |
| 8192 | 67108864 |

## An iteration of conjugate gradients, change by change

This table is the summary. The sections below give each row's source and its parts.

| Direct3D 11 | 32 | 256 | 1024 | 2048 |
| --- | --- | --- | --- | --- |
| Before pull request 56 | 67 us | 251 us | 3.22 ms | 12.9 ms |
| Pull request 56: a stage sums blocks of 8 by 8 | 63 us | 222 us | 2.42 ms | 9.00 ms |
| Pull request 57: a stage tests for the end once a block | 67 us | 200 us | 1.99 ms | 7.05 ms |

## Jacobi and conjugate gradients on the card

The source is the `gpu` job of pull request 50, native on the Radeon.

| Side | Jacobi step, Direct3D 11 | Iteration, Direct3D 11 | Iteration, OpenGL |
| --- | --- | --- | --- |
| 32 | 6 us | 73 us | 86 us |
| 256 | | 274 us | 189 us |
| 1024 | 0.50 ms | 2.94 ms | 2.81 ms |

- A Jacobi step at 1024 a side took 2.3 times a `step` over the same number of elements. `step` reads one texel where Jacobi reads five.
- An iteration at 1024 a side took 5.8 Jacobi steps. It draws three kernels and two reductions, 11 draws at that size.
- At 32 a side an iteration draws 7 times and a Jacobi step once. There a draw costs more than its elements.

### How near the card's result is

- Jacobi's x was the CPU's to the bit at every size.
- Conjugate gradients ended 3, 5 and 4 ulps of the largest element from the CPU's, at the three sizes.
- Both of the card's drivers gave those distances. Mesa llvmpipe and Direct3D's software rasterizer are 0 away.
- The benchmark allows 256.

### What the card rounds

The card rounds the division differently, and nothing else. The source is the page's probe in the `gpu` job of pull request 52. Brave and Firefox gave the same lines.

The probe takes one iteration apart over 65536 elements.

- A p has the CPU's bits. So has every window of both dot products.
- All three updates have the CPU's bits. A fused product would show in 13000 to 16000 of their elements.
- 16150 quotients can tell the two candidates apart. 13347 of them are the product with the rounded reciprocal, and 2120 the rounded quotient.
- 3982 of the 65536 quotients are neither. They are up to 2 ulps from the rounded quotient.

So the card multiplies by a reciprocal, and not always by the rounded one. No CPU has the card's solve.

- The benchmark holds a solve against eight CPU solves. They are the combinations of reciprocal quotients, fused updates and fused dot products.
- The card is 2 to 4 ulps of the largest element from each of them at 32 a side, and 3 to 5 at 256.
- A software rasterizer is 0 from the first of them.
- An iteration divides twice. That is the card's whole distance.

The browsers gave the native distances, and 7 ulps at 2048 a side. There a Jacobi step took 1.53 ms and an iteration 12.8 ms.

## Against the CPU beside the card

### Eigen with a sparse matrix

The source is the `gpu` job of pull request 53. Eigen 5 ran on one thread of the Ryzen, with SSE2 as MSVC builds it (`eigen_solve.h`).

| Jacobi step | 32 | 256 | 1024 | 2048 |
| --- | --- | --- | --- | --- |
| Radeon, Direct3D 11 | 6.1 us | 20 us | 0.50 ms | 1.54 ms |
| Eigen, one thread | 2.9 us | 196 us | 3.55 ms | 15.2 ms |

| Iteration of conjugate gradients | 32 | 256 | 1024 | 2048 |
| --- | --- | --- | --- | --- |
| Radeon, Direct3D 11 | 65 us | 251 us | 3.20 ms | 13.0 ms |
| Radeon, OpenGL | 87 us | 190 us | 2.84 ms | 13.3 ms |
| Eigen, one thread | 4.4 us | 297 us | 6.09 ms | 26.9 ms |

- **Jacobi.** The card is 7 to 10 times the CPU from 256 a side up. It is half the CPU at 32, where a draw costs more than a thousand elements do.
- **Conjugate gradients.** The card is twice the CPU on the two large grids and level with it at 256. It is a fifteenth of the CPU at 32.
- **Why.** An iteration is seven to eleven draws. Most are reductions, which a CPU does in one pass over memory.
- **The CPU's handicap.** Eigen had one thread of sixteen, no AVX, and a sparse matrix where a loop over the grid would do.

So this card earns ten times on a kernel that is one draw, and two times on a kernel made of reductions. It earns nothing below tens of thousands of elements.

### Eigen on the grid itself

The source is the `gpu` job of pull request 54. It gave the CPU what the first comparison withheld.

- `StencilSolve` solves with no matrix: Eigen arrays, a row at a time.
- A second build of the program adds AVX2 and OpenMP's sixteen threads.

| Jacobi step | 32 | 256 | 1024 | 2048 |
| --- | --- | --- | --- | --- |
| Radeon, Direct3D 11 | 6.1 us | 20 us | 0.50 ms | 1.54 ms |
| Stencil, one thread, SSE2 | 1.6 us | 39 us | 0.30 ms | 2.02 ms |
| Stencil, sixteen threads, AVX2 | 1.7 us | 4.6 us | 82 us | 1.54 ms |

| Iteration of conjugate gradients | 32 | 256 | 1024 | 2048 |
| --- | --- | --- | --- | --- |
| Radeon, Direct3D 11 | 74 us | 252 us | 3.22 ms | 12.9 ms |
| Stencil, one thread, SSE2 | 4.0 us | 76 us | 1.36 ms | 7.56 ms |
| Stencil, sixteen threads, AVX2 | 3.9 us | 15 us | 0.28 ms | 4.92 ms |

- **Jacobi, one thread.** The card keeps a factor of two at 256 a side and 1.3 at 2048. It loses at 1024, where the CPU's arrays still fit its cache.
- **Jacobi, sixteen threads.** The CPU is four to six times the card up to 1024 a side. The two are level at 2048, where both wait on the same memory.
- **Conjugate gradients.** The CPU is ahead at every size: by 1.7 to 19 times on one thread and 2.6 to 19 on sixteen.
- **The result.** Jacobi is the reference's to the bit on both. Conjugate gradients end 3 to 7 ulps from the reference on the card, and 3 to 27 on the CPU's grid.

So this card wins a Jacobi step only against one thread, and only at two of the four sizes. It wins conjugate gradients nowhere.

## Where an iteration spends its time

The source is the `gpu` job of pull request 55.

An iteration has five parts (`Part` in `bench/solve.h`).

| Part | What it computes |
| --- | --- |
| `apply` | q = A p |
| `pq` | the dot product of p and q |
| `advance` | x and r |
| `rr` | the dot product of r with itself |
| `direct` | the next p |

The benchmark times a part by taking it again.

- Each part writes nothing it reads. So a solve that takes one part four times more ends in the same x.
- The benchmark checks that solve like any other.
- `dispatch_bench` has a row for each part: `cg/grid/again/<part>`.
- `s/part` is what the row has more than the plain solve, divided by four.

A solve's row also gives `draws/step`, from `Device::dispatches()`. The program holds it to what the steps call for.

- A Jacobi step is one dispatch.
- An iteration is seven to eleven: three kernels, and two reductions of two to four stages.

| Side | Driver | Iteration | `apply` | `pq` | `advance` | `rr` | `direct` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2048 | Direct3D 11 | 12.9 ms | 1.14 ms | 5.56 ms | 2.29 ms | 2.24 ms | 1.14 ms |
| 2048 | OpenGL | 13.4 ms | 1.21 ms | 6.12 ms | 2.34 ms | 2.07 ms | 1.16 ms |
| 1024 | Direct3D 11 | 3.22 ms | 0.39 ms | 1.12 ms | 0.60 ms | 0.56 ms | 0.30 ms |

- The two dot products are 60% of an iteration at 2048 a side.
- The first stage of a dot product reads every element once and writes one element for every 64.
- That stage takes twice what a kernel takes to read two arrays of that size and write a third.

On the smallest grid the parts do not add up to the iteration.

- At 32 a side the dot products took 20 and 15 us, and each kernel about 1 us.
- The iteration took 67 us. So nearly half of it is in no part.
- A part taken again follows itself, with the same program and the same target.
- The missing half is what a draw costs when those change: about 10 us a draw on Direct3D 11.
- So on that grid an iteration costs its seven draws, not its elements.

A part's time is the difference of two runs. At 32 a side one came out below zero.

## The first stage of a reduction

### The shape of the window

The source is a spike on a branch that never merged: the `gpu` job of run 44371429085.

The spike timed one dispatch that sums 4194304 floats in a texture, a window at a time. It checked each form against the CPU's sums in the same order.

| Window | Direct3D 11 |
| --- | --- |
| Run of 4 | 0.86 ms |
| Run of 8 | 0.80 ms |
| Run of 16 | 0.82 ms |
| Run of 64 | 2.14 ms |
| Run of 64, no test for the end of the array | 2.12 ms |
| Run of 64, place in the row worked out once | 2.13 ms |
| Run of 256 | 2.06 ms |
| Block of 4 by 4 | 0.41 ms |
| Block of 8 by 8 | 0.55 ms |
| Block of 16 by 16 | 1.05 ms |
| A copy of 4194304 floats | 0.81 ms |

| 64 terms a sum | Direct3D 11 | OpenGL |
| --- | --- | --- |
| Sum, run of 64 | 2.14 ms | 1.94 ms |
| Sum, block of 8 by 8 | 0.55 ms | 0.95 ms |
| Product of two arrays, run of 64 | 4.51 ms | 5.72 ms |
| Product of two arrays, block of 8 by 8 | 0.89 ms | 1.07 ms |

- A stage summed runs of 64 texels of one row then.
- The same 64 terms are 3.9 times faster as a square than as a run. For the product of two arrays the factor is 5.1.
- Runs of 4, 8 and 16 take what a copy takes.
- Neither the test for the end nor the place in the row costs anything in a run.
- Nobody found out why a run of 64 costs 2.6 times a run of 16.
- The times say this much: the card reads texels that are near in both directions faster than the same number along one row.

So a stage sums blocks of 8 by 8 wherever its array takes 8 rows of its texture or more (`reduce::windows`).

- A block is another order for the same terms. So a large sum of floats has other bits than it had.
- Those bits follow how long a row of the context's textures is.

### After the change to blocks

The source is the `gpu` job of pull request 56.

| Iteration of conjugate gradients | 32 | 256 | 1024 | 2048 |
| --- | --- | --- | --- | --- |
| Direct3D 11, before | 67 us | 251 us | 3.22 ms | 12.9 ms |
| Direct3D 11, after | 63 us | 222 us | 2.42 ms | 9.00 ms |
| OpenGL, after | 80 us | 172 us | 2.38 ms | 9.07 ms |
| Stencil, one thread | 3.9 us | 74 us | 1.15 ms | 7.08 ms |
| Stencil, sixteen threads, AVX2 | 4.2 us | 15 us | 0.30 ms | 5.15 ms |

| 2048 a side, Direct3D 11 | Iteration | `apply` | `pq` | `advance` | `rr` | `direct` |
| --- | --- | --- | --- | --- | --- | --- |
| Before | 12.9 ms | 1.14 ms | 5.56 ms | 2.29 ms | 2.24 ms | 1.14 ms |
| After | 9.00 ms | 1.18 ms | 2.92 ms | 2.37 ms | 1.19 ms | 1.15 ms |

- An iteration takes a quarter less at 1024 a side and 30% less at 2048.
- The dot products are 46% of an iteration where they were 60%.
- `advance` reads four arrays and writes two. It is now the largest draw.
- x ended 3, 5, 6 and 4 ulps from the reference, where it had ended 3, 5, 4 and 7. The other order gives other bits, as near.
- The CPU is still ahead at every size. On one thread at 2048 a side it leads by 1.3 times, where it led by 1.7.

The spike's times promised about 7.7 ms, not 9.00 ms. `pq` in a solve took 2.92 ms. Its first stage alone had taken 0.89 ms over arrays that no draw had just written.

### The test for the end of the array

The source is a second spike, not merged either: the `gpu` jobs of runs 44526617844 and 44530068898.

The spike took the dot product of two arrays of 4194304 floats 16 times, as the device makes it. It checked each take against the exact sums.

First, where the 2.92 ms goes, on Direct3D 11:

- Over arrays that a dispatch had drawn, every stage together took 2.98 ms. `pq` in a solve took 2.95 ms in that run.
- The first stage alone took 2.86 ms. So the later stages and the changes of program are 0.12 ms.
- Over uploaded arrays the first stage took 2.01 ms.
- So reading a texture that a draw wrote takes the card 0.85 ms longer than reading an uploaded one.
- The card's OpenGL driver reads the two alike: 2.97 ms.

Then, what the block written by hand did differently. It differed in one thing: the stage tested for the end of the array on every term.

| First stage of the dot product | Uploaded, Direct3D 11 | Drawn, Direct3D 11 | Uploaded, OpenGL | Drawn, OpenGL |
| --- | --- | --- | --- | --- |
| Test on every term | 2.01 ms | 2.86 ms | 2.97 ms | 2.97 ms |
| No test | 0.92 ms | 1.06 ms | 1.07 ms | 1.08 ms |
| Test once a block | 0.90 ms | 1.06 ms | 1.07 ms | 1.08 ms |

- "Test once a block" tests the block's last texel. Only a block that fails it tests every term.
- The sum of squares of one array (`rr`) took 0.66, 0.59 and 0.57 ms uploaded. Drawn, it took 1.07, 0.97 and 0.96 ms.
- In a run of the index the test costs nothing. Inside a block's two loops over two arrays it costs two thirds of the stage.
- Nobody found out why.

So a stage over blocks tests once a block.

### After the change to the test

The source is the `gpu` job of pull request 57.

| Iteration of conjugate gradients | 32 | 256 | 1024 | 2048 |
| --- | --- | --- | --- | --- |
| Direct3D 11, before | 63 us | 222 us | 2.42 ms | 9.00 ms |
| Direct3D 11, after | 67 us | 200 us | 1.99 ms | 7.05 ms |
| OpenGL, after | 90 us | 171 us | 1.97 ms | 7.13 ms |
| Stencil, one thread | 3.5 us | 66 us | 1.00 ms | 7.31 ms |
| Stencil, sixteen threads, AVX2 | 4.2 us | 14 us | 0.27 ms | 4.80 ms |

| 2048 a side, Direct3D 11 | Iteration | `apply` | `pq` | `advance` | `rr` | `direct` |
| --- | --- | --- | --- | --- | --- | --- |
| Before | 9.00 ms | 1.18 ms | 2.92 ms | 2.37 ms | 1.19 ms | 1.15 ms |
| After | 7.05 ms | 1.15 ms | 1.10 ms | 2.30 ms | 0.98 ms | 1.15 ms |

- An iteration takes 18% less at 1024 a side and 22% less at 2048.
- The smallest grid gains nothing. There a draw costs more than its work.
- The dot products are 30% of an iteration where they were 46%. `advance` is a third of it.
- The page took 7.16 ms in Brave and 7.13 ms in Firefox at 2048 a side.
- x ended 3, 5, 6 and 4 ulps from the reference, as before. The stage adds the terms in the order it did.
- At 2048 a side the card is level with one thread of the CPU: 7.05 ms against 7.31 ms, one run of each.
- The card is behind one thread at every smaller size, and behind sixteen threads at every size.

## Grids of 4096 and 8192 a side

`dispatch_bench --large` adds these two grids to the device's solves.

- A CPU rasterizer takes too long over them. So only CI's `gpu-native` job runs them.
- An array of 67108864 floats is 256 MB. A solve by conjugate gradients holds five.

### Why rows of 8192

- In rows of 4096 the largest array takes 16384 rows.
- 86% of the contexts that web3dsurvey.com counted allow 16384 a side, and 3% on Android.
- 98% allow 8192 a side, and 78% on Android.
- So an array that does not fit in rows of 4096 takes rows of 8192. Every smaller array keeps its rows.
- The Radeon allows 16384 a side. `--texture_side=8192` holds the program's devices to 8192, so the card lays the grid out as an 8192 context does.

### The times

The source is the `gpu` job of pull request 58, one run. A time over the largest grid is one or two frames of 16 steps.

| | 4096 a side | 8192 a side |
| --- | --- | --- |
| Jacobi step, Direct3D 11 | 4.95 ms | 21.1 ms |
| Iteration of conjugate gradients, Direct3D 11 | 26.2 ms | 117.6 ms |
| Jacobi step, OpenGL | 5.03 ms | 19.9 ms |
| Iteration of conjugate gradients, OpenGL | 26.9 ms | 108.6 ms |

| Direct3D 11, per unknown | 2048 a side | 4096 a side | 8192 a side |
| --- | --- | --- | --- |
| Jacobi step | 0.36 ns | 0.30 ns | 0.31 ns |
| Iteration of conjugate gradients | 1.67 ns | 1.56 ns | 1.75 ns |

- Jacobi's x was the CPU's to the bit at both sizes.
- Conjugate gradients' x was 5 ulps of the largest element from the CPU's at both sizes.
- The OpenGL driver gave the same x.

### The layouts the spike compared

The source is a spike before pull request 58, not merged: the `gpu` job of run 44539819452, one run.

| 8192 a side, Direct3D 11 | Jacobi step | Iteration |
| --- | --- | --- |
| 8192 rows of 8192 | 19.7 ms | 104.7 ms |
| 16384 rows of 4096 | 21.3 ms | 104.8 ms |

| 2048 a side | Jacobi step | Iteration |
| --- | --- | --- |
| 1024 rows of 4096, as the library folds it | 1.52 ms | 7.04 ms |
| 2048 rows of 2048 | 1.20 ms | 6.61 ms |

- On the OpenGL driver the spike's one frame of conjugate gradients took 173.5 ms an iteration at 8192 a side.
- Pull request 58 took 108.6 ms there. Nobody looked into which of the two is the driver's usual time.
- When a row of the texture is a row of the grid, a stencil's upper and lower neighbours are the texels above and below.
- Nothing in the library uses that yet.
