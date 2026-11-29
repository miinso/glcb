# Compute

A kernel becomes a draw, and a sum stays on the device.

- The headers are `glcb/kernel.h`, `glcb/reduce.h` and `glcb/glcb.h`.
- A sentence with "shall" is a rule in EARS form.
- The scenarios come from the suites that hold the rules, word for word.

## Kernels

A kernel names the arrays it reads and writes, its parameters and a GLSL body. `kernel.h` plans the program that runs it.

- The planner fuses the kernels of a program, in order, into one program.
- `Device::createArray`, `createComputePipeline` and `createBindGroup` make the parts.
- `CommandBuffer::dispatch` records one run of the program over its elements.
- The launch and each kernel's parameters travel in the frame's uniform buffer.

### Names

- If a kernel uses a name that the shader cannot hold, then the planner shall refuse the program with the name and the rule.

Such a name is a word of GLSL such as `flat`, a `gl_` prefix, or two underscores in a row. The reason comes from the plan, not from the compiler's log.

```gherkin
Scenario: a kernel that names an array with a word of GLSL makes no pipeline, and no shader either
  Given a kernel that writes an array called flat
  When a compute pipeline is asked for, over buffers and over textures
  Then there is none either way, with the plan's reason instead of a compiler's log
  And no shader was created
```

## Two homes for an array

| Home | What a dispatch is |
| --- | --- |
| A buffer | One captured draw of points, by transform feedback |
| A texture (`Home::Texture`) | One triangle over a framebuffer, an element per texel (`Backend::Grid`) |

- Where a program keeps its arrays in buffers, the device shall run a dispatch as one captured draw of points.
- Where a program keeps its arrays in textures, the device shall run a dispatch as one triangle over a framebuffer.

A program reads and writes arrays of one home. It gathers from either home.

A three-lane type takes four-lane texels in a texture. A framebuffer can draw into those.

## The rasterizer

A captured draw runs with the rasterizer off.

- While captured draws follow one another, the device shall leave the rasterizer off.
- When a draw that rasterizes follows a captured draw, the device shall turn the rasterizer on first.
- When a pass ends, the device shall hand the rasterizer back on.

Three draws rasterize: a draw of a raster pipeline, the triangle of a program over textures, and a capture that keeps its primitives.

```gherkin
Scenario: dispatches in a row share one rasterizer-off
  Given the same pipeline and bind groups
  When two dispatches, each with its bind group, are submitted in a compute pass
  Then the rasterizer is turned off once and on once, around both captured draws
```

## Gather

A kernel reads any element of another array through `load_<name>(i)`. A bind group names the arrays to gather.

- The device shall keep one texture for each gathered array that lives in a buffer.
- When a gathered array in a buffer has changed since its last copy, the device shall copy it into its texture before the dispatch.
- Where a gathered array lives in a texture, the device shall gather it with no copy.

The copy stays on the GPU: it is an upload from a pixel unpack buffer. `Device::gatherCopies()` counts the copies.

So over buffers a dispatch gathers the array it writes, and sees it as it was.

```gherkin
Scenario: a kernel may gather the array it writes
  Given a bind group that gathers an array and writes the same one
  When it is dispatched twice
  Then the group is accepted: the texture is the array as it was before the draw
  And each dispatch copies the array first, because the one before wrote it
```

## Rows

The device folds an array into rows of a power of two.

- A large array has rows of 4096 texels.
- An array takes rows of 8192 or more only where rows of 4096 do not fit a texture of the context.
- `Device(api, side)` holds a device to textures of `side` texels where the context allows more.
- An array on that device has the rows it has in every context of that size.

## A program over textures

- A bind group of a program over textures owns a framebuffer. The arrays the group writes are its colour attachments.
- A dispatch binds that framebuffer and sets the viewport to the rows its elements take.
- The dispatch draws with culling, depth test, blending and wireframe off.
- When a compute pass ends, the device shall bind the canvas again.
- The arrays a group reads and writes share one fold.
- If a bind group of a program over textures writes an array that it reads or gathers, then the device shall refuse the group.
- So two groups ping-pong between two arrays.

## Repeat

`CommandBuffer::repeat(steps, {there, back}, x, y, params...)` records a ping-pong as one command.

- Step s is a dispatch through group s modulo the number of groups.
- Each step has its own block in the frame's uniform buffer. The kernels read s as `iter`.
- After the first step, a step is three things: its block bound, the group's inputs and target, and its draw.

The suite for all of the above is `test/integration/compute_test.cc`. `test/real_gl/compute_test.cc` runs the same library on ANGLE.

## Reductions

`reduce.h` is a unit with no GL dependency. It describes a sum over an array, folded a window at a time.

| Function | What it gives |
| --- | --- |
| `stages(count, window)` | The number of elements each stage leaves |
| `stage(...)` | One stage, as a kernel that only gathers |
| `windows(...)` | Which window a stage takes |
| `plan(...)` | The window of every stage |
| `folded(...)` | The same terms in the same order, added on the CPU |

### Windows

- A window is a run of the index.
- For an array that takes at least 8 rows of its texture, a window of 64 is a block of 8 by 8 texels.
- So the order of a large sum follows how long a row of the context's textures is.
- `folded` takes that length as its last argument (`caps().textureSize`).

[measurements.md](measurements.md) has the times that led to blocks.

### On the device

- `Device::createReduction(type, window, gather, term, from)` makes the stages. Each stage has an array in a texture and a bind group.
- The first array that the term names gives the stages their size.
- `CommandBuffer::reduce` records the stages as one dispatch a stage.
- `load_x(i)` sums x. `load_x(i) * load_y(i)` is a dot product.
- The last stage leaves one element. A later kernel gathers it, so nothing returns to the CPU.

The device refuses what it cannot draw.

- If a name of the term has no fitting array of its type, then the device shall refuse the reduction with the reason.
- If the context cannot draw into the stages, then the device shall refuse the reduction with the reason.
- When the device refuses a reduction, the device shall make nothing.

An array fits when a texture of the context holds it. Stages of floats need `EXT_color_buffer_float`.

```gherkin
Scenario: a sum on the device moves no numbers between the CPU and the driver
  Given a reduction of floats that live in a texture
  When it is submitted twice
  Then no texture was uploaded to, no pixel was read, and no gathered array was copied
```

The suites are `test/unit/reduce_test.cc`, `test/integration/reduce_test.cc` and `test/real_gl/reduce_test.cc`.
