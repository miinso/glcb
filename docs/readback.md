# Readback

A read never waits for the GPU. The bytes arrive in a later submit.

| Call | What it does |
| --- | --- |
| `cb.readBuffer(slot, buffer, offset, size)` | Asks for bytes of a buffer |
| `cb.readPixels(slot, x, y, w, h)` | Asks for pixels of the pass's framebuffer |
| `dev.readback(slot)` | Returns the slot's latest payload and its `sequence` |

A device has sixteen slots.

## Rules

Each rule is one sentence in EARS form.

- When a submit replays a read, the device shall copy the source into a staging buffer of its own.
- When a submit replays a read, the device shall leave a fence for that read.
- When a submit has replayed one read or more, the device shall flush once.
- The device shall ask the oldest fence of every slot once a submit with a zero timeout.
- When a fence has signaled, the device shall fetch the bytes of its read.
- When the device delivers a payload, the device shall raise the `sequence` of that slot.
- While a slot has four reads in flight, the device shall drop a further read of that slot.

The copy is `copyBufferSubData` for a buffer, and `readPixels` into a pack buffer for pixels.

## Scenarios

The suite is `test/integration/readback_test.cc`. Two of its scenarios:

```gherkin
Scenario: a buffer read is staged, not fetched
  Given a stream that asks for 48 bytes of buffer 11 from offset 8
  When it is submitted
  Then the device creates a staging buffer and sizes it without data
  And copies the range into it through COPY_READ, which it releases again
  And leaves a fence, then flushes so the fence can signal

Scenario: the GPU never catches up
  Given fences that never signal
  When the same slot is requested on six submits
  Then four reads are staged and the other two are dropped
```

## The fetch

The fetch is the one call that WebGL2 and GLES 3.0 do not share.

| Build | The fetch |
| --- | --- |
| Emscripten | `getBufferSubData`. Emscripten cannot map a buffer for reading. |
| Native | `glMapBufferRange(GL_MAP_READ_BIT)` |

- `glcb::readBoundBuffer` picks one at compile time.
- Both paths have a mock test.
- The native path also runs on ANGLE. The WebGL path also runs in the browser replay.

## With the Flecs module

Put a `readPixels` that must see every thread's draws in a pass of its own.

- Give that pass the same framebuffer, no clear and a later `order`.
- Inside the drawing pass the read sits in one thread's stream. That places it ahead of the other threads' draws.

## Limits

- Readback takes RGBA8 pixels only.
- Readback takes no multisampled source.
- Under WebGL2 an index buffer cannot be a `readBuffer` source. A WebGL buffer cannot change between index and non-index use.
