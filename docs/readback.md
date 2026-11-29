# Readback

`cb.readBuffer(slot, buffer, offset, size)` and `cb.readPixels(slot, x, y, w, h)` never wait for the GPU. Replay copies into a staging buffer the device owns (`copyBufferSubData`, or `readPixels` into a pack buffer), leaves a fence and flushes once per submit. Each later submit asks the oldest fence of every slot with a zero timeout and, once it has signaled, fetches the bytes; `dev.readback(slot)` returns the latest payload and a `sequence` that grows with each delivery. A slot keeps four requests in flight and drops further ones.

The fetch is the one call WebGL2 and GLES 3.0 do not share: `getBufferSubData` under Emscripten (which cannot map for reading), `glMapBufferRange(GL_MAP_READ_BIT)` elsewhere. `glcb::readBoundBuffer` picks at compile time; both paths have a mock test, the native one also runs on ANGLE and the WebGL one in the browser replay.

With the Flecs module, a `readPixels` that must see every thread's draws goes into a pass of its own (same framebuffer, no clear, later `order`): inside the drawing pass it would sit in one thread's stream, ahead of the others.

## Limits

Readback limits: RGBA8 pixels only, no multisampled source, and under WebGL2 no index buffer as a `readBuffer` source (a WebGL buffer cannot change between index and non-index use).
