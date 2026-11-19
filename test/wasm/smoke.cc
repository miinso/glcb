// Feature: the library built by emcc, running on the WebGL2 context of a page
//
//   tools/wasm/run.sh        builds this and runs smoke.html in headless Chrome
//
// By hand: bazel build --config=wasm //test/wasm:smoke_wasm, then open
// smoke.html. The page title starts with PASS or FAIL, followed by one part
// per scenario.
#include "glcb/glcb_flecs.h"
#include "glcb/reduce.h"

#include <emscripten/emscripten.h>
#include <emscripten/html5.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int kCanvas = 16;      // smoke.html's canvas is 16 x 16
constexpr int kMaxFrames = 120;  // a readback takes one to three submits
constexpr uint32_t kPixelSlot = 0, kFeedbackSlot = 1, kRowSlot = 2, kColumnSlot = 3, kCornerSlot = 4, kWireSlot = 5,
                   kDepthSlot = 6, kComputeSlot = 7, kGridSlot = 8, kReduceSlot = 9;
constexpr uint32_t kElements = 65536;         // of the compute scenario
constexpr uint32_t kGridElements = 1u << 20;  // of the one over textures: 256 rows of 4096 texels
// Of the sum and the dot product: folded 64 at a time, in stages of 16384, 256, 4 and 1 elements. The
// first is blocks of 8 by 8 of the 256 rows, the rest runs.
constexpr uint32_t kReduceElements = 1u << 20, kReduceWindow = 64;

constexpr uint8_t kColour[4] = {255, 51, 153, 255};
constexpr uint8_t kOverlay[4] = {51, 153, 255, 255};
constexpr uint8_t kStripes[4] = {153, 255, 51, 255};
constexpr int kLeft = 2, kRight = 14;  // the pixels of the middle row the two wedges below cover

// Two wedges, one from each side edge of the canvas, neither reaching the
// centre. The index buffer lists the left one first.
const float kWedges[12] = {-1, -3, -1, 3, -0.5f, 0, 1, -3, 1, 3, 0.5f, 0};
const uint16_t kWedgeIndices[6] = {0, 1, 2, 3, 4, 5};

// A wedge from the top edge, a triangle over the centre and a wedge from the
// bottom edge, in that order in the index buffer. The wedges stop short of
// the centre; rows kLow and kHigh of the middle column are inside them.
const float kStack[18] = {-3, 1, 3, 1, 0, 0.5f, -0.3f, -0.3f, 0.3f, -0.3f, 0, 0.4f, -3, -1, 3, -1, 0, -0.5f};
const uint16_t kStackIndices[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
constexpr int kLow = 2, kHigh = 14;

// A triangle in the bottom-left corner that covers the first two pixels of
// the bottom row, and the colour of the texture each of the two shows.
const float kCorner[6] = {-1, -1, -0.5f, -1, -1, -0.5f};
constexpr uint8_t kFirstTexel[4] = {255, 204, 0, 255};
constexpr uint8_t kSecondTexel[4] = {0, 204, 255, 255};
const float kQuad[12] = {-1, -1.25f, 0, 1, -1.25f, 0, 1, 0.75f, 0, -1, 0.75f, 0};
const float kQuadMovedUp[12] = {-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0};  // + 2 x (0, 0.125, 0)


// A square of two triangles, placed by the program below, and what the four
// extension scenarios draw with it. Each draws where only the fill is.
const float kSquare[12] = {-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1};
constexpr uint8_t kWire[4] = {255, 255, 255, 255};
constexpr uint8_t kBeyond[4] = {255, 153, 0, 255};
constexpr uint8_t kInFront[4] = {153, 0, 255, 255};
constexpr uint8_t kBehind[4] = {0, 102, 51, 255};
constexpr uint8_t kPushed[4] = {204, 204, 0, 255};
constexpr int kTimedDraws = 500;                       // the canvas, drawn over this often in the timed pass
constexpr uint32_t kDrawingTimer = 0, kEmptyTimer = 1;  // GPU timer slots
constexpr int kDepthColumn = 9, kDepthRow = 4;  // the four depth blocks are 2 x 2, stacked upwards from here

struct Frame {
    float color[4];
};
struct Placed {
    float color[4];
    float place[4];  // centre x, centre y, half size, clip-space z
};

Placed placed(const uint8_t* rgba, float x, float y, float halfSize, float z) {
    return {{rgba[0] / 255.0f, rgba[1] / 255.0f, rgba[2] / 255.0f, rgba[3] / 255.0f}, {x, y, halfSize, z}};
}
// The square as a 2 x 2 block of the two depth columns, `row` rows above kDepthRow.
Placed depthBlock(const uint8_t* rgba, int row, float z) {
    const float pixel = 2.0f / kCanvas;
    return placed(rgba, -1 + (kDepthColumn + 1) * pixel, -1 + (kDepthRow + row + 1) * pixel, pixel, z);
}
struct Sim {
    float delta[4];
};

// What a scenario found, once its readback has been delivered.
struct Verdict {
    explicit Verdict(const char* name) : what(name) {}
    const char* what;
    bool known = false, pass = false;
    std::string text;
};

struct App {
    glcb::Device dev;
    flecs::world world;
    int frames = 0;
    int timedAt = 0;             // the frame the drawing pass first had a GPU time
    double quickestEmptyMs = 0;  // the shortest GPU time the empty pass has had: one slow sample says little
    double startMs = 0;          // the page's clock when the main loop was set up
    // What the CPU folds of the floats the device sums: their sum, and their dot
    // product with every product rounded to a float, or fused into its addition.
    float sumOnCpu = 0, dotOnCpu = 0, dotFusedOnCpu = 0;
    Verdict capabilities{"capabilities"}, pixel{"centre pixel"}, indexed{"indexed draw"}, multi{"multi-draw"},
        textured{"textures"}, wire{"wireframe"}, clip{"clip control"}, clamp{"depth clamp"}, bias{"depth bias clamp"},
        feedback{"feedback buffer"}, compute{"compute dispatch"}, grid{"dispatch over textures"},
        reduce{"sum on the device"}, timer{"GPU timer"};
    std::array<Verdict*, 14> verdicts() {
        return {{&capabilities, &pixel, &indexed, &multi, &textured, &wire, &clip, &clamp, &bias, &feedback, &compute,
                 &grid, &reduce, &timer}};
    }
};

template <class T>
std::string list(const T* values, size_t n) {
    std::string out;
    for (size_t i = 0; i < n; ++i) {
        std::string v = std::to_string(values[i]);
        if (v.find('.') != std::string::npos) {  // 1.250000 -> 1.25, 1.000000 -> 1.0
            v.erase(v.find_last_not_of('0') + 1);
            if (v.back() == '.') v += '0';
        }
        out += (i ? "," : "") + v;
    }
    return out;
}

// Two RGBA8 pixels, equal to within one step per channel.
bool near(const uint8_t* got, const uint8_t* want) {
    for (int i = 0; i < 4; ++i)
        if (std::abs(int(got[i]) - int(want[i])) > 1) return false;
    return true;
}

// Scenario: the device turns on the extensions the browser has
//   Given a WebGL2 context on which nothing has enabled an extension
//   And the extensions that context lists as supported
//   When a device is created
//   Then each optional capability is on exactly when its extension is listed
//   And at least one of the nine is listed, so something was compared
void checkCapabilities(App& app) {
    struct Row {
        const char* name;
        bool glcb::Caps::*capability;
    };
    const Row rows[] = {
        {"WEBGL_multi_draw", &glcb::Caps::multiDraw},
        {"EXT_clip_control", &glcb::Caps::clipControl},
        {"EXT_polygon_offset_clamp", &glcb::Caps::polygonOffsetClamp},
        {"WEBGL_polygon_mode", &glcb::Caps::polygonMode},
        {"EXT_depth_clamp", &glcb::Caps::depthClamp},
        {"EXT_disjoint_timer_query_webgl2", &glcb::Caps::timerQuery},
        {"EXT_color_buffer_float", &glcb::Caps::colorBufferFloat},
        {"EXT_float_blend", &glcb::Caps::floatBlend},
        {"OES_texture_float_linear", &glcb::Caps::textureFloatLinear},
    };

    // Given: the browser's own list, names separated by spaces
    char* list = emscripten_webgl_get_supported_extensions();
    const std::string supported = std::string(" ") + (list ? list : "") + " ";
    std::free(list);

    // Then
    int listed = 0;
    std::string wrong;
    for (const Row& row : rows) {
        const bool has = supported.find(std::string(" ") + row.name + " ") != std::string::npos;
        listed += has;
        if (app.dev.caps().*row.capability == has) continue;
        wrong += std::string(wrong.empty() ? "" : ", ") + row.name +
                 (has ? " is listed but its capability is off" : " is not listed but its capability is on");
    }
    app.capabilities.known = true;
    app.capabilities.pass = wrong.empty() && listed > 0;
    if (!wrong.empty()) app.capabilities.text = wrong;
    else if (listed == 0) app.capabilities.text = "the browser lists none of the 9 optional extensions, nothing compared";
    else app.capabilities.text = std::to_string(listed) + " of 9 optional extensions listed, each capability agrees";
}

// Scenario: a triangle drawn through the Flecs module is read back
//   Given a device on the WebGL2 context of the page's canvas
//   And a system that draws a triangle over the whole canvas in one colour
//     and asks for the centre pixel
//   When the world progresses until the readback is delivered
//   Then the pixel has that colour
void checkPixel(App& app) {
    const glcb::Readback r = app.dev.readback(kPixelSlot);
    if (r.sequence == 0) return;

    // Then
    const bool same = r.size == sizeof kColour && near(r.data, kColour);
    app.pixel.known = true;
    app.pixel.pass = same;
    app.pixel.text = "frame " + std::to_string(app.frames) + ": centre pixel " + list(r.data, r.size) +
                     (same ? "" : ", expected " + list(kColour, sizeof kColour));
}

// Scenario: an indexed draw starts at the index it was given
//   Given a device on the WebGL2 context of the page's canvas
//   And 16-bit indices for two wedges, the left one first
//   And a system that, over the first scenario's fill, draws three indices
//     from index 3 in a second colour and asks for the middle row
//   When the world progresses until the readback is delivered
//   Then the right wedge has the second colour
//   And the left wedge was not drawn: the fill shows there
void checkIndexed(App& app) {
    const glcb::Readback r = app.dev.readback(kRowSlot);
    if (r.sequence == 0) return;

    // Then
    const bool whole = r.size == uint32_t(kCanvas) * 4;
    const bool same = whole && near(r.data + kRight * 4, kOverlay) && near(r.data + kLeft * 4, kColour);
    app.indexed.known = true;
    app.indexed.pass = same;
    app.indexed.text = "frame " + std::to_string(app.frames) + ": indexed draw from index 3 ";
    if (same) app.indexed.text += "coloured the right wedge only";
    else if (!whole) app.indexed.text += "read " + std::to_string(r.size) + " bytes back, expected 64";
    else
        app.indexed.text += "left " + list(r.data + kLeft * 4, 4) + " and right " + list(r.data + kRight * 4, 4) +
                            ", expected left " + list(kColour, 4) + " and right " + list(kOverlay, 4);
}

// Scenario: one multi-draw draws the ranges it was given and nothing between them
//   Given a device on the WebGL2 context of the page's canvas
//   And 16-bit indices for three triangles: a wedge from the top edge, one
//     over the centre, a wedge from the bottom edge
//   And a system that, over the fill, draws the first and the third in a third
//     colour with one multiDrawIndexed and asks for the middle column
//   When the world progresses until the readback is delivered
//   Then the column has the third colour inside both wedges
//   And the centre still shows the fill: the triangle between them was skipped
void checkMulti(App& app) {
    const glcb::Readback r = app.dev.readback(kColumnSlot);
    if (r.sequence == 0) return;

    // Then
    const bool whole = r.size == uint32_t(kCanvas) * 4;
    const uint8_t* low = r.data + kLow * 4;
    const uint8_t* centre = r.data + (kCanvas / 2) * 4;
    const uint8_t* high = r.data + kHigh * 4;
    const bool same = whole && near(low, kStripes) && near(high, kStripes) && near(centre, kColour);
    app.multi.known = true;
    app.multi.pass = same;
    app.multi.text = "frame " + std::to_string(app.frames) + ": multi-draw of ranges 0 and 6 " +
                     (app.dev.caps().multiDraw ? "(WEBGL_multi_draw) " : "(no WEBGL_multi_draw: one draw each) ");
    if (same) app.multi.text += "coloured both wedges and left the centre";
    else if (!whole) app.multi.text += "read " + std::to_string(r.size) + " bytes back, expected 64";
    else
        app.multi.text += "bottom " + list(low, 4) + ", centre " + list(centre, 4) + ", top " + list(high, 4) +
                          ", expected " + list(kStripes, 4) + " at both ends and " + list(kColour, 4) + " between";
}

// Scenario: a draw samples the textures bound to its units
//   Given a device on the WebGL2 context of the page's canvas
//   And a texture that is complete on its own and one that is only complete
//     through a sampler object, each of one colour
//   And a program that shows unit 1 in the first pixel column and unit 2 in
//     the others
//   And a system that binds the first texture to unit 1, the second and the
//     sampler to unit 2, draws a triangle into the bottom-left corner and
//     asks for the first two pixels of the bottom row
//   When the world progresses until the readback is delivered
//   Then the first pixel has the first texture's colour
//   And the second pixel has the second texture's colour
void checkTextured(App& app) {
    const glcb::Readback r = app.dev.readback(kCornerSlot);
    if (r.sequence == 0) return;

    // Then
    const bool whole = r.size == 8;
    const bool same = whole && near(r.data, kFirstTexel) && near(r.data + 4, kSecondTexel);
    app.textured.known = true;
    app.textured.pass = same;
    app.textured.text = "frame " + std::to_string(app.frames) + ": textures on units 1 and 2 ";
    if (same) app.textured.text += "each coloured their pixel";
    else if (!whole) app.textured.text += "read " + std::to_string(r.size) + " bytes back, expected 8";
    else
        app.textured.text += "gave " + list(r.data, 4) + " and " + list(r.data + 4, 4) + ", expected " +
                             list(kFirstTexel, 4) + " and " + list(kSecondTexel, 4);
}

// Scenario: a wireframe pipeline draws edges only
//   Given a device on the WebGL2 context of the page's canvas
//   And a system that, over the fill, draws a square of two triangles in
//     white with a wireframe pipeline, its edges through pixel centres, and
//     asks for a block that holds a pixel on an edge and one inside a triangle
//   When the world progresses until the readback is delivered
//   Then the pixel on the edge is white
//   And with polygon mode the pixel inside still shows the fill
//   But without it the pipeline fills, and that pixel is white too
void checkWire(App& app) {
    const glcb::Readback r = app.dev.readback(kWireSlot);
    if (r.sequence == 0) return;

    // Then
    const bool lines = app.dev.caps().polygonMode;
    const bool whole = r.size == 2 * 3 * 4;
    const uint8_t* edge = r.data;            // (4, 5): on the bottom edge
    const uint8_t* inside = r.data + 5 * 4;  // (5, 7): inside the lower-right triangle
    const uint8_t* expected = lines ? kColour : kWire;
    const bool same = whole && near(edge, kWire) && near(inside, expected);
    app.wire.known = true;
    app.wire.pass = same;
    app.wire.text = "frame " + std::to_string(app.frames) + ": wireframe pipeline " +
                    (lines ? "(WEBGL_polygon_mode) " : "(no WEBGL_polygon_mode: filled) ");
    if (same) app.wire.text += lines ? "drew the edges and left the inside" : "filled the square";
    else if (!whole) app.wire.text += "read " + std::to_string(r.size) + " bytes back, expected 24";
    else
        app.wire.text += "gave edge " + list(edge, 4) + " and inside " + list(inside, 4) + ", expected " +
                         list(kWire, 4) + " and " + list(expected, 4);
}

void decide(Verdict& v, int frames, const std::string& what, const uint8_t* got, const uint8_t* expected,
            const std::string& meaning) {
    v.known = true;
    v.pass = near(got, expected);
    v.text = "frame " + std::to_string(frames) + ": " + what + " ";
    v.text += v.pass ? meaning : "gave " + list(got, 4) + ", expected " + list(expected, 4);
}

// Three scenarios, read back together as one column.
//
// Scenario: zero-to-one depth moves the near plane to z = 0
//   Given a device that was asked for zero-to-one depth at start-up
//   And a system that draws a block at z = -0.5 over the fill
//   When the world progresses until the readback is delivered
//   Then with clip control the block is clipped: the fill shows
//   But without it the request was refused and the block is drawn
//
// Scenario: depth clamp draws what lies beyond the far plane
//   Given a system that draws a block at z = 2 with a depth-clamp pipeline
//   When the world progresses until the readback is delivered
//   Then with depth clamp the block is drawn
//   But without it the block is clipped: the fill shows
//
// Scenario: a depth bias stops at its clamp
//   Given a system that draws two blocks at z = 0.5 into the depth buffer
//   And over the lower one a block at z = 0.3 that passes only where it is
//     farther, with a huge bias away from the viewer clamped to 0.05
//   And over the upper one the same with no clamp
//   When the world progresses until the readback is delivered
//   Then the upper one is covered: the bias carried the block past it
//   And with the clamped depth bias the lower one still shows
//   But without it the clamp is ignored and the lower one is covered too
void checkDepth(App& app) {
    const glcb::Readback r = app.dev.readback(kDepthSlot);
    if (r.sequence == 0) return;
    const glcb::Caps& caps = app.dev.caps();
    if (r.size != 8 * 4) {
        for (Verdict* v : {&app.clip, &app.clamp, &app.bias}) {
            v->known = true;
            v->text = std::string(v->what) + ": read " + std::to_string(r.size) + " bytes back, expected 32";
        }
        return;
    }

    // Then
    decide(app.clip, app.frames, caps.clipControl ? "zero-to-one depth (EXT_clip_control)" : "no EXT_clip_control:",
           r.data, caps.clipControl ? kColour : kInFront,
           caps.clipControl ? "clipped the block at z = -0.5" : "the block at z = -0.5 was drawn");
    decide(app.clamp, app.frames, caps.depthClamp ? "depth clamp (EXT_depth_clamp)" : "no EXT_depth_clamp:",
           r.data + 2 * 4, caps.depthClamp ? kBeyond : kColour,
           caps.depthClamp ? "drew the block at z = 2" : "the block at z = 2 was clipped");
    const uint8_t* held = caps.polygonOffsetClamp ? kBehind : kPushed;
    decide(app.bias, app.frames,
           caps.polygonOffsetClamp ? "depth bias (EXT_polygon_offset_clamp)" : "no EXT_polygon_offset_clamp:",
           r.data + 4 * 4, held, caps.polygonOffsetClamp ? "stopped at its clamp" : "the bias ran unclamped");
    if (app.bias.pass && !near(r.data + 6 * 4, kPushed)) {
        app.bias.pass = false;
        app.bias.text = "frame " + std::to_string(app.frames) + ": depth bias without a clamp gave " +
                        list(r.data + 6 * 4, 4) + ", expected " + list(kPushed, 4);
    }
}

// Scenario: what a chain captured is read back from the GPU
//   Given a device on the WebGL2 context of the page's canvas
//   And a system that uploads a quad into buffer A, runs a two-stage chain
//     from A into buffer B by transform feedback and asks for B's bytes
//   When the world progresses until the readback is delivered
//   Then B holds the quad moved by twice the chain's delta
void checkFeedback(App& app) {
    const glcb::Readback r = app.dev.readback(kFeedbackSlot);
    if (r.sequence == 0) return;

    // Then
    float got[12] = {};
    bool same = r.size == sizeof got;
    if (same) std::memcpy(got, r.data, sizeof got);
    for (size_t i = 0; same && i < 12; ++i) same = std::fabs(got[i] - kQuadMovedUp[i]) <= 1e-6f;
    app.feedback.known = true;
    app.feedback.pass = same;
    app.feedback.text = "frame " + std::to_string(app.frames) + ": feedback buffer ";
    if (same) app.feedback.text += "holds the quad moved up by 0.25";
    else if (r.size != sizeof got) app.feedback.text += "came back as " + std::to_string(r.size) + " bytes, expected 48";
    else app.feedback.text += "is " + list(got, 12) + ", expected " + list(kQuadMovedUp, 12);
}

// Scenario: two dispatches ping-pong an array and a third gathers it back to front
//   Given a device on the WebGL2 context of the page's canvas
//   And a kernel that turns x into x * k + gid, an array holding i + 1 in
//     element i, a second array, and a bind group each way
//   And a kernel that gathers x and writes element size - 1 - gid of it, with
//     a bind group that gathers the first array into a third
//   And a system that dispatches 65536 elements through the gather, there
//     with k = 2, back with k = 0.5 and through the gather again, and asks for
//     the third array's bytes
//   When the world progresses until the readback is delivered
//   Then element i of the third array holds 2.5 * (65535 - i) + 1, exactly:
//     the first array was copied into its texture again after the dispatch
//     that captured into it, and every row of the texture was found
void checkCompute(App& app) {
    const glcb::Readback r = app.dev.readback(kComputeSlot);
    if (r.sequence == 0) return;

    // Then
    std::vector<float> got(kElements);
    const bool whole = r.size == kElements * sizeof(float);
    uint32_t wrong = whole ? 0 : kElements, firstWrong = 0;
    if (whole) std::memcpy(got.data(), r.data, r.size);
    for (uint32_t i = kElements; whole && i-- > 0;) {
        if (got[i] == 2.5f * float(kElements - 1 - i) + 1.0f) continue;
        ++wrong;
        firstWrong = i;
    }
    app.compute.known = true;
    app.compute.pass = wrong == 0;
    app.compute.text = "frame " + std::to_string(app.frames) + ": four dispatches over " + std::to_string(kElements);
    if (wrong == 0) app.compute.text += " elements grew every one there and back and gathered them back to front";
    else if (!whole) app.compute.text += " elements came back as " + std::to_string(r.size) + " bytes";
    else
        app.compute.text += " elements left " + std::to_string(wrong) + " wrong, the first at " + std::to_string(firstWrong) +
                            ": " + std::to_string(got[firstWrong]);
}

// Scenario: a million elements ping-pong between float textures and are gathered back to front
//   Given a device on the WebGL2 context of the page's canvas
//   And the kernel that turns x into x * k + gid, planned over textures, an
//     array in a float texture holding i + 1 in element i, a second one, and
//     a bind group each way
//   And the kernel that gathers x back to front, planned over textures, with
//     a bind group that gathers the first array into a third texture
//   And a kernel planned over buffers that gathers the third texture into a
//     buffer, element for element
//   And the kernel that doubles x on an even step and halves it on an odd
//     one, adding the step number, planned over textures, with a bind group
//     each way between the same two arrays
//   And a system that dispatches 1048576 elements there with k = 2, back with
//     k = 0.5, repeats four steps of the third kernel there and back as one
//     command, then dispatches through the gather and into the buffer, and
//     asks for its bytes
//   When the world progresses until the readback is delivered
//   Then element i of the buffer holds 2.5 * (1048575 - i) + 6, exactly:
//     the four steps took x through 2 x, x + 1 and 2 x + 4 to x + 5, each
//     seeing its own number,
//     every texel of 256 rows was drawn once per dispatch, each dispatch
//     sampled what the one before it drew, and the raster passes in between
//     left the draws alone
//   But in a browser without EXT_color_buffer_float the program is refused
//     when its pipeline is asked for, with the extension named as the reason
void checkGrid(App& app) {
    const glcb::Readback r = app.dev.readback(kGridSlot);
    if (r.sequence == 0) return;

    // Then
    const bool whole = r.size == kGridElements * sizeof(float);
    uint32_t wrong = whole ? 0 : kGridElements, firstWrong = 0;
    float found = 0;
    for (uint32_t i = kGridElements; whole && i-- > 0;) {
        float got = 0;
        std::memcpy(&got, r.data + size_t(i) * sizeof got, sizeof got);
        if (got == 2.5f * float(kGridElements - 1 - i) + 6.0f) continue;
        ++wrong;
        firstWrong = i;
        found = got;
    }
    app.grid.known = true;
    app.grid.pass = wrong == 0;
    app.grid.text = "frame " + std::to_string(app.frames) + ": three dispatches and four repeated steps over " + std::to_string(kGridElements);
    if (wrong == 0)
        app.grid.text += " elements in float textures grew every one there and back, stepped them four times and gathered them back to front";
    else if (!whole) app.grid.text += " elements in float textures came back as " + std::to_string(r.size) + " bytes";
    else
        app.grid.text += " elements in float textures left " + std::to_string(wrong) + " wrong, the first at " +
                         std::to_string(firstWrong) + ": " + std::to_string(found);
}

// Floats in no pattern, of both signs and many magnitudes: a sum of them
// depends on the order they are added in.
std::vector<float> floatsInNoPattern(uint32_t n, uint32_t seed) {
    std::vector<float> x(n);
    uint32_t s = seed;
    for (uint32_t i = 0; i < n; ++i) {
        s ^= s << 13, s ^= s >> 17, s ^= s << 5;
        const float unit = float(s >> 8) / 16777216.0f - 0.5f;  // in [-0.5, 0.5)
        x[i] = unit * float(1u << (s % 20));
    }
    return x;
}

// The dot product as glcb::reduce folds it, with every product rounded to a
// float before it is added.
float dotFolded(const std::vector<float>& a, const std::vector<float>& b, uint32_t window, uint32_t maxSide) {
    const auto rounded = [&](uint32_t i) {
        const volatile float product = a[i] * b[i];  // rounded here, not carried into the addition
        return float(product);
    };
    return glcb::reduce::folded<float>(uint32_t(a.size()), window, rounded, maxSide);
}

// The same fold with no product rounded before it is added: what a driver
// computes that turns the first stage's multiply and add into one fused
// operation, which GLSL ES 3.0 has no way to forbid.
float dotFoldedFused(const std::vector<float>& a, const std::vector<float>& b, uint32_t window, uint32_t maxSide) {
    return glcb::reduce::foldedBy<float>(uint32_t(a.size()), window, maxSide,
                                         [&](float sum, uint32_t i) { return std::fmaf(a[i], b[i], sum); });
}

std::string bitsOf(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof bits);
    char text[16];
    std::snprintf(text, sizeof text, "0x%08x", unsigned(bits));
    return text;
}

// Scenario: a sum and a dot product folded on the device have the bits the CPU folds
//   Given a device on the WebGL2 context of the page's canvas
//   And two arrays of 1048576 floats in no pattern, in float textures
//   And a reduction of the first and one whose term is the product of the
//     two, both with a window of 64: four stages each
//   And a kernel planned over buffers that gathers the two results, an
//     element each, into one element of a buffer
//   And a system that records both reductions and that kernel, and asks for
//     the buffer's bytes
//   When the world progresses until the readback is delivered
//   Then the sum has the bits of the CPU's fold of the same floats: the same
//     terms were added in the same order
//   And the dot product has the bits of the CPU's fold of the products, each
//     rounded to a float before it is added, or those of the fold in which
//     every product of the first stage is fused into its addition, which a
//     driver is free to do; the title says which
//   But in a browser without EXT_color_buffer_float the reduction is refused
//     when it is asked for, with the extension named as the reason
void checkReduce(App& app) {
    const glcb::Readback r = app.dev.readback(kReduceSlot);
    if (r.sequence == 0) return;

    // Then
    float got[2] = {};
    const bool whole = r.size == sizeof got;
    if (whole) std::memcpy(got, r.data, sizeof got);
    const auto same = [](float x, float y) { return std::memcmp(&x, &y, sizeof x) == 0; };
    const bool sum = whole && same(got[0], app.sumOnCpu);
    const bool rounded = whole && same(got[1], app.dotOnCpu), fused = whole && same(got[1], app.dotFusedOnCpu);
    app.reduce.known = true;
    app.reduce.pass = sum && (rounded || fused);
    app.reduce.text = "frame " + std::to_string(app.frames) + ": a sum and a dot product of " +
                      std::to_string(kReduceElements) + " floats, folded " + std::to_string(kReduceWindow) +
                      " at a time on the device, ";
    if (!whole) {
        app.reduce.text += "came back as " + std::to_string(r.size) + " bytes";
        return;
    }
    if (app.reduce.pass) {
        app.reduce.text += "have the bits the CPU folds: " + bitsOf(got[0]) + " and " + bitsOf(got[1]) + ", with ";
        app.reduce.text += rounded && fused ? "the products rounded or fused alike"
                           : rounded        ? "every product rounded before it is added"
                                            : "every product fused into its addition";
        return;
    }
    app.reduce.text += "differ from the CPU's:";
    if (!sum) app.reduce.text += " the sum is " + bitsOf(got[0]) + ", folded on the CPU " + bitsOf(app.sumOnCpu) + ";";
    if (!rounded && !fused)
        app.reduce.text += " the dot product is " + bitsOf(got[1]) + ", folded on the CPU " + bitsOf(app.dotOnCpu) +
                           " with the products rounded and " + bitsOf(app.dotFusedOnCpu) + " with them fused";
}

// Scenario: a timed pass reports how long the GPU took
//   Given a device on the WebGL2 context of the page's canvas
//   And a pass on timer slot 0 in which a system draws over the whole canvas
//     500 times, and a pass on timer slot 1 that no system records into
//   When the world progresses until the first has a time, and four frames more
//   Then with timer queries the pass that draws took at least ten times as
//     long as the quickest empty pass
//   And no more than has passed on the page's clock since the first frame
//   But without them no time is ever reported
void checkTimer(App& app) {
    const double drawing = app.dev.gpuMs(kDrawingTimer), empty = app.dev.gpuMs(kEmptyTimer);
    if (!app.dev.caps().timerQuery) {
        app.timer.known = true;
        app.timer.pass = drawing == 0.0 && empty == 0.0;
        app.timer.text = std::string("no EXT_disjoint_timer_query_webgl2: ") +
                         (app.timer.pass ? "no GPU time reported" : "a GPU time was reported all the same");
        return;
    }
    if (empty > 0.0 && (app.quickestEmptyMs == 0.0 || empty < app.quickestEmptyMs)) app.quickestEmptyMs = empty;
    if (drawing == 0.0) return;
    if (!app.timedAt) app.timedAt = app.frames;
    if (app.frames < app.timedAt + 4) return;  // the empty pass's results from those frames arrive too

    // Then
    const double passed = emscripten_get_now() - app.startMs;
    app.timer.known = true;
    const bool longer = drawing > 10 * app.quickestEmptyMs;
    app.timer.pass = longer && drawing <= passed;
    app.timer.text = "frame " + std::to_string(app.timedAt) + ": the pass that draws took " + std::to_string(drawing) +
                     " ms of GPU time, an empty pass " + std::to_string(app.quickestEmptyMs) + " ms";
    if (!longer) app.timer.text += ", expected the first to take ten times as long";
    if (drawing > passed) app.timer.text += ", but only " + std::to_string(passed) + " ms have passed";
}

void frame(void* arg) {
    App& app = *static_cast<App*>(arg);

    // When
    app.world.progress();
    ++app.frames;
    if (!app.pixel.known) checkPixel(app);
    if (!app.indexed.known) checkIndexed(app);
    if (!app.multi.known) checkMulti(app);
    if (!app.textured.known) checkTextured(app);
    if (!app.wire.known) checkWire(app);
    if (!app.clip.known) checkDepth(app);
    if (!app.feedback.known) checkFeedback(app);
    if (!app.compute.known) checkCompute(app);
    if (!app.grid.known) checkGrid(app);
    if (!app.reduce.known) checkReduce(app);
    if (!app.timer.known) checkTimer(app);
    bool allKnown = true;
    for (const Verdict* v : app.verdicts()) allKnown = allKnown && v->known;
    if (!allKnown && app.frames < kMaxFrames) return;

    // Then: every scenario passed, and none of it raised a GL error
    const GLenum error = glGetError();
    bool pass = error == GL_NO_ERROR;
    std::string parts;
    for (Verdict* v : app.verdicts()) {
        if (!v->known) v->text = std::string(v->what) + ": nothing after " + std::to_string(kMaxFrames) + " frames";
        pass = pass && v->pass;
        parts += v->text + " | ";
    }
    const std::string title = std::string(pass ? "PASS" : "FAIL") + " | " + parts +
                              (error == GL_NO_ERROR ? "0 GL errors" : "GL error " + std::to_string(error));
    emscripten_set_window_title(title.c_str());
    emscripten_cancel_main_loop();
}

GLuint makeBuffer(const void* data, GLsizeiptr bytes, GLenum usage) {
    GLuint b = 0;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, bytes, data, usage);
    glBindBuffer(GL_ARRAY_BUFFER, 0);  // WebGL: a feedback target may not stay bound anywhere else
    return b;
}

// A vertex array whose attribute 0 reads `components` floats per vertex from `buffer`.
GLuint makeVertexArray(GLuint buffer, GLint components) {
    GLuint vao = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, buffer);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, components, GL_FLOAT, GL_FALSE, 0, nullptr);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);
    return vao;
}

// A vertex array of 2D positions drawn through 16-bit indices. The index
// buffer is one from its first bind on: WebGL does not let a buffer change sides.
GLuint makeIndexedVertexArray(const float* positions, GLsizeiptr positionBytes, const uint16_t* indices,
                              GLsizeiptr indexBytes) {
    const GLuint vao = makeVertexArray(makeBuffer(positions, positionBytes, GL_STATIC_DRAW), 2);
    GLuint ibo = 0;
    glGenBuffers(1, &ibo);
    glBindVertexArray(vao);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indexBytes, indices, GL_STATIC_DRAW);
    glBindVertexArray(0);
    return vao;
}

// A `width` x 1 RGBA8 texture of one colour. `minFilter` 0 keeps the default,
// which needs mipmaps this texture does not have once it is wider than 1.
GLuint makeTexture(GLsizei width, const uint8_t* rgba, GLint minFilter) {
    std::vector<uint8_t> texels;
    for (GLsizei i = 0; i < width; ++i) texels.insert(texels.end(), rgba, rgba + 4);
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels.data());
    if (minFilter) glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, minFilter);
    glBindTexture(GL_TEXTURE_2D, 0);
    return t;
}

// The compute program: one snippet run twice, fused into one vertex shader.
glcb::ProgramDesc moveTwice() {
    static const glcb::shader::Snippet move{"move", "s.pos += sim.delta.xyz;"};
    glcb::shader::Chain chain;
    chain.state = {{"vec3", "pos"}};
    chain.stages = {&move, &move};
    chain.uniforms = "uniform Sim { vec4 delta; } sim;";
    glcb::ProgramDesc desc = glcb::feedbackProgram(chain);
    desc.blocks = {{"Sim", 1}};
    return desc;
}

glcb::ProgramDesc flatColour() {
    glcb::ProgramDesc desc;
    desc.vertex =
        "#version 300 es\n"
        "layout(location = 0) in vec2 a_pos;\n"
        "void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }\n";
    desc.fragment =
        "#version 300 es\n"
        "precision highp float;\n"
        "uniform Frame { vec4 color; };\n"
        "out vec4 o;\n"
        "void main() { o = color; }\n";
    desc.blocks = {{"Frame", 0}};
    return desc;
}

// One colour, on geometry scaled and moved in the plane and put at one depth.
glcb::ProgramDesc placedColour() {
    glcb::ProgramDesc desc;
    desc.vertex =
        "#version 300 es\n"
        "layout(location = 0) in vec2 a_pos;\n"
        "uniform Placed { vec4 color; vec4 place; };\n"
        "void main() { gl_Position = vec4(a_pos * place.z + place.xy, place.w, 1.0); }\n";
    desc.fragment =
        "#version 300 es\n"
        "precision highp float;\n"
        "uniform Placed { vec4 color; vec4 place; };\n"
        "out vec4 o;\n"
        "void main() { o = color; }\n";
    desc.blocks = {{"Placed", 0}};
    return desc;
}

// Shows unit 1 in the first pixel column and unit 2 in the others.
glcb::ProgramDesc twoTextures() {
    glcb::ProgramDesc desc;
    desc.vertex = flatColour().vertex;
    desc.fragment =
        "#version 300 es\n"
        "precision highp float;\n"
        "uniform sampler2D u_first;\n"
        "uniform sampler2D u_others;\n"
        "out vec4 o;\n"
        "void main() { o = gl_FragCoord.x < 1.0 ? texture(u_first, vec2(0.5)) : texture(u_others, vec2(0.5)); }\n";
    desc.samplers = {{"u_first", 1}, {"u_others", 2}};
    return desc;
}

}  // namespace

int main() {
    // Given: the context
    EmscriptenWebGLContextAttributes attributes;
    emscripten_webgl_init_context_attributes(&attributes);
    attributes.majorVersion = 2;
    attributes.antialias = false;
    attributes.enableExtensionsByDefault = false;  // as on a plain WebGL page: off until asked for
    const EMSCRIPTEN_WEBGL_CONTEXT_HANDLE context = emscripten_webgl_create_context("#canvas", &attributes);
    if (context <= 0 || emscripten_webgl_make_context_current(context) != EMSCRIPTEN_RESULT_SUCCESS) {
        emscripten_set_window_title("FAIL | no WebGL2 context");
        return 1;
    }

    const float triangle[] = {-1, -1, 3, -1, -1, 3};  // covers the canvas
    const GLuint coversCanvas = makeVertexArray(makeBuffer(triangle, sizeof triangle, GL_STATIC_DRAW), 2);
    const GLuint wedges = makeIndexedVertexArray(kWedges, sizeof kWedges, kWedgeIndices, sizeof kWedgeIndices);
    const GLuint stack = makeIndexedVertexArray(kStack, sizeof kStack, kStackIndices, sizeof kStackIndices);
    const GLuint a = makeBuffer(nullptr, sizeof kQuad, GL_DYNAMIC_DRAW);
    const GLuint b = makeBuffer(nullptr, sizeof kQuad, GL_DYNAMIC_COPY);
    const GLuint readsA = makeVertexArray(a, 3);
    const GLuint square = makeVertexArray(makeBuffer(kSquare, sizeof kSquare, GL_STATIC_DRAW), 2);
    const GLuint corner = makeVertexArray(makeBuffer(kCorner, sizeof kCorner, GL_STATIC_DRAW), 2);
    const GLuint firstTexture = makeTexture(1, kFirstTexel, GL_NEAREST);
    const GLuint secondTexture = makeTexture(2, kSecondTexel, 0);
    GLuint nearest = 0;
    glGenSamplers(1, &nearest);
    glSamplerParameteri(nearest, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glSamplerParameteri(nearest, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    // Given: the device and its pipelines. Never destroyed: the main loop
    // below does not return to this frame.
    App& app = *new App;
    std::string error;
    glcb::Pipeline fill;
    fill.program = app.dev.program(flatColour(), &error);
    glcb::Pipeline integrate;
    integrate.program = app.dev.program(moveTwice(), &error);
    integrate.topology = GL_POINTS;
    integrate.depthTest = false;
    glcb::Pipeline textured;
    textured.program = app.dev.program(twoTextures(), &error);
    textured.depthTest = false;  // drawn over the fill, at the same depth
    glcb::Pipeline flat;
    flat.program = app.dev.program(placedColour(), &error);
    flat.depthTest = false;
    if (!fill.program || !integrate.program || !textured.program || !flat.program) {
        emscripten_set_window_title(("FAIL | program: " + error).c_str());
        return 1;
    }
    const glcb::PipelineId pFill = app.dev.createPipeline(fill);
    glcb::Pipeline overlay = fill;
    overlay.depthTest = false;  // drawn over the fill, at the same depth
    const glcb::PipelineId pOverlay = app.dev.createPipeline(overlay);
    const glcb::PipelineId pIntegrate = app.dev.createPipeline(integrate);
    const glcb::PipelineId pTextured = app.dev.createPipeline(textured);
    const glcb::PipelineId pFlat = app.dev.createPipeline(flat);
    glcb::Pipeline wire = flat;
    wire.wireframe = true;
    const glcb::PipelineId pWire = app.dev.createPipeline(wire);
    glcb::Pipeline clamped = flat;
    clamped.depthClamp = true;
    const glcb::PipelineId pClamped = app.dev.createPipeline(clamped);
    glcb::Pipeline behind = flat;
    behind.depthTest = true;
    behind.depthFunc = GL_ALWAYS;
    const glcb::PipelineId pBehind = app.dev.createPipeline(behind);
    glcb::Pipeline pushed = behind;
    pushed.depthFunc = GL_GREATER;
    pushed.depthBias = {{0.0f, 1e8f, 0.05f}};
    const glcb::PipelineId pPushed = app.dev.createPipeline(pushed);
    pushed.depthBias[2] = 0.0f;
    const glcb::PipelineId pPushedFreely = app.dev.createPipeline(pushed);
    checkCapabilities(app);

    // Given: zero-to-one depth for the whole run, where the browser has it.
    // Every other scenario draws at z = 0, which is then on the near plane and
    // still inside the volume.
    app.dev.setDepthZeroToOne(true);

    app.world.import <glcb::Module>();
    app.world.set<glcb::Gfx>({&app.dev});
    glcb::Pass sim;
    sim.desc.raster = false;
    sim.order = 0;
    glcb::Pass timed;
    timed.desc.width = timed.desc.height = kCanvas;
    timed.desc.timer = int32_t(kDrawingTimer);
    timed.order = 1;
    glcb::Pass idle;
    idle.desc.raster = false;
    idle.desc.timer = int32_t(kEmptyTimer);
    idle.order = 2;
    glcb::Pass main;
    main.desc.width = main.desc.height = kCanvas;
    main.order = 3;  // clears what the timed pass drew
    const flecs::entity simPass = app.world.entity("SimPass").set<glcb::Pass>(sim);
    const flecs::entity timedPass = app.world.entity("TimedPass").set<glcb::Pass>(timed);
    app.world.entity("IdlePass").set<glcb::Pass>(idle);
    const flecs::entity mainPass = app.world.entity("MainPass").set<glcb::Pass>(main);

    // Given: the system of the pixel scenario
    app.world.system("Draw").kind(flecs::OnStore).run([=](flecs::iter& it) {
        glcb::CommandBuffer& cb = glcb::stream(it, mainPass);
        cb.setPipeline(pFill);
        cb.setUniforms(0, Frame{{1.0f, 0.2f, 0.6f, 1.0f}});
        cb.setVertexArray(coversCanvas);
        cb.draw(3);
        cb.readPixels(kPixelSlot, kCanvas / 2, kCanvas / 2, 1, 1);
    });

    // Given: the system of the indexed scenario, after the fill in the same pass
    app.world.system("DrawIndexed").kind(flecs::OnStore).run([=](flecs::iter& it) {
        glcb::CommandBuffer& cb = glcb::stream(it, mainPass);
        cb.setPipeline(pOverlay);
        cb.setUniforms(0, Frame{{0.2f, 0.6f, 1.0f, 1.0f}});
        cb.setVertexArray(wedges, GL_UNSIGNED_SHORT);
        cb.drawIndexed(3, 3);
        cb.readPixels(kRowSlot, 0, kCanvas / 2, kCanvas, 1);
    });

    // Given: the system of the multi-draw scenario, after the other two draws
    app.world.system("DrawRanges").kind(flecs::OnStore).run([=](flecs::iter& it) {
        glcb::CommandBuffer& cb = glcb::stream(it, mainPass);
        const int32_t counts[] = {3, 3};
        const uint32_t firsts[] = {0, 6};
        cb.setPipeline(pOverlay);
        cb.setUniforms(0, Frame{{0.6f, 1.0f, 0.2f, 1.0f}});
        cb.setVertexArray(stack, GL_UNSIGNED_SHORT);
        cb.multiDrawIndexed(counts, firsts, 2);
        cb.readPixels(kColumnSlot, kCanvas / 2, 0, 1, kCanvas);
    });

    // Given: the system of the texture scenario, after the other three draws
    app.world.system("DrawTextured").kind(flecs::OnStore).run([=](flecs::iter& it) {
        glcb::CommandBuffer& cb = glcb::stream(it, mainPass);
        cb.setPipeline(pTextured);
        cb.setTexture(1, GL_TEXTURE_2D, firstTexture);
        cb.setTexture(2, GL_TEXTURE_2D, secondTexture, nearest);
        cb.setVertexArray(corner);
        cb.draw(3);
        cb.readPixels(kCornerSlot, 0, 0, 2, 1);
    });

    // Given: the system of the wireframe scenario. The square's corners are the
    // centres of pixels (1, 5) and (6, 10).
    app.world.system("DrawWire").kind(flecs::OnStore).run([=](flecs::iter& it) {
        glcb::CommandBuffer& cb = glcb::stream(it, mainPass);
        cb.setPipeline(pWire);
        cb.setUniforms(0, placed(kWire, -0.5f, 0.0f, 2.5f * 2 / kCanvas, 0.0f));
        cb.setVertexArray(square);
        cb.draw(6);
        cb.readPixels(kWireSlot, 4, 5, 2, 3);
    });

    // Given: the system of the three depth scenarios, each on its own rows of
    // two columns: clip control, depth clamp, then the two halves of the bias
    app.world.system("DrawDepth").kind(flecs::OnStore).run([=](flecs::iter& it) {
        glcb::CommandBuffer& cb = glcb::stream(it, mainPass);
        cb.setVertexArray(square);
        cb.setPipeline(pFlat);
        cb.setUniforms(0, depthBlock(kInFront, 0, -0.5f));
        cb.draw(6);
        cb.setPipeline(pClamped);
        cb.setUniforms(0, depthBlock(kBeyond, 2, 2.0f));
        cb.draw(6);
        cb.setPipeline(pBehind);
        cb.setUniforms(0, depthBlock(kBehind, 4, 0.5f));
        cb.draw(6);
        cb.setUniforms(0, depthBlock(kBehind, 6, 0.5f));
        cb.draw(6);
        cb.setPipeline(pPushed);
        cb.setUniforms(0, depthBlock(kPushed, 4, 0.3f));
        cb.draw(6);
        cb.setPipeline(pPushedFreely);
        cb.setUniforms(0, depthBlock(kPushed, 6, 0.3f));
        cb.draw(6);
        cb.readPixels(kDepthSlot, kDepthColumn, kDepthRow, 1, 8);
    });

    // Given: the system of the feedback scenario
    app.world.system("Integrate").kind(flecs::OnStore).run([=](flecs::iter& it) {
        glcb::CommandBuffer& cb = glcb::stream(it, simPass);
        cb.updateBuffer(a, 0, kQuad, sizeof kQuad);
        const glcb::TfTarget out[] = {{b, 0, 0}};
        cb.beginTransformFeedback(pIntegrate, out, 1);
        cb.setUniforms(1, Sim{{0, 0.125f, 0, 0}});
        cb.setVertexArray(readsA);
        cb.draw(4);
        cb.endTransformFeedback();
        cb.readBuffer(kFeedbackSlot, b, 0, sizeof kQuad);
    });

    // Given: the pipeline, the arrays and the system of the compute scenario
    glcb::kernel::Kernel grow;
    grow.name = "grow";
    grow.in = grow.out = {{"x", {glcb::kernel::Scalar::F32, 1}}};
    grow.params = {{"k", {glcb::kernel::Scalar::F32, 1}}};
    grow.body = "s.x = s.x * P.k + float(gid);";
    std::string refused;
    const glcb::ComputePipelineId pGrow = app.dev.createComputePipeline(
        {{&grow}}, {{glcb::kernel::Home::Buffer}, {glcb::kernel::Home::Buffer}}, &refused);
    std::vector<float> start(kElements);
    for (uint32_t i = 0; i < kElements; ++i) start[i] = float(i + 1);
    const glcb::ArrayId x0 = app.dev.createArray({glcb::kernel::Scalar::F32, 1}, kElements, start.data());
    const glcb::ArrayId x1 = app.dev.createArray({glcb::kernel::Scalar::F32, 1}, kElements);
    const glcb::BindGroupId there = app.dev.createBindGroup(pGrow, {{"x", x0}}, {{"x", x1}}, &refused);
    const glcb::BindGroupId back = app.dev.createBindGroup(pGrow, {{"x", x1}}, {{"x", x0}}, &refused);
    glcb::kernel::Kernel mirror;
    mirror.name = "mirror";
    mirror.gather = {{"x", {glcb::kernel::Scalar::F32, 1}}};
    mirror.out = {{"back", {glcb::kernel::Scalar::F32, 1}}};
    mirror.body = "s.back = load_x(size_x() - 1 - gid);";
    const glcb::ComputePipelineId pMirror =
        app.dev.createComputePipeline({{&mirror}}, {{}, {glcb::kernel::Home::Buffer}}, &refused);
    const glcb::ArrayId mirrored = app.dev.createArray({glcb::kernel::Scalar::F32, 1}, kElements);
    const glcb::BindGroupId gathers = app.dev.createBindGroup(pMirror, {}, {{"back", mirrored}}, {{"x", x0}}, &refused);
    if (!there || !back || !gathers) {
        emscripten_set_window_title(("FAIL | compute: " + refused).c_str());
        return 1;
    }
    const GLuint result = app.dev.buffer(mirrored);
    // Once: the kernel changes its own input, and the scenario checks one round trip.
    const std::shared_ptr<bool> dispatched = std::make_shared<bool>(false);
    app.world.system("Grow").kind(flecs::OnStore).run([=](flecs::iter& it) {
        struct Grow {
            float k, pad[3];
        };
        if (*dispatched) return;
        *dispatched = true;
        glcb::CommandBuffer& cb = glcb::stream(it, simPass);
        // The gather runs before the array changes as well, so that its
        // texture is a stale copy by the time the last dispatch needs it.
        cb.setComputePipeline(pMirror);
        cb.setBindGroup(gathers);
        cb.dispatch(kElements, 1);
        cb.setComputePipeline(pGrow);
        cb.setBindGroup(there);
        cb.dispatch(kElements, 1, Grow{2.0f, {}});
        cb.setBindGroup(back);
        cb.dispatch(kElements, 1, Grow{0.5f, {}});
        cb.setComputePipeline(pMirror);
        cb.setBindGroup(gathers);
        cb.dispatch(kElements, 1);
        cb.readBuffer(kComputeSlot, result, 0, kElements * uint32_t(sizeof(float)));
    });

    // Given: the pipelines, the arrays and the system of the scenario over textures
    const glcb::kernel::Type f32{glcb::kernel::Scalar::F32, 1};
    // A reason is kept from the first refusal on: what is refused after it only says so.
    std::string why;
    const auto keep = [&why](std::string& reason) {
        if (why.empty()) why = reason;
        reason.clear();
    };
    const glcb::ComputePipelineId pGridGrow = app.dev.createComputePipeline({{&grow}}, {}, &refused);
    keep(refused);
    if (!app.dev.caps().colorBufferFloat) {
        app.grid.known = true;
        app.grid.pass = pGridGrow == 0 && why.find("EXT_color_buffer_float") != std::string::npos;
        app.grid.text = "no EXT_color_buffer_float: a program over float textures was " +
                        (app.grid.pass ? std::string("refused") : "not refused for it: " + why);
    } else {
        std::vector<float> first(kGridElements);
        for (uint32_t i = 0; i < kGridElements; ++i) first[i] = float(i + 1);
        const glcb::kernel::Home inTexture = glcb::kernel::Home::Texture;
        const glcb::ArrayId t0 = app.dev.createArray(f32, kGridElements, first.data(), inTexture, &refused);
        const glcb::ArrayId t1 = app.dev.createArray(f32, kGridElements, nullptr, inTexture, &refused);
        const glcb::ArrayId t2 = app.dev.createArray(f32, kGridElements, nullptr, inTexture, &refused);
        keep(refused);
        const glcb::BindGroupId gridThere = app.dev.createBindGroup(pGridGrow, {{"x", t0}}, {{"x", t1}}, &refused);
        const glcb::BindGroupId gridBack = app.dev.createBindGroup(pGridGrow, {{"x", t1}}, {{"x", t0}}, &refused);
        keep(refused);
        glcb::kernel::Kernel sway;
        sway.name = "sway";
        sway.in = sway.out = {{"x", f32}};
        sway.body = "s.x = (iter % 2 == 0 ? s.x * 2.0 : s.x * 0.5) + float(iter);";
        const glcb::ComputePipelineId pSway = app.dev.createComputePipeline({{&sway}}, {}, &refused);
        keep(refused);
        const glcb::BindGroupId swayThere = app.dev.createBindGroup(pSway, {{"x", t0}}, {{"x", t1}}, &refused);
        const glcb::BindGroupId swayBack = app.dev.createBindGroup(pSway, {{"x", t1}}, {{"x", t0}}, &refused);
        keep(refused);
        const glcb::ComputePipelineId pGridMirror = app.dev.createComputePipeline({{&mirror}}, {}, &refused);
        keep(refused);
        const glcb::BindGroupId gridGathers =
            app.dev.createBindGroup(pGridMirror, {}, {{"back", t2}}, {{"x", t0}}, &refused);
        keep(refused);
        glcb::kernel::Kernel flatten;
        flatten.name = "flatten";
        flatten.gather = {{"x", f32}};
        flatten.out = {{"copy", f32}};
        flatten.body = "s.copy = load_x(gid);";
        const glcb::ComputePipelineId pFlatten =
            app.dev.createComputePipeline({{&flatten}}, {{}, {glcb::kernel::Home::Buffer}}, &refused);
        keep(refused);
        const glcb::ArrayId flat = app.dev.createArray(f32, kGridElements);
        const glcb::BindGroupId flattens = app.dev.createBindGroup(pFlatten, {}, {{"copy", flat}}, {{"x", t2}}, &refused);
        keep(refused);
        if (!gridThere || !gridBack || !swayThere || !swayBack || !gridGathers || !flattens) {
            emscripten_set_window_title(("FAIL | dispatch over textures: " + why).c_str());
            return 1;
        }
        const GLuint flatBuffer = app.dev.buffer(flat);
        // Once, in the second frame: the passes of the first have drawn by
        // then, so the dispatches follow raster pipelines.
        const std::shared_ptr<int> turn = std::make_shared<int>(0);
        app.world.system("GrowInTextures").kind(flecs::OnStore).run([=](flecs::iter& it) {
            struct Grow {
                float k, pad[3];
            };
            if (++*turn != 2) return;
            glcb::CommandBuffer& cb = glcb::stream(it, simPass);
            cb.setComputePipeline(pGridGrow);
            cb.setBindGroup(gridThere);
            cb.dispatch(kGridElements, 1, Grow{2.0f, {}});
            cb.setBindGroup(gridBack);
            cb.dispatch(kGridElements, 1, Grow{0.5f, {}});
            cb.setComputePipeline(pSway);
            cb.repeat(4, {swayThere, swayBack}, kGridElements, 1);
            cb.setComputePipeline(pGridMirror);
            cb.setBindGroup(gridGathers);
            cb.dispatch(kGridElements, 1);
            cb.setComputePipeline(pFlatten);
            cb.setBindGroup(flattens);
            cb.dispatch(kGridElements, 1);
            cb.readBuffer(kGridSlot, flatBuffer, 0, kGridElements * uint32_t(sizeof(float)));
        });
    }

    // Given: the arrays, the reductions and the system of the scenario that sums on the device
    if (!app.dev.caps().colorBufferFloat) {
        std::string reason;
        const glcb::Reduction none = app.dev.createReduction(f32, kReduceWindow, {{"a", f32}}, "load_a(i)",
                                                             {{"a", app.dev.createArray(f32, 4)}}, &reason);
        app.reduce.known = true;
        app.reduce.pass = none.result == 0 && reason.find("EXT_color_buffer_float") != std::string::npos;
        app.reduce.text = "no EXT_color_buffer_float: a sum of floats on the device was " +
                          (app.reduce.pass ? std::string("refused") : "not refused for it: " + reason);
    } else {
        const std::vector<float> xs = floatsInNoPattern(kReduceElements, 2463534242u);
        const std::vector<float> ys = floatsInNoPattern(kReduceElements, 88172645u);
        const uint32_t maxSide = app.dev.caps().textureSize;  // the fold follows the rows of this context's textures
        app.sumOnCpu = glcb::reduce::folded<float>(kReduceElements, kReduceWindow, [&](uint32_t i) { return xs[i]; }, maxSide);
        app.dotOnCpu = dotFolded(xs, ys, kReduceWindow, maxSide);
        app.dotFusedOnCpu = dotFoldedFused(xs, ys, kReduceWindow, maxSide);
        std::string reason;
        const glcb::kernel::Home inTexture = glcb::kernel::Home::Texture;
        const glcb::ArrayId ta = app.dev.createArray(f32, kReduceElements, xs.data(), inTexture, &reason);
        const glcb::ArrayId tb = app.dev.createArray(f32, kReduceElements, ys.data(), inTexture, &reason);
        const glcb::Reduction sum =
            app.dev.createReduction(f32, kReduceWindow, {{"a", f32}}, "load_a(i)", {{"a", ta}}, &reason);
        const glcb::Reduction dot = app.dev.createReduction(f32, kReduceWindow, {{"a", f32}, {"b", f32}},
                                                            "load_a(i) * load_b(i)", {{"a", ta}, {"b", tb}}, &reason);
        glcb::kernel::Kernel scalars;
        scalars.name = "scalars";
        scalars.gather = {{"total", f32}, {"inner", f32}};
        scalars.out = {{"both", {glcb::kernel::Scalar::F32, 2}}};
        scalars.body = "s.both = vec2(load_total(0), load_inner(0));";
        const glcb::ComputePipelineId pScalars =
            app.dev.createComputePipeline({{&scalars}}, {{}, {glcb::kernel::Home::Buffer}}, &reason);
        const glcb::ArrayId both = app.dev.createArray({glcb::kernel::Scalar::F32, 2}, 1);
        const glcb::BindGroupId gathersScalars = sum.result && dot.result
            ? app.dev.createBindGroup(pScalars, {}, {{"both", both}}, {{"total", sum.result}, {"inner", dot.result}}, &reason)
            : 0;
        if (!gathersScalars) {
            emscripten_set_window_title(("FAIL | sum on the device: " + reason).c_str());
            return 1;
        }
        const GLuint bothBuffer = app.dev.buffer(both);
        // Once, in the second frame, after the dispatches over textures.
        const std::shared_ptr<int> turn = std::make_shared<int>(0);
        app.world.system("SumOnTheDevice").kind(flecs::OnStore).run([=](flecs::iter& it) {
            if (++*turn != 2) return;
            glcb::CommandBuffer& cb = glcb::stream(it, simPass);
            cb.reduce(sum);
            cb.reduce(dot);
            cb.setComputePipeline(pScalars);
            cb.setBindGroup(gathersScalars);
            cb.dispatch(1, 1);
            cb.readBuffer(kReduceSlot, bothBuffer, 0, 2 * uint32_t(sizeof(float)));
        });
    }

    // Given: the system of the timer scenario
    app.world.system("DrawOften").kind(flecs::OnStore).run([=](flecs::iter& it) {
        glcb::CommandBuffer& cb = glcb::stream(it, timedPass);
        cb.setPipeline(pOverlay);
        cb.setUniforms(0, Frame{{0.0f, 0.0f, 0.0f, 1.0f}});
        cb.setVertexArray(coversCanvas);
        cb.draw(3, 0, kTimedDraws);
    });

    app.startMs = emscripten_get_now();
    emscripten_set_main_loop_arg(frame, &app, 0, true);
}
