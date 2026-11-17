// Records two frames of a small Flecs scene against the mock GL and writes
// the resulting WebGL2 call trace, plus the assembled transform-feedback
// shader, as a JS file for tools/replay/index.html.
//
//   bazel run //tools/replay:dump_trace -- "$PWD/tools/replay/trace.js"
//   then open tools/replay/index.html in a browser
//
// Scene: the device builds two programs (one assembled from a fused two-stage
// chain), buffer 10 gets a quad from the CPU, the chain moves it into buffer
// 11 by transform feedback, and four quadrant-sized copies of buffer 11 are
// drawn (one via multi-draw, one wireframe with depth bias). Buffer 11 and a
// 2x1 block of pixels are read back; the mock's fences signal at once, so the
// trace fetches each staging buffer on the submit after its request.
//
// The same compute pass also dispatches three kernel programs through compute
// pipelines: one numbers an array, one gathers that array back to front (so
// the device copies the buffer the first just captured into a texture), one
// ping-pongs an array there and back with a parameter of its own each way.
// A fourth gathers a palette that lives in a texture from the start, uploaded
// from the CPU when the array is made.
//
// Then come the programs over textures, each a triangle drawn into the
// framebuffer of its bind group: one numbers 6 of 16 elements, one seeds an
// array that the next grows there and back between two textures, and the last
// reads the result, gathers the numbers the first capture wrote into a buffer
// and writes a float and an integer array at once. After them a capture
// gathers the integer texture the last of them drew into, which WebGL2 only
// allows once that texture's framebuffer is no longer bound. The device is told its
// textures are 4 texels a side, so every array of 16 folds into 4 rows.
//
// The pass ends with two repeats, each three steps there, back and there
// again as one command, of a kernel that doubles x and adds the step number:
// one between the two buffers, one between the two textures. The
// main pass that follows has to find its framebuffer, viewport and pipeline
// state again. Its pipelines cull front faces (the page winds the quad
// clockwise), which the triangle of a dispatch must not inherit.
//
// The arrays, vertex arrays, textures and framebuffers are the device's, so
// the trace creates them; COMPUTE tells the page which they are.
#include "glcb/glcb_flecs.h"
#include "glcb/shader.h"

#include <cstdio>
#include <fstream>
#include <string>

namespace {

struct Sim {
    float delta[4];
};
struct Frame {
    float offsetScale[4];
    float color[4];
};
struct Grow {
    float k, pad[3];
};
struct Drawable {
    glcb::PipelineId pipeline;
    float x, y;
    float color[4];
    bool multi;
};

std::string jsString(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '\n') out += "\\n";
        else if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else out += c;
    }
    return out + "\"";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: dump_trace <out.js>\n");
        return 2;
    }

    // The compute program is assembled, not hand-written: "move" runs twice.
    static const glcb::shader::Snippet move{"move", "s.pos += sim.delta.xyz;"};
    glcb::shader::Chain chain;
    chain.state = {{"vec3", "pos"}};
    chain.stages = {&move, &move};
    chain.uniforms = "uniform Sim { vec4 delta; } sim;";

    g_gl.waitResult = GL_ALREADY_SIGNALED;
    g_gl.maxTextureSize = 4;  // small enough that an array of 16 takes several rows of a texture
    glcb::Device dev;
    dev.setDepthZeroToOne(false);

    glcb::ProgramDesc integrateDesc = glcb::feedbackProgram(chain);
    integrateDesc.blocks = {{"Sim", 1}};
    glcb::ProgramDesc fillDesc;
    fillDesc.vertex =
        "#version 300 es\n"
        "layout(location = 0) in vec3 a_pos;\n"
        "uniform Frame { vec4 os; vec4 color; };\n"
        "void main() { gl_Position = vec4(a_pos.xy * os.z + os.xy, a_pos.z, 1.0); }\n";
    fillDesc.fragment =
        "#version 300 es\n"
        "precision highp float;\n"
        "uniform Frame { vec4 os; vec4 color; };\n"
        "out vec4 o;\n"
        "void main() { o = color; }\n";
    fillDesc.blocks = {{"Frame", 0}};

    glcb::Pipeline integrate;
    integrate.program = dev.program(integrateDesc);
    integrate.topology = GL_POINTS;
    integrate.depthTest = false;
    integrate.cull = GL_FRONT;  // nothing to a capture of points; it is what the dispatches over textures find
    glcb::Pipeline fill;
    fill.program = dev.program(fillDesc);
    fill.cull = GL_FRONT;  // the quad is wound clockwise; the triangle of a dispatch is not
    glcb::Pipeline wire = fill;
    wire.wireframe = true;
    wire.depthBias[0] = -1;
    wire.depthBias[1] = -1;
    wire.depthBias[2] = -0.01f;

    using glcb::kernel::Scalar;
    glcb::kernel::Kernel number;
    number.name = "number";
    number.out = {{"id", {Scalar::U32, 1}}};
    number.body = "s.id = uint(gid) * 3u + 5u;";
    glcb::kernel::Kernel grow;
    grow.name = "grow";
    grow.in = grow.out = {{"x", {Scalar::F32, 1}}};
    grow.params = {{"k", {Scalar::F32, 1}}};
    grow.body = "s.x = s.x * P.k + float(gid);";
    glcb::kernel::Kernel mirror;
    mirror.name = "mirror";
    mirror.gather = {{"id", {Scalar::U32, 1}}};
    mirror.out = {{"back", {Scalar::U32, 1}}};
    mirror.body = "s.back = load_id(size_id() - 1 - gid);";
    glcb::kernel::Kernel tint;
    tint.name = "tint";
    tint.gather = {{"palette", {Scalar::F32, 3}}};
    tint.out = {{"shade", {Scalar::F32, 1}}};
    tint.body = "vec3 c = load_palette(size_palette() - 1 - gid);\ns.shade = c.x + c.y * 2.0 + c.z * 4.0;";
    const glcb::kernel::Layout oneOut{{}, {glcb::kernel::Home::Buffer}};
    const glcb::kernel::Layout oneEach{{glcb::kernel::Home::Buffer}, {glcb::kernel::Home::Buffer}};
    const glcb::ComputePipelineId pNumber = dev.createComputePipeline({{&number}}, oneOut);
    const glcb::ComputePipelineId pGrow = dev.createComputePipeline({{&grow}}, oneEach);
    const glcb::ComputePipelineId pMirror = dev.createComputePipeline({{&mirror}}, oneOut);
    const glcb::ComputePipelineId pTint = dev.createComputePipeline({{&tint}}, oneOut);
    glcb::kernel::Kernel seed;
    seed.name = "seed";
    seed.out = {{"x", {Scalar::F32, 1}}};
    seed.body = "s.x = float(gid) + 1.0;";
    glcb::kernel::Kernel blend;
    blend.name = "blend";
    blend.in = {{"x", {Scalar::F32, 1}}};
    blend.gather = {{"id", {Scalar::U32, 1}}};
    blend.out = {{"mixed", {Scalar::F32, 3}}, {"tag", {Scalar::U32, 1}}};
    blend.body = "s.tag = load_id(size_id() - 1 - gid);\ns.mixed = vec3(s.x, float(s.tag), float(gid));";
    glcb::kernel::Kernel stepUp;
    stepUp.name = "stepUp";
    stepUp.in = stepUp.out = {{"x", {Scalar::F32, 1}}};
    stepUp.body = "s.x = s.x * 2.0 + float(iter);";
    const glcb::ComputePipelineId pStep = dev.createComputePipeline({{&stepUp}}, oneEach);
    // No layout: every array of these lives in a texture.
    const glcb::ComputePipelineId pGridStep = dev.createComputePipeline({{&stepUp}}, {});
    const glcb::ComputePipelineId pGridNumber = dev.createComputePipeline({{&number}}, {});
    const glcb::ComputePipelineId pSeed = dev.createComputePipeline({{&seed}}, {});
    const glcb::ComputePipelineId pGridGrow = dev.createComputePipeline({{&grow}}, {});
    const glcb::ComputePipelineId pBlend = dev.createComputePipeline({{&blend}}, {});
    constexpr uint32_t kElements = 16, kGridRun = 6;
    const uint32_t kSide = dev.caps().textureSize;
    // Colour i is (i, i / 2, i + 1 / 4), so its shade is 6 * i + 1.
    float colours[kElements * 3];
    for (uint32_t i = 0; i < kElements; ++i) {
        colours[i * 3] = float(i);
        colours[i * 3 + 1] = float(i) * 0.5f;
        colours[i * 3 + 2] = float(i) + 0.25f;
    }
    const glcb::ArrayId palette = dev.createArray({Scalar::F32, 3}, kElements, colours, glcb::kernel::Home::Texture);
    const glcb::ArrayId shade = dev.createArray({Scalar::F32, 1}, kElements);
    const glcb::BindGroupId gTint = dev.createBindGroup(pTint, {}, {{"shade", shade}}, {{"palette", palette}});
    const glcb::ArrayId ids = dev.createArray({Scalar::U32, 1}, kElements);
    const glcb::ArrayId x0 = dev.createArray({Scalar::F32, 1}, kElements);
    const glcb::ArrayId x1 = dev.createArray({Scalar::F32, 1}, kElements);
    const glcb::ArrayId mirrored = dev.createArray({Scalar::U32, 1}, kElements);
    const glcb::BindGroupId gNumber = dev.createBindGroup(pNumber, {}, {{"id", ids}});
    const glcb::BindGroupId gMirror = dev.createBindGroup(pMirror, {}, {{"back", mirrored}}, {{"id", ids}});
    const glcb::BindGroupId gThere = dev.createBindGroup(pGrow, {{"x", x0}}, {{"x", x1}});
    const glcb::BindGroupId gBack = dev.createBindGroup(pGrow, {{"x", x1}}, {{"x", x0}});
    const glcb::BindGroupId gStepThere = dev.createBindGroup(pStep, {{"x", x0}}, {{"x", x1}});
    const glcb::BindGroupId gStepBack = dev.createBindGroup(pStep, {{"x", x1}}, {{"x", x0}});
    const glcb::kernel::Home inTexture = glcb::kernel::Home::Texture;
    const glcb::ArrayId gridIds = dev.createArray({Scalar::U32, 1}, kElements, nullptr, inTexture);
    const glcb::ArrayId t0 = dev.createArray({Scalar::F32, 1}, kElements, nullptr, inTexture);
    const glcb::ArrayId t1 = dev.createArray({Scalar::F32, 1}, kElements, nullptr, inTexture);
    const glcb::ArrayId mixed = dev.createArray({Scalar::F32, 3}, kElements, nullptr, inTexture);
    const glcb::BindGroupId gGridNumber = dev.createBindGroup(pGridNumber, {}, {{"id", gridIds}});
    const glcb::BindGroupId gSeed = dev.createBindGroup(pSeed, {}, {{"x", t0}});
    const glcb::BindGroupId gGridThere = dev.createBindGroup(pGridGrow, {{"x", t0}}, {{"x", t1}});
    const glcb::BindGroupId gGridBack = dev.createBindGroup(pGridGrow, {{"x", t1}}, {{"x", t0}});
    const glcb::BindGroupId gGridStepThere = dev.createBindGroup(pGridStep, {{"x", t0}}, {{"x", t1}});
    const glcb::BindGroupId gGridStepBack = dev.createBindGroup(pGridStep, {{"x", t1}}, {{"x", t0}});
    const glcb::ArrayId tags = dev.createArray({Scalar::U32, 1}, kElements, nullptr, inTexture);
    const glcb::BindGroupId gBlend =
        dev.createBindGroup(pBlend, {{"x", t0}}, {{"mixed", mixed}, {"tag", tags}}, {{"id", ids}});
    const glcb::ArrayId gridMirrored = dev.createArray({Scalar::U32, 1}, kElements);
    const glcb::BindGroupId gGridMirror = dev.createBindGroup(pMirror, {}, {{"back", gridMirrored}}, {{"id", tags}});
    if (!gGridNumber || !gSeed || !gGridThere || !gGridBack || !gBlend || !gGridMirror || !gStepThere || !gStepBack ||
        !gGridStepThere || !gGridStepBack) {
        std::fprintf(stderr, "a compute pipeline or bind group over textures was refused\n");
        return 1;
    }
    if (!gNumber || !gMirror || !gThere || !gBack || !gTint) {
        std::fprintf(stderr, "a compute pipeline or bind group was refused\n");
        return 1;
    }
    const size_t setupEnd = g_log.size();  // everything so far happened outside a frame
    const glcb::PipelineId pIntegrate = dev.createPipeline(integrate);
    const glcb::PipelineId pFill = dev.createPipeline(fill);
    const glcb::PipelineId pWire = dev.createPipeline(wire);

    flecs::world world;
    world.set_threads(4);
    world.import <glcb::Module>();
    world.set<glcb::Gfx>({&dev});

    glcb::Pass sim;
    sim.desc.raster = false;
    sim.order = 0;
    glcb::Pass main;
    main.desc.width = main.desc.height = 64;
    main.desc.color[0] = 0.5f;
    main.desc.color[1] = 0.25f;
    main.desc.color[2] = 0.75f;
    main.order = 1;
    const flecs::entity mainPass = world.entity("MainPass").set<glcb::Pass>(main);
    const flecs::entity simPass = world.entity("SimPass").set<glcb::Pass>(sim);
    // Reading pixels after every thread's draws takes a pass of its own: inside
    // the main pass the request would sit in one thread's stream, ahead of the others.
    glcb::Pass capture = main;
    capture.desc.clearColor = capture.desc.clearDepth = false;
    capture.order = 2;
    const flecs::entity capturePass = world.entity("CapturePass").set<glcb::Pass>(capture);

    world.entity().set<Drawable>({pFill, -0.5f, -0.5f, {1, 0, 0, 1}, false});
    world.entity().set<Drawable>({pFill, 0.5f, -0.5f, {0, 1, 0, 1}, true});
    world.entity().set<Drawable>({pFill, -0.5f, 0.5f, {0, 0, 1, 1}, false});
    world.entity().set<Drawable>({pWire, 0.5f, 0.5f, {1, 1, 1, 1}, false});

    world.system("Integrate").kind(flecs::OnStore).run([=](flecs::iter& it) {
        glcb::CommandBuffer& cb = glcb::stream(it, simPass);
        const float quad[12] = {-1, -1.25f, 0, 1, -1.25f, 0, 1, 0.75f, 0, -1, 0.75f, 0};
        cb.updateBuffer(10, 0, quad, sizeof quad);
        const glcb::TfTarget out[] = {{11, 0, 0}};
        cb.beginTransformFeedback(pIntegrate, out, 1);
        cb.setUniforms(1, Sim{{0, 0.125f, 0, 0}});
        cb.setVertexArray(1);
        cb.draw(4);
        cb.endTransformFeedback();
        cb.readBuffer(0, 11, 0, sizeof quad);
        cb.setComputePipeline(pNumber);
        cb.setBindGroup(gNumber);
        cb.dispatch(kElements, 1);
        cb.setComputePipeline(pMirror);
        cb.setBindGroup(gMirror);
        cb.dispatch(kElements, 1);
        cb.setComputePipeline(pGrow);
        cb.setBindGroup(gThere);
        cb.dispatch(kElements, 1, Grow{2.0f, {}});
        cb.setBindGroup(gBack);
        cb.dispatch(kElements, 1, Grow{0.5f, {}});
        cb.setComputePipeline(pTint);
        cb.setBindGroup(gTint);
        cb.dispatch(kElements, 1);
        cb.setComputePipeline(pGridNumber);
        cb.setBindGroup(gGridNumber);
        cb.dispatch(kGridRun, 1);
        cb.setComputePipeline(pSeed);
        cb.setBindGroup(gSeed);
        cb.dispatch(kElements, 1);
        cb.setComputePipeline(pGridGrow);
        cb.setBindGroup(gGridThere);
        cb.dispatch(kElements, 1, Grow{2.0f, {}});
        cb.setBindGroup(gGridBack);
        cb.dispatch(kElements, 1, Grow{0.5f, {}});
        cb.setComputePipeline(pBlend);
        cb.setBindGroup(gBlend);
        cb.dispatch(kElements, 1);
        cb.setComputePipeline(pMirror);
        cb.setBindGroup(gGridMirror);
        cb.dispatch(kElements, 1);
        cb.setComputePipeline(pStep);
        cb.repeat(3, {gStepThere, gStepBack}, kElements, 1);
        cb.setComputePipeline(pGridStep);
        cb.repeat(3, {gGridStepThere, gGridStepBack}, kElements, 1);
    });

    world.system("Capture").kind(flecs::OnStore).run([=](flecs::iter& it) {
        glcb::stream(it, capturePass).readPixels(1, 31, 16, 2, 1);  // red | green boundary
    });

    world.system<const Drawable>("Draw").kind(flecs::OnStore).multi_threaded().each(
        [=](flecs::iter& it, size_t, const Drawable& d) {
            glcb::CommandBuffer& cb = glcb::stream(it, mainPass);
            cb.setPipeline(d.pipeline);
            cb.setUniforms(0, Frame{{d.x, d.y, 0.5f, 0}, {d.color[0], d.color[1], d.color[2], d.color[3]}});
            cb.setVertexArray(2);
            if (d.multi) {
                const int32_t counts[] = {3, 3};
                const uint32_t firsts[] = {0, 3};
                cb.multiDrawIndexed(counts, firsts, 2);
            } else {
                cb.drawIndexed(6);
            }
        });

    std::ofstream js(argv[1]);
    js << "const COMPUTE = {elements: " << kElements << ", ids: " << dev.buffer(ids) << ", x0: " << dev.buffer(x0)
       << ", x1: " << dev.buffer(x1) << ", mirrored: " << dev.buffer(mirrored) << ", shade: " << dev.buffer(shade)
       << ", side: " << kSide << ", gridRun: " << kGridRun << ", gridIds: " << dev.texture(gridIds)
       << ", t0: " << dev.texture(t0) << ", t1: " << dev.texture(t1) << ", mixed: " << dev.texture(mixed) << ", tags: " << dev.texture(tags)
       << ", gridMirrored: " << dev.buffer(gridMirrored) << "};\n";
    js << "const SETUP = [\n";
    for (size_t i = 0; i < setupEnd; ++i) js << "  " << jsString(g_log[i]) << ",\n";
    js << "];\nconst FRAMES = [\n";
    for (int frame = 0; frame < 2; ++frame) {
        const size_t before = g_log.size();
        world.progress();
        js << "[\n";
        for (size_t i = before; i < g_log.size(); ++i) js << "  " << jsString(g_log[i]) << ",\n";
        js << "],\n";
        std::printf("frame %d: %zu GL calls\n", frame, g_log.size() - before);
    }
    js << "];\n";
    return js.good() ? 0 : 1;
}
