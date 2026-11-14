// Spike: one scene drawn by four Flecs systems, written twice.
//
//   ?mode=raw    each system calls GL itself
//   ?mode=glcb   each system records into the glcb stream of its pass
//
// The systems draw a sky, three solids, 65536 particles stepped on the GPU and
// a translucent panel. The page can change the order the four systems run in
// (window.systemOrder). With plain GL the picture is whatever that order makes
// it; with glcb the order is data (Pass::order) and the picture does not move.
// index.html shows the two side by side.
#include "glcb/glcb_flecs.h"

#include <emscripten/emscripten.h>
#include <emscripten/html5.h>

#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

constexpr int kParticles = 65536;
constexpr int kProbed = 256;  // particles read back each frame
constexpr int kCanvas = 512;

struct Sim {
    float target[4];  // xy: the attractor
    float params[4];  // x: dt, y: pull, z: drag
};

// The four drawing systems, in the order they are declared.
enum Layer { kSky, kSolids, kSwarm, kPanel, kLayers };
const char* const kLayerName[kLayers] = {"Sky", "Solids", "Particles", "Panel"};

struct Flat {
    float rect[4];   // centre xy, half size xy
    float color[4];
    float look[4];   // x: clip z, y: rotation, z: 1 for the sky
};
constexpr int kMaxQuads = 8;

// The quads a layer draws at time t. Both versions draw from this.
int sceneQuads(Layer layer, double t, Flat* out) {
    if (layer == kSky) {
        out[0] = {{0, 0, 1, 1}, {0, 0, 0, 1}, {0, 0, 1, 0}};
        return 1;
    }
    if (layer == kSolids) {  // near to far: the depth test keeps the near one on top
        out[0] = {{-0.30f, 0.20f, 0.30f, 0.30f}, {0.10f, 0.62f, 0.55f, 1}, {-0.4f, float(t * 0.5), 0, 0}};
        out[1] = {{0.05f, -0.05f, 0.30f, 0.30f}, {0.72f, 0.22f, 0.48f, 1}, {-0.2f, float(-t * 0.35), 0, 0}};
        out[2] = {{0.40f, 0.35f, 0.34f, 0.34f}, {0.30f, 0.36f, 0.55f, 1}, {0.4f, float(t * 0.2), 0, 0}};
        return 3;
    }
    out[0] = {{0.40f, -0.70f, 0.52f, 0.22f}, {0.02f, 0.03f, 0.07f, 0.78f}, {0, 0, 0, 0}};
    for (int i = 0; i < 6; ++i) {
        const float h = 0.03f + 0.07f * (1.0f + float(std::sin(t * 1.7 + i * 0.9)));
        out[1 + i] = {{0.16f * float(i), -0.88f + h, 0.055f, h}, {0.95f, 0.75f, 0.25f, 0.9f}, {0, 0, 0, 0}};
    }
    return 7;
}

glcb::ProgramDesc flatProgram() {
    static const char* const block = "uniform Flat { vec4 rect; vec4 color; vec4 look; } u;\n";
    glcb::ProgramDesc desc;
    desc.vertex = std::string("#version 300 es\nlayout(location = 0) in vec2 a_pos;\n") + block +
                  "out vec2 v_uv;\n"
                  "void main() {\n"
                  "  float c = cos(u.look.y), s = sin(u.look.y);\n"
                  "  vec2 p = a_pos * u.rect.zw;\n"
                  "  gl_Position = vec4(u.rect.xy + vec2(c * p.x - s * p.y, s * p.x + c * p.y), u.look.x, 1.0);\n"
                  "  v_uv = a_pos;\n"
                  "}\n";
    desc.fragment = std::string("#version 300 es\nprecision highp float;\n") + block +
                    "in vec2 v_uv;\nout vec4 o;\n"
                    "void main() {\n"
                    "  vec4 c = u.color;\n"
                    "  if (u.look.z > 0.5) {\n"
                    "    vec2 g = abs(fract(v_uv * 4.0) - 0.5);\n"
                    "    c.rgb = mix(vec3(0.05, 0.07, 0.16), vec3(0.17, 0.10, 0.25), v_uv.y * 0.5 + 0.5)\n"
                    "          + 0.05 * step(0.47, max(g.x, g.y));\n"
                    "  } else {\n"
                    "    c.rgb *= 0.8 + 0.2 * v_uv.y;\n"
                    "    c.rgb += 0.2 * step(0.93, max(abs(v_uv.x), abs(v_uv.y)));\n"
                    "  }\n"
                    "  o = c;\n"
                    "}\n";
    desc.blocks = {{"Flat", 0}};
    return desc;
}

// The simulation, as two snippets glcb fuses into one vertex shader. The raw
// version compiles the same generated source by hand.
glcb::ProgramDesc stepProgram() {
    static const glcb::shader::Snippet pull{
        "pull", "vec2 d = sim.target.xy - s.p.xy; s.p.zw += sim.params.x * sim.params.y * d / (dot(d, d) + 0.02);"};
    static const glcb::shader::Snippet move{
        "move", "s.p.zw *= sim.params.z; s.p.xy += sim.params.x * s.p.zw;"
                " if (abs(s.p.x) > 1.0) s.p.z = -s.p.z; if (abs(s.p.y) > 1.0) s.p.w = -s.p.w;"};
    glcb::shader::Chain chain;
    chain.state = {{"vec4", "p"}};
    chain.stages = {&pull, &move};
    chain.uniforms = "uniform Sim { vec4 target; vec4 params; } sim;";
    glcb::ProgramDesc desc = glcb::feedbackProgram(chain);
    desc.blocks = {{"Sim", 1}};
    return desc;
}

glcb::ProgramDesc pointsProgram() {
    glcb::ProgramDesc desc;
    desc.vertex =
        "#version 300 es\n"
        "layout(location = 0) in vec4 a_p;\n"
        "out float v_speed;\n"
        "void main() { gl_Position = vec4(a_p.xy, 0.0, 1.0); gl_PointSize = 1.5; v_speed = length(a_p.zw); }\n";
    desc.fragment =
        "#version 300 es\n"
        "precision highp float;\n"
        "in float v_speed;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(mix(vec3(0.08, 0.25, 0.9), vec3(1.0, 0.45, 0.1), clamp(v_speed, 0.0, 1.0)) * 0.4, 1.0); }\n";
    return desc;
}

std::vector<float> initialParticles() {
    std::vector<float> p(size_t(kParticles) * 4);
    std::srand(7);
    for (int i = 0; i < kParticles; ++i) {
        const float a = 6.2831853f * float(std::rand()) / float(RAND_MAX);
        const float r = 0.15f + 0.75f * float(std::rand()) / float(RAND_MAX);
        p[size_t(i) * 4 + 0] = r * std::cos(a);
        p[size_t(i) * 4 + 1] = r * std::sin(a);
        p[size_t(i) * 4 + 2] = -0.6f * std::sin(a);  // tangential: a slow swirl
        p[size_t(i) * 4 + 3] = 0.6f * std::cos(a);
    }
    return p;
}

// Two buffers of particles and a vertex array reading each.
struct Particles {
    GLuint buffer[2] = {0, 0}, vao[2] = {0, 0};
    int src = 0;  // the buffer this frame steps from; the other one is stepped into
    GLuint quad = 0, quadVao = 0;  // a unit quad, for everything that is not a particle
};

Particles makeParticles() {
    Particles p;
    const std::vector<float> initial = initialParticles();
    glGenBuffers(2, p.buffer);
    glGenVertexArrays(2, p.vao);
    for (int i = 0; i < 2; ++i) {
        glBindVertexArray(p.vao[i]);
        glBindBuffer(GL_ARRAY_BUFFER, p.buffer[i]);
        glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(initial.size() * sizeof(float)), initial.data(), GL_DYNAMIC_COPY);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 0, nullptr);
    }
    static const float corners[] = {-1, -1, 1, -1, -1, 1, 1, 1};
    glGenBuffers(1, &p.quad);
    glGenVertexArrays(1, &p.quadVao);
    glBindVertexArray(p.quadVao);
    glBindBuffer(GL_ARRAY_BUFFER, p.quad);
    glBufferData(GL_ARRAY_BUFFER, sizeof corners, corners, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    glBindVertexArray(0);
    // Spike finding: without this the glcb side fails too. The device clears
    // the bindings it made itself before a capture, not one the application
    // left behind before the device existed.
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    return p;
}

struct App {
    bool raw = false;
    flecs::world world;
    Particles particles;
    Sim sim{{0, 0, 0, 0}, {1.0f / 60, 1.2f, 0.999f, 0}};
    int order[kLayers] = {kSky, kSolids, kSwarm, kPanel};  // order[n]: the layer the nth system to run draws
    double time = 0;
    int frames = 0, glErrors = 0;
    GLenum lastError = GL_NO_ERROR;
    double lastMs = 0, frameMs = 0, probeBlockedMs = 0;
    float meanSpeed = 0;        // of the probed particles, as last read back
    uint64_t probesDelivered = 0;

    // raw
    GLuint rawStep = 0, rawPoints = 0, rawFlat = 0, rawUbo = 0, rawFlatUbo = 0;
    // glcb
    glcb::Device* dev = nullptr;
    flecs::entity simPass, pass[kLayers];
    glcb::PipelineId stepPipeline = 0, pipeline[kLayers] = {};
};

float meanSpeedOf(const float* particles) {
    float sum = 0;
    for (int i = 0; i < kProbed; ++i) sum += std::hypot(particles[i * 4 + 2], particles[i * 4 + 3]);
    return sum / kProbed;
}

// ---------------------------------------------------------------- raw GL
//
// Each system sets the state it needs and draws. Run in the declared order
// this is correct: Particles counts on the depth test Solids switched on, and
// everything counts on being drawn after the Sky.

GLuint rawCompile(const glcb::ProgramDesc& desc) {
    const auto shader = [](GLenum type, const std::string& source) {
        const GLuint s = glCreateShader(type);
        const char* text = source.c_str();
        glShaderSource(s, 1, &text, nullptr);
        glCompileShader(s);
        return s;
    };
    const GLuint program = glCreateProgram();
    glAttachShader(program, shader(GL_VERTEX_SHADER, desc.vertex));
    glAttachShader(program, shader(GL_FRAGMENT_SHADER, desc.fragment));
    if (!desc.varyings.empty()) {
        std::vector<const char*> names;
        for (const std::string& v : desc.varyings) names.push_back(v.c_str());
        glTransformFeedbackVaryings(program, GLsizei(names.size()), names.data(), GL_INTERLEAVED_ATTRIBS);
    }
    glLinkProgram(program);
    for (const glcb::Binding& b : desc.blocks)
        glUniformBlockBinding(program, glGetUniformBlockIndex(program, b.name.c_str()), b.index);
    return program;
}

void rawSetup(App& app) {
    app.rawStep = rawCompile(stepProgram());
    app.rawPoints = rawCompile(pointsProgram());
    app.rawFlat = rawCompile(flatProgram());
    glGenBuffers(1, &app.rawUbo);
    glBindBuffer(GL_UNIFORM_BUFFER, app.rawUbo);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(Sim), nullptr, GL_DYNAMIC_DRAW);
    glGenBuffers(1, &app.rawFlatUbo);
    glBindBuffer(GL_UNIFORM_BUFFER, app.rawFlatUbo);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(Flat), nullptr, GL_DYNAMIC_DRAW);
}

// Clears the frame and steps the particles.
void rawSimulate(App& app) {
    const Particles& p = app.particles;
    glViewport(0, 0, kCanvas, kCanvas);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glUseProgram(app.rawStep);
    glBindBufferBase(GL_UNIFORM_BUFFER, 1, app.rawUbo);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof(Sim), &app.sim);
    glBindVertexArray(p.vao[p.src]);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, p.buffer[1 - p.src]);
    glEnable(GL_RASTERIZER_DISCARD);
    glBeginTransformFeedback(GL_POINTS);
    glDrawArrays(GL_POINTS, 0, kParticles);
    glEndTransformFeedback();
    glDisable(GL_RASTERIZER_DISCARD);
}

void rawQuads(App& app, Layer layer) {
    Flat quads[kMaxQuads];
    const int n = sceneQuads(layer, app.time, quads);
    glUseProgram(app.rawFlat);
    glBindVertexArray(app.particles.quadVao);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, app.rawFlatUbo);
    for (int i = 0; i < n; ++i) {
        glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof(Flat), &quads[i]);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    }
}

void rawLayer(App& app, Layer layer) {
    switch (layer) {
    case kSky:
        glDisable(GL_DEPTH_TEST);
        rawQuads(app, kSky);
        break;
    case kSolids:
        glEnable(GL_DEPTH_TEST);
        rawQuads(app, kSolids);
        break;
    case kSwarm:  // tested against the solids' depth, added to what is there, and tidied up after
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE);
        glDepthMask(GL_FALSE);
        glUseProgram(app.rawPoints);
        glBindVertexArray(app.particles.vao[1 - app.particles.src]);
        glDrawArrays(GL_POINTS, 0, kParticles);
        glDepthMask(GL_TRUE);
        glDisable(GL_BLEND);
        break;
    default:  // the panel: on top of everything, see-through
        glDisable(GL_DEPTH_TEST);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        rawQuads(app, kPanel);
        glDisable(GL_BLEND);
        break;
    }
}

// Reads the first particles back, now: the GPU has to finish the frame first.
void rawProbe(App& app) {
    static float probed[kProbed * 4];
    const double before = emscripten_get_now();
    glBindBuffer(GL_ARRAY_BUFFER, app.particles.buffer[1 - app.particles.src]);
    glGetBufferSubData(GL_ARRAY_BUFFER, 0, sizeof probed, probed);
    app.probeBlockedMs += emscripten_get_now() - before;
    app.meanSpeed = meanSpeedOf(probed);
    ++app.probesDelivered;
}

// ---------------------------------------------------------------- glcb
//
// Each layer is a pass with its place in the frame (Pass::order) and a
// pipeline that says all of its state. A system only records.

constexpr uint32_t kProbeSlot = 0, kSimTimer = 0, kSwarmTimer = 1;

void glcbSetup(App& app) {
    app.dev = new glcb::Device;
    glcb::Device& dev = *app.dev;
    glcb::Pipeline step;
    step.program = dev.program(stepProgram());
    step.topology = GL_POINTS;
    step.depthTest = false;
    app.stepPipeline = dev.createPipeline(step);

    glcb::Pipeline sky;
    sky.program = dev.program(flatProgram());
    sky.topology = GL_TRIANGLE_STRIP;
    sky.depthTest = sky.depthWrite = false;
    glcb::Pipeline solids = sky;
    solids.depthTest = solids.depthWrite = true;
    glcb::Pipeline swarm;
    swarm.program = dev.program(pointsProgram());
    swarm.topology = GL_POINTS;
    swarm.depthWrite = false;
    swarm.blend = true;
    swarm.blendFunc = {{GL_ONE, GL_ONE, GL_ONE, GL_ONE}};
    glcb::Pipeline panel = sky;
    panel.blend = true;
    panel.blendFunc = {{GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA}};
    const glcb::Pipeline pipelines[kLayers] = {sky, solids, swarm, panel};

    app.world.import <glcb::Module>();
    app.world.set<glcb::Gfx>({&dev});
    glcb::Pass sim;
    sim.desc.raster = false;
    sim.desc.timer = int32_t(kSimTimer);
    sim.order = 0;
    app.simPass = app.world.entity("SimPass").set<glcb::Pass>(sim);
    for (int layer = 0; layer < kLayers; ++layer) {
        app.pipeline[layer] = dev.createPipeline(pipelines[layer]);
        glcb::Pass pass;
        pass.desc.width = pass.desc.height = kCanvas;
        pass.desc.clearColor = pass.desc.clearDepth = layer == kSky;  // the first pass of the frame clears it
        pass.desc.discardDepth = layer == kPanel;                     // the last one lets the depth go
        if (layer == kSwarm) pass.desc.timer = int32_t(kSwarmTimer);
        pass.order = 1 + layer;
        app.pass[layer] = app.world.entity(kLayerName[layer]).set<glcb::Pass>(pass);
    }
}

void glcbSimulate(App& app, flecs::iter& it) {
    const Particles& p = app.particles;
    glcb::CommandBuffer& cb = glcb::stream(it, app.simPass);
    const glcb::TfTarget into[] = {{p.buffer[1 - p.src], 0, 0}};
    cb.beginTransformFeedback(app.stepPipeline, into, 1);
    cb.setUniforms(1, app.sim);
    cb.setVertexArray(p.vao[p.src]);
    cb.draw(kParticles);
    cb.endTransformFeedback();
}

void glcbLayer(App& app, flecs::iter& it, Layer layer) {
    const Particles& p = app.particles;
    glcb::CommandBuffer& cb = glcb::stream(it, app.pass[layer]);
    cb.setPipeline(app.pipeline[layer]);
    if (layer == kSwarm) {
        cb.setVertexArray(p.vao[1 - p.src]);
        cb.draw(kParticles);
        return;
    }
    Flat quads[kMaxQuads];
    const int n = sceneQuads(layer, app.time, quads);
    cb.setVertexArray(p.quadVao);
    for (int i = 0; i < n; ++i) {
        cb.setUniforms(0, quads[i]);
        cb.draw(4);
    }
}

// ---------------------------------------------------------------- frame

// The same systems for both versions; only what a system does with GL differs.
void declareSystems(App& app) {
    App* a = &app;
    app.world.system("Simulate").kind(flecs::OnStore).run([a](flecs::iter& it) {
        if (a->raw) rawSimulate(*a);
        else glcbSimulate(*a, it);
    });
    // Four drawing systems. Flecs runs them in this order; the page decides
    // which layer each of them draws, which is the order the layers' systems run in.
    for (int n = 0; n < kLayers; ++n) {
        const std::string name = "Draw" + std::to_string(n);
        app.world.system(name.c_str()).kind(flecs::OnStore).run([a, n](flecs::iter& it) {
            const Layer layer = Layer(a->order[n]);
            if (a->raw) rawLayer(*a, layer);
            else glcbLayer(*a, it, layer);
        });
    }
    // Asks for the first particles. Raw: now. glcb: they arrive a few frames later and nobody waits.
    app.world.system("Probe").kind(flecs::OnStore).run([a](flecs::iter& it) {
        const Particles& p = a->particles;
        if (a->raw) rawProbe(*a);
        else glcb::stream(it, a->pass[kPanel]).readBuffer(kProbeSlot, p.buffer[1 - p.src], 0, kProbed * 4 * sizeof(float));
    });
}

void hud(const App& app) {
    std::string text = app.raw ? "each system calls GL itself\n" : "each system records into glcb\n";
    bool declared = true;
    text += "systems ran: ";
    for (int n = 0; n < kLayers; ++n) {
        text += std::string(n ? " > " : "") + kLayerName[app.order[n]];
        declared = declared && app.order[n] == n;
    }
    text += declared ? "  (as declared)\n" : "  (shuffled)\n";
    text += "frame " + std::to_string(app.frames) + "   " + std::to_string(app.frameMs).substr(0, 5) + " ms/frame\n";
    text += "GL errors so far: " + std::to_string(app.glErrors);
    if (app.lastError != GL_NO_ERROR) text += app.lastError == GL_INVALID_OPERATION ? " (INVALID_OPERATION)" : " (other)";
    text += "\nparticles read back: " + std::to_string(app.probesDelivered) + " times, mean speed " +
            std::to_string(app.meanSpeed).substr(0, 5) + "\n";
    if (app.raw) {
        text += "blocked in readback: " + std::to_string(app.probeBlockedMs / app.frames).substr(0, 5) + " ms/frame\n";
    } else {
        text += "blocked in readback: 0 ms (results arrive later)\n";
        text += "GPU time: simulate " + std::to_string(app.dev->gpuMs(kSimTimer)).substr(0, 5) + " ms, particles " +
                std::to_string(app.dev->gpuMs(kSwarmTimer)).substr(0, 5) + " ms\n";
    }
    EM_ASM({ document.getElementById('hud').textContent = UTF8ToString($0); }, text.c_str());
    EM_ASM({ document.body.dataset.errors = $0; document.body.dataset.frames = $1; }, app.glErrors, app.frames);
}

void frame(void* arg) {
    App& app = *static_cast<App*>(arg);
    const double now = emscripten_get_now();
    if (app.lastMs > 0) app.frameMs += ((now - app.lastMs) - app.frameMs) * 0.05;
    app.lastMs = now;
    app.time = app.frames / 60.0;

    // The attractor follows the pointer, or circles on its own.
    const double mx = EM_ASM_DOUBLE({ return window.pointerX === undefined ? 2 : window.pointerX; });
    const double my = EM_ASM_DOUBLE({ return window.pointerY === undefined ? 2 : window.pointerY; });
    app.sim.target[0] = mx <= 1 ? float(mx) : 0.45f * float(std::cos(app.time * 0.7));
    app.sim.target[1] = my <= 1 ? float(my) : 0.45f * float(std::sin(app.time * 0.9));
    for (int n = 0; n < kLayers; ++n)
        app.order[n] = EM_ASM_INT({ return window.systemOrder ? window.systemOrder[$0] : $0; }, n);

    app.world.progress();
    if (!app.raw) {
        const glcb::Readback r = app.dev->readback(kProbeSlot);
        if (r.sequence != app.probesDelivered && r.size == kProbed * 4 * sizeof(float)) {
            app.probesDelivered = r.sequence;
            app.meanSpeed = meanSpeedOf(reinterpret_cast<const float*>(r.data));
        }
    }
    app.particles.src = 1 - app.particles.src;
    ++app.frames;
    for (GLenum e = glGetError(); e != GL_NO_ERROR; e = glGetError()) {
        ++app.glErrors;
        app.lastError = e;
    }
    if (app.frames % 10 == 0) hud(app);
}

}  // namespace

int main() {
    EmscriptenWebGLContextAttributes attributes;
    emscripten_webgl_init_context_attributes(&attributes);
    attributes.majorVersion = 2;
    attributes.antialias = false;
    attributes.alpha = false;
    const EMSCRIPTEN_WEBGL_CONTEXT_HANDLE context = emscripten_webgl_create_context("#canvas", &attributes);
    if (context <= 0 || emscripten_webgl_make_context_current(context) != EMSCRIPTEN_RESULT_SUCCESS) {
        EM_ASM({ document.getElementById('hud').textContent = 'no WebGL2 context'; });
        return 1;
    }
    App& app = *new App;
    app.raw = EM_ASM_INT({ return new URLSearchParams(location.search).get('mode') === 'raw' ? 1 : 0; }) != 0;
    app.particles = makeParticles();
    if (app.raw) rawSetup(app);
    else glcbSetup(app);
    declareSystems(app);
    emscripten_set_main_loop_arg(frame, &app, 0, true);
}
