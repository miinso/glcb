// Spike: one particle simulation written twice.
//
//   ?mode=raw    plain GL, the way it is written (and works) against desktop GLES
//   ?mode=glcb   the same Flecs systems recording into glcb streams
//
// Both step 65536 particles on the GPU by transform feedback, draw them, and
// read a few of them back every frame. index.html shows the two side by side.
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
    int frames = 0, glErrors = 0;
    GLenum lastError = GL_NO_ERROR;
    double lastMs = 0, frameMs = 0, probeBlockedMs = 0;
    float meanSpeed = 0;        // of the probed particles, as last read back
    uint64_t probesDelivered = 0;

    // raw
    GLuint rawStep = 0, rawPoints = 0, rawUbo = 0;
    // glcb
    glcb::Device* dev = nullptr;
};

float meanSpeedOf(const float* particles) {
    float sum = 0;
    for (int i = 0; i < kProbed; ++i) sum += std::hypot(particles[i * 4 + 2], particles[i * 4 + 3]);
    return sum / kProbed;
}

// ---------------------------------------------------------------- raw GL
//
// What one writes first, and what desktop GLES runs without complaint.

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
    glGenBuffers(1, &app.rawUbo);
    glBindBuffer(GL_UNIFORM_BUFFER, app.rawUbo);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(Sim), nullptr, GL_DYNAMIC_DRAW);
}

void rawSimulate(App& app) {
    const Particles& p = app.particles;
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

void rawDraw(App& app) {
    const Particles& p = app.particles;
    glViewport(0, 0, kCanvas, kCanvas);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glUseProgram(app.rawPoints);
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    glBindVertexArray(p.vao[1 - p.src]);
    glDrawArrays(GL_POINTS, 0, kParticles);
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

constexpr uint32_t kProbeSlot = 0, kSimTimer = 0, kDrawTimer = 1;

void glcbSetup(App& app) {
    app.dev = new glcb::Device;
    glcb::Device& dev = *app.dev;
    glcb::Pipeline step;
    step.program = dev.program(stepProgram());
    step.topology = GL_POINTS;
    step.depthTest = false;
    glcb::Pipeline points;
    points.program = dev.program(pointsProgram());
    points.topology = GL_POINTS;
    points.depthTest = false;
    points.blend = true;
    points.blendFunc = {{GL_ONE, GL_ONE, GL_ONE, GL_ONE}};
    const glcb::PipelineId pStep = dev.createPipeline(step);
    const glcb::PipelineId pPoints = dev.createPipeline(points);

    app.world.import <glcb::Module>();
    app.world.set<glcb::Gfx>({&dev});
    glcb::Pass sim;
    sim.desc.raster = false;
    sim.desc.timer = int32_t(kSimTimer);
    sim.order = 0;
    glcb::Pass main;
    main.desc.width = main.desc.height = kCanvas;
    main.desc.timer = int32_t(kDrawTimer);
    main.order = 1;
    const flecs::entity simPass = app.world.entity("SimPass").set<glcb::Pass>(sim);
    const flecs::entity mainPass = app.world.entity("MainPass").set<glcb::Pass>(main);
    App* a = &app;

    app.world.system("Simulate").kind(flecs::OnStore).run([=](flecs::iter& it) {
        const Particles& p = a->particles;
        glcb::CommandBuffer& cb = glcb::stream(it, simPass);
        const glcb::TfTarget into[] = {{p.buffer[1 - p.src], 0, 0}};
        cb.beginTransformFeedback(pStep, into, 1);
        cb.setUniforms(1, a->sim);
        cb.setVertexArray(p.vao[p.src]);
        cb.draw(kParticles);
        cb.endTransformFeedback();
    });
    app.world.system("Draw").kind(flecs::OnStore).run([=](flecs::iter& it) {
        const Particles& p = a->particles;
        glcb::CommandBuffer& cb = glcb::stream(it, mainPass);
        cb.setPipeline(pPoints);
        cb.setVertexArray(p.vao[1 - p.src]);
        cb.draw(kParticles);
    });
    // Asks for the first particles; they arrive a few frames later and nobody waits.
    app.world.system("Probe").kind(flecs::OnStore).run([=](flecs::iter& it) {
        const Particles& p = a->particles;
        glcb::stream(it, mainPass).readBuffer(kProbeSlot, p.buffer[1 - p.src], 0, kProbed * 4 * sizeof(float));
    });
}

// ---------------------------------------------------------------- frame

void hud(const App& app) {
    std::string text = app.raw ? "raw GL, as written for desktop GLES\n" : "the same systems through glcb\n";
    text += "frame " + std::to_string(app.frames) + "   " + std::to_string(app.frameMs).substr(0, 5) + " ms/frame\n";
    text += "GL errors so far: " + std::to_string(app.glErrors);
    if (app.lastError != GL_NO_ERROR) text += app.lastError == GL_INVALID_OPERATION ? " (INVALID_OPERATION)" : " (other)";
    text += "\nparticles read back: " + std::to_string(app.probesDelivered) + " times, mean speed " +
            std::to_string(app.meanSpeed).substr(0, 5) + "\n";
    if (app.raw) {
        text += "blocked in readback: " + std::to_string(app.probeBlockedMs / app.frames).substr(0, 5) + " ms/frame\n";
    } else {
        text += "blocked in readback: 0 ms (results arrive later)\n";
        text += "GPU time: simulate " + std::to_string(app.dev->gpuMs(kSimTimer)).substr(0, 5) + " ms, draw " +
                std::to_string(app.dev->gpuMs(kDrawTimer)).substr(0, 5) + " ms\n";
    }
    EM_ASM({ document.getElementById('hud').textContent = UTF8ToString($0); }, text.c_str());
    EM_ASM({ document.body.dataset.errors = $0; document.body.dataset.frames = $1; }, app.glErrors, app.frames);
}

void frame(void* arg) {
    App& app = *static_cast<App*>(arg);
    const double now = emscripten_get_now();
    if (app.lastMs > 0) app.frameMs += ((now - app.lastMs) - app.frameMs) * 0.05;
    app.lastMs = now;

    // The attractor follows the pointer, or circles on its own.
    const double t = now * 0.001;
    const double mx = EM_ASM_DOUBLE({ return window.pointerX === undefined ? 2 : window.pointerX; });
    const double my = EM_ASM_DOUBLE({ return window.pointerY === undefined ? 2 : window.pointerY; });
    app.sim.target[0] = mx <= 1 ? float(mx) : 0.45f * float(std::cos(t * 0.7));
    app.sim.target[1] = my <= 1 ? float(my) : 0.45f * float(std::sin(t * 0.9));

    if (app.raw) {
        rawSimulate(app);
        rawDraw(app);
        rawProbe(app);
    } else {
        app.world.progress();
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
    emscripten_set_main_loop_arg(frame, &app, 0, true);
}
