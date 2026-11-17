// Demo: demo/galaxy.h on a native GLES 3.0 context (headless ANGLE, with
// WebGL2's validation on): the header the page runs, with no browser.
//
//   bazel run -c opt //demo:galaxy_shot -- /tmp/galaxy.ppm
//   bazel run -c opt //demo:galaxy_shot -- /tmp/galaxy.ppm 1048576 600
//
// Steps and draws `frames` frames of `particles` particles, says what a frame
// cost, and writes the last frame as a PPM picture. Exits with 1 if the
// galaxy could not be made, the driver raised an error, a gathered array was
// copied, or the picture is empty.
#include "demo/galaxy.h"
#include "glcb/angle.h"
#include "test/real_gl/headless.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: galaxy_shot picture.ppm [particles] [frames]\n");
        return 1;
    }
    const int width = 1280, height = 720;
    galaxy::Settings settings;
    if (argc > 2) settings.particles = uint32_t(std::strtoul(argv[2], nullptr, 10));
    const uint32_t frames = argc > 3 ? uint32_t(std::strtoul(argv[3], nullptr, 10)) : 240;

    const realgl::Headless context(/*webglCompatible=*/true, width, height);
    if (!context.ok()) {
        std::fprintf(stderr, "no GL context: %s\n", context.error().c_str());
        return 1;
    }
    glcb::Device dev(glcb::angle::api([](const char* name) { return eglGetProcAddress(name); }));
    if (!dev.profile().floatTargets) {
        std::fprintf(stderr, "this driver cannot draw into float textures\n");
        return 1;
    }
    galaxy::Galaxy sim(dev, settings);
    if (!sim.ok()) {
        std::fprintf(stderr, "the galaxy could not be made: %s\n", sim.why().c_str());
        return 1;
    }

    glcb::CommandBuffer compute(dev.caps().uboAlign), draw(dev.caps().uboAlign);
    glcb::PassDesc step;
    step.raster = false;
    glcb::PassDesc picture;
    picture.width = width;
    picture.height = height;
    picture.color[0] = 0.005f, picture.color[1] = 0.005f, picture.color[2] = 0.015f;
    const float many = float(settings.particles) / 262144.0f;
    const uint64_t copiesAtStart = dev.gatherCopies();

    const auto start = std::chrono::steady_clock::now();
    for (uint32_t frame = 0; frame < frames; ++frame) {
        compute.reset();
        sim.recordSteps(compute);
        dev.submit(step, compute);
        const galaxy::Mat4 viewProj =
            galaxy::multiply(galaxy::perspective(0.9f, float(width) / float(height), 0.1f, 100.0f),
                             galaxy::orbitCamera(0.6f + float(frame) * 0.0015f, 13.0f, 6.0f));
        draw.reset();
        sim.recordDraw(draw, viewProj, many > 2.0f ? 1.0f : 2.0f, 0.22f / (many > 1.0f ? many : 1.0f) + 0.03f);
        dev.submit(picture, draw);
    }
    glFinish();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

    std::vector<unsigned char> pixels(size_t(width) * height * 4);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    const GLenum error = glGetError();
    const uint64_t copies = dev.gatherCopies() - copiesAtStart;
    size_t lit = 0;
    for (size_t i = 0; i < pixels.size(); i += 4) lit += pixels[i] > 40 ? 1 : 0;

    std::printf("%s\n%u particles round %u bodies, %u frames of %u steps\n%.2f ms a frame\n"
                "copies of a gathered array: %llu in %llu steps\n%zu of %d pixels lit\n",
                reinterpret_cast<const char*>(glGetString(GL_RENDERER)), unsigned(settings.particles),
                unsigned(settings.bodies), unsigned(frames), unsigned(settings.substeps), ms / frames,
                static_cast<unsigned long long>(copies), static_cast<unsigned long long>(sim.steps()), lit,
                width * height);

    std::FILE* const file = std::fopen(argv[1], "wb");
    if (!file) {
        std::fprintf(stderr, "cannot write %s\n", argv[1]);
        return 1;
    }
    std::fprintf(file, "P6\n%d %d\n255\n", width, height);
    for (int y = height - 1; y >= 0; --y)  // GL's first row is the bottom one
        for (int x = 0; x < width; ++x) std::fwrite(&pixels[(size_t(y) * width + x) * 4], 1, 3, file);
    std::fclose(file);

    if (error != GL_NO_ERROR) std::fprintf(stderr, "GL error %u\n", unsigned(error));
    if (copies != 0) std::fprintf(stderr, "a gathered array was copied\n");
    if (lit == 0) std::fprintf(stderr, "the picture is empty\n");
    return error == GL_NO_ERROR && copies == 0 && lit != 0 ? 0 : 1;
}
