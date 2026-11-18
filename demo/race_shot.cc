// Demo: demo/race.h on a native GLES 3.0 context (headless ANGLE, with
// WebGL2's validation on): the header the page runs, with no browser.
//
//   bazel run -c opt //demo:race_shot -- /tmp/race.ppm
//   bazel run -c opt //demo:race_shot -- /tmp/race.ppm 256 400
//
// Takes `iterations` conjugate gradient iterations and as many Jacobi steps
// on a grid of `side` by `side`, says how the residuals of both fell, and
// writes the picture as a PPM. Exits with 1 if the race could not be made,
// the driver raised an error, a gathered array was copied, the picture is
// empty, or conjugate gradients did not get further than Jacobi.
#include "demo/race.h"
#include "glcb/angle.h"
#include "test/real_gl/headless.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: race_shot picture.ppm [side] [iterations] [brightest]\n");
        return 1;
    }
    const int width = 1280, height = 640;
    const uint32_t side = argc > 2 ? uint32_t(std::strtoul(argv[2], nullptr, 10)) : 256;
    const uint32_t iterations = argc > 3 ? uint32_t(std::strtoul(argv[3], nullptr, 10)) : 400;
    const float brightest = argc > 4 ? float(std::atof(argv[4])) : 0.0f;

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
    race::Race sim(dev, side);
    if (!sim.ok()) {
        std::fprintf(stderr, "the race could not be made: %s\n", sim.why().c_str());
        return 1;
    }

    glcb::CommandBuffer cb(dev.caps().uboAlign);
    glcb::PassDesc compute;
    compute.raster = false;
    const uint64_t copiesAtStart = dev.gatherCopies();
    std::printf("%s\ngrid of %u by %u\n", reinterpret_cast<const char*>(glGetString(GL_RENDERER)), unsigned(side),
                unsigned(side));
    std::printf("%10s %14s %14s\n", "steps", "Jacobi", "CG");

    const auto start = std::chrono::steady_clock::now();
    cb.reset();
    sim.recordRestart(cb);
    dev.submit(compute, cb);
    double jacobi = 1.0, cg = 1.0;
    const uint32_t chunk = iterations / 20 >= 2 ? (iterations / 20) & ~1u : 2;
    for (uint32_t done = 0; done < iterations; done += chunk) {
        cb.reset();
        sim.recordJacobi(cb, chunk);
        sim.recordCg(cb, chunk);
        sim.recordResiduals(cb);
        dev.submit(compute, cb);
        jacobi = sim.residual(0);
        cg = sim.residual(1);
        dev.invalidate();
        std::printf("%10u %14.3e %14.3e\n", unsigned(done + chunk), jacobi, cg);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

    glcb::PassDesc picture;
    picture.width = width;
    picture.height = height;
    cb.reset();
    // The potential of a disc of charge grows with its area: brightest where the largest disc is.
    sim.recordDraw(cb, width, height, brightest > 0.0f ? brightest : 0.004f * float(side) * float(side));
    dev.submit(picture, cb);

    std::vector<unsigned char> pixels(size_t(width) * height * 4);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    const GLenum error = glGetError();
    const uint64_t copies = dev.gatherCopies() - copiesAtStart;
    size_t lit = 0;
    for (size_t i = 0; i < pixels.size(); i += 4) lit += pixels[i] > 40 || pixels[i + 2] > 40 ? 1 : 0;
    std::printf("%.1f ms for %llu Jacobi steps and %llu iterations\ncopies of a gathered array: %llu\n%zu of %d pixels lit\n",
                ms, static_cast<unsigned long long>(sim.jacobiSteps()),
                static_cast<unsigned long long>(sim.cgIterations()), static_cast<unsigned long long>(copies), lit,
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
    if (!(cg < jacobi)) std::fprintf(stderr, "conjugate gradients did not get further than Jacobi\n");
    return error == GL_NO_ERROR && copies == 0 && lit != 0 && cg < jacobi ? 0 : 1;
}
