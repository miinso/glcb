// Demo: how the race's page paces its two solvers, frame by frame, and how
// it judges a race once conjugate gradients get no further. GL-free: the page
// (race_page.cc) asks it what to record and tells it what came out.
//
// Both solvers start from zero and take two steps a frame until conjugate
// gradients get no further: in 32-bit floats their residual stops falling.
// Then Jacobi goes on alone, as many steps a frame as a frame has time for,
// until its residual is within twice theirs or it has taken 400 times the
// steps. Then the race rests for four seconds and starts again.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

namespace race {

enum class Phase { Both, JacobiAlone, Rest };

class Pace {
public:
    static constexpr uint32_t kSteps = 2;          // of each solver a frame, while both run
    static constexpr uint32_t kPatience = 64;      // iterations without a twentieth less residual: no further
    static constexpr uint32_t kMostSteps = 1024;   // Jacobi steps a frame: each has a block in the frame's uniforms
    static constexpr uint32_t kLongest = 400;      // Jacobi alone stops after this many times the iterations
    static constexpr double kRestMs = 4000.0;      // the end of a race stays on the page this long
    static constexpr double kQuickMs = 14.0;       // a frame shorter than this has time for twice the steps
    static constexpr double kSlowMs = 30.0;        // a frame longer than this, for half

    // Whether the frame at `now` (ms) starts the race again: the first frame,
    // and the first after a rest of kRestMs. A start resets the pace.
    bool startsAgain(double now) {
        if (started_ && !(phase_ == Phase::Rest && now - restSince_ >= kRestMs)) return false;
        *this = Pace{};
        started_ = true;
        return true;
    }

    [[nodiscard]] Phase phase() const { return phase_; }
    // Jacobi steps and conjugate gradient iterations to record this frame.
    // Both are even, as race.h takes them.
    [[nodiscard]] uint32_t jacobiSteps() const { return phase_ == Phase::Rest ? 0 : jacobiSteps_; }
    [[nodiscard]] uint32_t cgIterations() const { return phase_ == Phase::Both ? kSteps : 0; }
    // The iterations conjugate gradients took to get no further; 0 while they go on.
    [[nodiscard]] uint64_t cgDoneAt() const { return cgDoneAt_; }

    // How long the frame before took. Jacobi alone takes twice the steps
    // after a quick one and half after a slow one, between kSteps and kMostSteps.
    void frameTook(double ms) {
        if (phase_ != Phase::JacobiAlone) return;
        if (ms < kQuickMs && jacobiSteps_ < kMostSteps) jacobiSteps_ *= 2;
        else if (ms > kSlowMs && jacobiSteps_ > kSteps) jacobiSteps_ /= 2;
    }

    // What a frame's steps came to: the steps of each taken so far, and the
    // residuals |b - A x| / |b| of both, at `now` (ms).
    void after(double now, uint64_t jacobiSteps, double jacobi, uint64_t cgIterations, double cg) {
        if (phase_ == Phase::Both) {
            if (cg < best_ * 0.95) {
                best_ = cg;
                bestAt_ = cgIterations;
            } else if (cgIterations - bestAt_ >= kPatience) {
                cgDoneAt_ = cgIterations;
                phase_ = Phase::JacobiAlone;
            }
        } else if (phase_ == Phase::JacobiAlone && (jacobi <= 2.0 * cg || jacobiSteps >= kLongest * cgDoneAt_)) {
            phase_ = Phase::Rest;
            restSince_ = now;
        }
    }

private:
    bool started_ = false;
    Phase phase_ = Phase::Both;
    uint32_t jacobiSteps_ = kSteps;
    double best_ = 1.0;  // the least the conjugate gradients' residual has been
    uint64_t bestAt_ = 0, cgDoneAt_ = 0;
    double restSince_ = 0.0;
};

// Where a race stood when conjugate gradients got no further.
struct Finish {
    uint64_t iterations = 0;                  // of conjugate gradients, and as many Jacobi steps
    double jacobi = 1.0, cg = 1.0;            // the residuals as the device summed them
    double jacobiOnCpu = 1.0, cgOnCpu = 1.0;  // the same, of the x read back, summed on the CPU
    uint32_t glErrors = 0;
};

// Empty if the race came out as it should: conjugate gradients solved the
// problem to a hundredth (in 32-bit floats a grid of 256 a side gets no
// further than about 5e-4), Jacobi in as many steps moved but stayed a
// hundred times further, each residual the device summed is the CPU's of the x it
// left to a thousandth of itself (a driver may fuse a square into its sum),
// and the driver raised no error. Else what is wrong.
inline std::string wrong(const Finish& f) {
    char said[200];
    if (f.glErrors != 0) {
        std::snprintf(said, sizeof said, "the driver raised %u errors", unsigned(f.glErrors));
    } else if (!(f.cg < 1e-2)) {
        std::snprintf(said, sizeof said, "conjugate gradients left %.3e of b after %llu iterations, not less than a hundredth",
                      f.cg, static_cast<unsigned long long>(f.iterations));
    } else if (!(f.jacobi < 1.0)) {
        std::snprintf(said, sizeof said, "Jacobi left %.3e of b after %llu steps: all of it", f.jacobi,
                      static_cast<unsigned long long>(f.iterations));
    } else if (!(f.jacobi > 100.0 * f.cg)) {
        std::snprintf(said, sizeof said,
                      "Jacobi left %.3e of b after %llu steps, not a hundred times what conjugate gradients left (%.3e)",
                      f.jacobi, static_cast<unsigned long long>(f.iterations), f.cg);
    } else if (!(std::fabs(f.cg - f.cgOnCpu) <= 1e-3 * f.cgOnCpu)) {
        std::snprintf(said, sizeof said, "the device's residual of conjugate gradients is %.3e, the CPU's of their x %.3e",
                      f.cg, f.cgOnCpu);
    } else if (!(std::fabs(f.jacobi - f.jacobiOnCpu) <= 1e-3 * f.jacobiOnCpu)) {
        std::snprintf(said, sizeof said, "the device's residual of Jacobi is %.3e, the CPU's of its x %.3e", f.jacobi,
                      f.jacobiOnCpu);
    } else {
        return "";
    }
    return said;
}

}  // namespace race
