// Demo: how the race's page paces its two solvers, frame by frame, and how
// it judges a race once conjugate gradients get no further. GL-free: the page
// (race_page.cc) asks it what to record and tells it what came out.
//
// Both solvers start from zero and take two steps a frame until conjugate
// gradients get no further: in 32-bit floats their residual stops falling.
// Then Jacobi goes on alone, as many steps a frame as a frame has time for
// (timed by the steps themselves: a frame's own length is the display's),
// until its residual is within twice theirs or it has taken 400 times the
// steps. Then the race rests for four seconds and starts again.
#pragma once

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <ios>
#include <sstream>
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
    static constexpr double kQuickMs = 4.0;        // steps quicker than this: twice as many fit a 60 Hz frame
    static constexpr double kSlowMs = 10.0;        // steps slower than this: half as many

    // Whether the frame at `now` (ms) starts the race again: the first frame,
    // and the first after a rest of kRestMs. A start resets the pace.
    bool startsAgain(double now) {
        const bool rested = phase_ == Phase::Rest && now - restSince_ >= kRestMs;
        if (started_ && !rested) return false;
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

    // How long a frame's steps took, with the read of their residuals that
    // waits for them. Not the time from one frame to the next: that is the
    // display's, 16.7 ms at 60 Hz however little the steps took. Jacobi alone
    // takes twice the steps after quick ones and half after slow ones,
    // between kSteps and kMostSteps.
    void stepsTook(double ms) {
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
// hundred times further, each residual the device summed is the CPU's of the
// x it left, and the driver raised no error. Else what is wrong.
//
// The residuals are compared to a hundredth of the conjugate gradients' and
// a thousandth of Jacobi's. Where conjugate gradients get no further, their
// residual is the rounding of b - A x itself: on a grid of 256 a side,
// another order of the stencil's four subtractions moves it by up to 1.05e-3
// (Metal's moved it by 9.8e-4), where a fused square in the sum moves it by
// nothing a float shows. Jacobi's, far above that floor, moves by far less.
inline std::string wrong(const Finish& f) {
    const auto sci = [](double v) {  // as printf's %.3e writes it
        std::ostringstream out;
        out << std::scientific << std::setprecision(3) << v;
        return out.str();
    };
    const std::string after = " of b after " + std::to_string(f.iterations);
    if (f.glErrors != 0) return "errors the driver raised: " + std::to_string(f.glErrors);
    if (!(f.cg < 1e-2))
        return "conjugate gradients left " + sci(f.cg) + after + " iterations, not less than a hundredth";
    if (!(f.jacobi < 1.0)) return "Jacobi left " + sci(f.jacobi) + after + " steps: all of it";
    if (!(f.jacobi > 100.0 * f.cg))
        return "Jacobi left " + sci(f.jacobi) + after + " steps, not more than a hundred times what conjugate gradients left (" +
               sci(f.cg) + ")";
    if (!(std::fabs(f.cg - f.cgOnCpu) <= 1e-2 * f.cgOnCpu))
        return "the device's residual of conjugate gradients is " + sci(f.cg) + ", the CPU's of their x " + sci(f.cgOnCpu);
    if (!(std::fabs(f.jacobi - f.jacobiOnCpu) <= 1e-3 * f.jacobiOnCpu))
        return "the device's residual of Jacobi is " + sci(f.jacobi) + ", the CPU's of its x " + sci(f.jacobiOnCpu);
    return "";
}

}  // namespace race
