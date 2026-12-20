// Demo: how the race's page paces its three solvers, frame by frame, and how
// it judges a race once the conjugate gradients with Jacobi's preconditioner
// get no further. GL-free: the page (race_page.cc) asks it what to record and
// tells it what came out.
//
// The three start from zero and take two steps a frame together until the
// preconditioned conjugate gradients get no further: in 32-bit floats their
// residual stops falling. Then the conjugate gradients without a
// preconditioner go on alone, and then Jacobi, each as many steps a frame as
// a frame has time for (timed by the steps themselves: a frame's own length
// is the display's), until its residual is within twice the least the
// preconditioned left or it has taken a set multiple of their iterations.
// Then the race rests for four seconds and starts again.
#pragma once

#include "demo/race_problem.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <ios>
#include <limits>
#include <sstream>
#include <string>

namespace race {

enum class Phase { Together, CgAlone, JacobiAlone, Rest };

// Where one solver stands after a frame: the steps it has taken so far, and
// the residual |b - A x| / |b| of the x they left.
struct Standing {
    uint64_t steps = 0;
    double residual = 1.0;
};

class Pace {
public:
    static constexpr uint32_t kSteps = 2;             // of each solver a frame, while the three run together
    static constexpr uint32_t kPatience = 64;         // iterations without a twentieth less residual, at least: no further
    static constexpr uint32_t kPatienceAbove = 1024;  // the same, while the residual has not been below 1
    static constexpr uint32_t kMostSteps = 1024;      // Jacobi steps a frame: each has a block in the frame's uniforms
    static constexpr uint32_t kMostIterations = 64;   // conjugate gradient iterations a frame: each is seven draws
    static constexpr uint32_t kCgLongest = 16;        // conjugate gradients alone stop after this many times the iterations
    static constexpr uint32_t kLongest = 400;         // Jacobi alone stops after this many times the iterations
    static constexpr double kRestMs = 4000.0;         // the end of a race stays on the page this long
    static constexpr double kQuickMs = 4.0;           // steps quicker than this: twice as many fit a 60 Hz frame
    static constexpr double kSlowMs = 10.0;           // steps slower than this: half as many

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
    // Jacobi steps, and iterations of conjugate gradients without a
    // preconditioner and with Jacobi's, to record this frame. All are even,
    // as race.h takes them.
    [[nodiscard]] uint32_t jacobiSteps() const {
        return phase_ == Phase::Together ? kSteps : phase_ == Phase::JacobiAlone ? steps_ : 0;
    }
    [[nodiscard]] uint32_t cgIterations() const {
        return phase_ == Phase::Together ? kSteps : phase_ == Phase::CgAlone ? steps_ : 0;
    }
    [[nodiscard]] uint32_t pcgIterations() const { return phase_ == Phase::Together ? kSteps : 0; }
    // The iterations the preconditioned conjugate gradients took to get no
    // further; 0 while they go on.
    [[nodiscard]] uint64_t doneAt() const { return doneAt_; }

    // How long a frame's steps took, with the read of their residuals that
    // waits for them. Not the time from one frame to the next: that is the
    // display's, 16.7 ms at 60 Hz however little the steps took. A solver
    // alone takes twice the steps after quick ones and half after slow ones,
    // between kSteps and kMostIterations or kMostSteps.
    void stepsTook(double ms) {
        if (phase_ != Phase::CgAlone && phase_ != Phase::JacobiAlone) return;
        const uint32_t most = phase_ == Phase::CgAlone ? kMostIterations : kMostSteps;
        if (ms < kQuickMs && steps_ < most) steps_ *= 2;
        else if (ms > kSlowMs && steps_ > kSteps) steps_ /= 2;
    }

    // Where each solver stands after a frame's steps, at `now` (ms).
    void after(double now, const Standing& jacobi, const Standing& cg, const Standing& pcg) {
        if (phase_ == Phase::Together) {
            cgProgress_.noFurther(cg);
            if (!pcgProgress_.noFurther(pcg)) return;
            doneAt_ = pcg.steps;
            target_ = pcgProgress_.least;  // their residual may no longer be a number
            steps_ = kSteps;
            phase_ = cg.residual <= 2.0 * target_ ? Phase::JacobiAlone : Phase::CgAlone;
        } else if (phase_ == Phase::CgAlone) {
            const bool noFurther = cgProgress_.noFurther(cg);
            if (cg.residual <= 2.0 * target_ || noFurther || cg.steps >= kCgLongest * doneAt_) {
                steps_ = kSteps;
                phase_ = Phase::JacobiAlone;
            }
        } else if (phase_ == Phase::JacobiAlone && (jacobi.residual <= 2.0 * target_ || jacobi.steps >= kLongest * doneAt_)) {
            phase_ = Phase::Rest;
            restSince_ = now;
        }
    }

private:
    // When a solver's residual got no further: it has gone a quarter again
    // of the iterations that took it to the least it has been, and at least
    // kPatience, without falling a twentieth below that least. Across the
    // slab the conjugate gradients without a preconditioner fall in steps: on
    // a grid of 256 a side, 80 iterations without a twentieth less after
    // 1266, far above where they get to. A residual may rise before it falls
    // (it does across the slab), so until that least is below 1, where every
    // solver starts, it has kPatienceAbove. A residual that is not a number
    // never falls: once r.z is zero the next alpha is 0 / 0.
    struct Progress {
        double least = std::numeric_limits<double>::infinity();
        uint64_t at = 0;
        bool noFurther(const Standing& s) {
            if (s.residual < least * 0.95) {
                least = s.residual;
                at = s.steps;
                return false;
            }
            const uint64_t patience = least < 1.0 ? std::max<uint64_t>(kPatience, at / 4) : kPatienceAbove;
            return s.steps - at >= patience;
        }
    };

    bool started_ = false;
    Phase phase_ = Phase::Together;
    uint32_t steps_ = kSteps;  // a frame, of the solver that runs alone
    Progress pcgProgress_, cgProgress_;
    uint64_t doneAt_ = 0;
    double target_ = 0.0;  // the least residual of the preconditioned, once they got no further
    double restSince_ = 0.0;
};

// Where a race stood when the preconditioned conjugate gradients got no further.
struct Finish {
    Medium medium = Medium::Vacuum;
    uint64_t iterations = 0;                                    // of each conjugate gradients, and as many Jacobi steps
    double jacobi = 1.0, cg = 1.0, pcg = 1.0;                   // the residuals as the device summed them
    double jacobiOnCpu = 1.0, cgOnCpu = 1.0, pcgOnCpu = 1.0;  // the same, of the x read back, summed on the CPU
    uint32_t glErrors = 0;
};

// Empty if the race came out as it should: the preconditioned conjugate
// gradients solved the problem to a hundredth (in 32-bit floats a grid of 256
// a side gets no further than about 5e-4); Jacobi in as many steps moved but
// stayed a hundred times further; the conjugate gradients without a
// preconditioner stayed a hundred times further across the slab, and in
// vacuum, where Jacobi's preconditioner changes nothing, came to the same;
// each residual the device summed is the CPU's of the x it left; and the
// driver raised no error. Else what is wrong.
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
    const std::string withJacobis = "conjugate gradients with Jacobi's preconditioner";
    const std::string without = "conjugate gradients without a preconditioner";
    if (f.glErrors != 0) return "errors the driver raised: " + std::to_string(f.glErrors);
    if (!(f.pcg < 1e-2)) return withJacobis + " left " + sci(f.pcg) + after + " iterations, not less than a hundredth";
    if (!(f.jacobi < 1.0)) return "Jacobi left " + sci(f.jacobi) + after + " steps: all of it";
    if (!(f.jacobi > 100.0 * f.pcg))
        return "Jacobi left " + sci(f.jacobi) + after + " steps, not more than a hundred times what " + withJacobis +
               " left (" + sci(f.pcg) + ")";
    if (f.medium == Medium::Slab && !(f.cg > 100.0 * f.pcg))
        return "across the slab " + without + " left " + sci(f.cg) + after +
               " iterations, not more than a hundred times what they left with Jacobi's (" + sci(f.pcg) + ")";
    if (f.medium == Medium::Vacuum && !(std::fabs(f.cg - f.pcg) <= 1e-2 * f.pcg))
        return "in vacuum " + without + " left " + sci(f.cg) + after + " iterations, not what they left with Jacobi's (" +
               sci(f.pcg) + ")";
    if (!(std::fabs(f.pcg - f.pcgOnCpu) <= 1e-2 * f.pcgOnCpu))
        return "the device's residual of " + withJacobis + " is " + sci(f.pcg) + ", the CPU's of their x " + sci(f.pcgOnCpu);
    if (!(std::fabs(f.cg - f.cgOnCpu) <= 1e-2 * f.cgOnCpu))
        return "the device's residual of " + without + " is " + sci(f.cg) + ", the CPU's of their x " + sci(f.cgOnCpu);
    if (!(std::fabs(f.jacobi - f.jacobiOnCpu) <= 1e-3 * f.jacobiOnCpu))
        return "the device's residual of Jacobi is " + sci(f.jacobi) + ", the CPU's of its x " + sci(f.jacobiOnCpu);
    return "";
}

}  // namespace race
