// Unit: demo/race_pace.h, how the race's page paces its three solvers frame
// by frame (all three together, then conjugate gradients without a
// preconditioner alone, then Jacobi alone, then a rest), and how it judges a
// race once the conjugate gradients with Jacobi's preconditioner get no
// further
#include "demo/race_pace.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>

namespace {

using race::Finish;
using race::Medium;
using race::Pace;
using race::Phase;

using Curve = std::function<double(uint64_t)>;

// Frames of all three solvers from where `pace` is, `pace.pcgIterations()` of
// each a frame, with the residuals `pcg(iterations)` of the preconditioned
// conjugate gradients and `others(iterations)` of the other two, until
// `frames` frames have run or the three no longer run together.
uint64_t together(Pace& pace, uint64_t iterations, int frames, const Curve& pcg,
                  const Curve& others = [](uint64_t) { return 1.0; }) {
    for (int f = 0; f < frames && pace.phase() == Phase::Together; ++f) {
        iterations += pace.pcgIterations();
        pace.after(0.0, {iterations, others(iterations)}, {iterations, others(iterations)}, {iterations, pcg(iterations)});
    }
    return iterations;
}

// A pace whose preconditioned conjugate gradients were at a millionth of b
// from their first frame, and so got no further at 66 iterations, and whose
// other two solvers were at `others` all along.
Pace doneAt66(double others) {
    Pace pace;
    pace.startsAgain(0.0);
    together(pace, 0, 1000, [](uint64_t) { return 1e-6; }, [&](uint64_t) { return others; });
    return pace;
}

// Scenario: the first frame starts the race, with two steps of each solver a frame
//   Given a new pace
//   When its first frame comes
//   Then that frame starts the race, the three solvers run together, two steps of each
//   And the next frame does not start it again
TEST(RacePace, TheFirstFrameStartsTheRaceWithTwoStepsOfEach) {
    // Given
    Pace pace;
    // When
    const bool first = pace.startsAgain(0.0);
    // Then
    EXPECT_TRUE(first);
    EXPECT_EQ(pace.phase(), Phase::Together);
    EXPECT_EQ(pace.jacobiSteps(), 2u);
    EXPECT_EQ(pace.cgIterations(), 2u);
    EXPECT_EQ(pace.pcgIterations(), 2u);
    EXPECT_EQ(pace.doneAt(), 0u);
    EXPECT_FALSE(pace.startsAgain(16.0));
}

// Scenario: a race that is running is not started again, however long it runs
//   Given a race that started at 0 ms
//   When a frame comes at 10000 ms while the three run together, and another at 20000 ms while conjugate
//     gradients run alone
//   Then neither starts it again
TEST(RacePace, ARaceThatIsRunningIsNotStartedAgain) {
    // Given
    Pace pace;
    pace.startsAgain(0.0);
    // When
    const bool whileTogether = pace.startsAgain(10000.0);
    together(pace, 0, 1000, [](uint64_t) { return 1e-6; });
    ASSERT_EQ(pace.phase(), Phase::CgAlone);
    const bool whileAlone = pace.startsAgain(20000.0);
    // Then
    EXPECT_FALSE(whileTogether);
    EXPECT_FALSE(whileAlone);
    EXPECT_EQ(pace.phase(), Phase::CgAlone);
}

// Scenario: the preconditioned conjugate gradients go on while their residual keeps falling
//   Given a race that has started
//   When their residual falls by a tenth every frame, for 200 frames
//   Then the three still run together
TEST(RacePace, ThePreconditionedGoOnWhileTheirResidualFalls) {
    // Given
    Pace pace;
    pace.startsAgain(0.0);
    double left = 1.0;
    // When
    together(pace, 0, 200, [&](uint64_t) { return left *= 0.9; });
    // Then
    EXPECT_EQ(pace.phase(), Phase::Together);
    EXPECT_EQ(pace.doneAt(), 0u);
}

// Scenario: preconditioned conjugate gradients that do not lose a twentieth of their residual in 64 iterations get
//   no further
//   Given a race whose preconditioned conjugate gradients lost a tenth of their residual every frame until
//     iteration 200
//   When their residual then stays a hair under that, less than a twentieth under it, iteration after iteration
//   Then the three still run together at iteration 262, and at 264 conjugate gradients without a preconditioner run
//     alone
//   And the preconditioned take no more iterations, having got no further at 264
TEST(RacePace, ThePreconditionedThatLoseNoTwentiethIn64IterationsGetNoFurther) {
    // Given
    Pace pace;
    pace.startsAgain(0.0);
    const auto residual = [](uint64_t iterations) {
        return std::pow(0.9, double(iterations <= 200 ? iterations / 2 : 100)) * (iterations <= 200 ? 1.0 : 0.96);
    };
    uint64_t iterations = together(pace, 0, 100, residual);
    ASSERT_EQ(iterations, 200u);
    // When
    iterations = together(pace, iterations, 31, residual);
    const Phase at262 = pace.phase();
    iterations = together(pace, iterations, 1, residual);
    // Then
    EXPECT_EQ(at262, Phase::Together);
    EXPECT_EQ(iterations, 264u);
    EXPECT_EQ(pace.phase(), Phase::CgAlone);
    EXPECT_EQ(pace.pcgIterations(), 0u);
    EXPECT_EQ(pace.doneAt(), 264u);
}

// Scenario: a solver that took many iterations to its least residual has a quarter as many again to get below it
//   Given a race whose preconditioned conjugate gradients lost a tenth of their residual every frame until
//     iteration 400
//   When their residual then stays where it was, iteration after iteration
//   Then the three still run together at iteration 498, 98 iterations on, where 64 would have ended it
//   And at 500, a quarter of 400 on, the preconditioned have got no further
TEST(RacePace, ASolverThatTookManyIterationsToItsLeastHasAQuarterAsManyAgain) {
    // Given
    Pace pace;
    pace.startsAgain(0.0);
    const auto residual = [](uint64_t iterations) { return std::pow(0.9, double(std::min<uint64_t>(iterations, 400) / 2)); };
    uint64_t iterations = together(pace, 0, 200, residual);
    ASSERT_EQ(iterations, 400u);
    // When
    iterations = together(pace, iterations, 49, residual);
    const Phase at498 = pace.phase();
    iterations = together(pace, iterations, 1, residual);
    // Then
    EXPECT_EQ(at498, Phase::Together);
    EXPECT_EQ(iterations, 500u);
    EXPECT_EQ(pace.phase(), Phase::CgAlone);
    EXPECT_EQ(pace.doneAt(), 500u);
}

// Scenario: a residual that rises before it falls is not one that got no further
//   Given a race whose preconditioned conjugate gradients left 1.5 of b after their first frame
//   When their residual rises by a hundredth a frame to 5 at iteration 700, and then falls by a tenth a frame
//   Then the three still run together at iteration 1000: across the slab a residual rises before it falls
TEST(RacePace, AResidualThatRisesBeforeItFallsIsNotOneThatGotNoFurther) {
    // Given
    Pace pace;
    pace.startsAgain(0.0);
    const auto residual = [](uint64_t iterations) {
        return iterations <= 700 ? 1.5 + 0.005 * double(iterations - 2)
                                 : 5.0 * std::pow(0.9, double(iterations - 700) / 2.0);
    };
    // When
    const uint64_t iterations = together(pace, 0, 500, residual);
    // Then
    EXPECT_EQ(iterations, 1000u);
    EXPECT_EQ(pace.phase(), Phase::Together);
}

// Scenario: a residual that never falls below where it started gets no further after 1024 iterations
//   Given a race whose preconditioned conjugate gradients left 3 of b after their first frame
//   When their residual stays there
//   Then the three still run together at iterations 1022 and 1024, and at 1026 the preconditioned got no further
TEST(RacePace, AResidualThatNeverFallsBelowWhereItStartedGetsNoFurtherAfter1024Iterations) {
    // Given
    Pace pace;
    pace.startsAgain(0.0);
    const auto residual = [](uint64_t) { return 3.0; };
    // When
    uint64_t iterations = together(pace, 0, 511, residual);
    const Phase at1022 = pace.phase();
    iterations = together(pace, iterations, 1, residual);
    const Phase at1024 = pace.phase();
    iterations = together(pace, iterations, 1, residual);
    // Then
    EXPECT_EQ(at1022, Phase::Together);
    EXPECT_EQ(at1024, Phase::Together);
    EXPECT_EQ(iterations, 1026u);
    EXPECT_EQ(pace.doneAt(), 1026u);
}

// Scenario: a residual that is not a number gets no further
//   Given a race whose preconditioned conjugate gradients fell to a thousandth of b at iteration 100
//   When their residual is then not a number, as it is once r.z is zero and the next alpha is 0 / 0
//   Then they got no further at iteration 164, 64 iterations after their least
TEST(RacePace, AResidualThatIsNotANumberGetsNoFurther) {
    // Given
    Pace pace;
    pace.startsAgain(0.0);
    const auto residual = [](uint64_t iterations) {
        return iterations <= 100 ? std::pow(1e-3, double(iterations) / 100.0) : std::numeric_limits<double>::quiet_NaN();
    };
    // When
    const uint64_t iterations = together(pace, 0, 1000, residual);
    // Then
    EXPECT_EQ(iterations, 164u);
    EXPECT_EQ(pace.doneAt(), 164u);
}

// Scenario: preconditioned conjugate gradients that are not a number where they get no further are measured by their least
//   Given a race whose preconditioned conjugate gradients were at a millionth of b from their first frame, and not a
//     number from iteration 40 on
//   And whose other two solvers were at 2e-6 of b all along
//   When the preconditioned get no further, at 66 iterations
//   Then Jacobi goes on alone: the others are within twice the least the preconditioned left
TEST(RacePace, ThePreconditionedThatAreNotANumberWhereTheyGetNoFurtherAreMeasuredByTheirLeast) {
    // Given
    Pace pace;
    pace.startsAgain(0.0);
    const auto residual = [](uint64_t iterations) {
        return iterations < 40 ? 1e-6 : std::numeric_limits<double>::quiet_NaN();
    };
    // When
    const uint64_t iterations = together(pace, 0, 1000, residual, [](uint64_t) { return 2e-6; });
    // Then
    EXPECT_EQ(iterations, 66u);
    EXPECT_EQ(pace.doneAt(), 66u);
    EXPECT_EQ(pace.phase(), Phase::JacobiAlone);
}

// Scenario: once the preconditioned get no further, conjugate gradients without a preconditioner go on alone
//   Given a race whose preconditioned conjugate gradients got no further at a millionth of b
//   And whose conjugate gradients without a preconditioner are at a tenth
//   When the next frame is asked what to record
//   Then it is two iterations of conjugate gradients without a preconditioner, and nothing of the other two
TEST(RacePace, ThenConjugateGradientsWithoutAPreconditionerGoOnAlone) {
    // Given / When
    const Pace pace = doneAt66(0.1);
    // Then
    EXPECT_EQ(pace.phase(), Phase::CgAlone);
    EXPECT_EQ(pace.cgIterations(), 2u);
    EXPECT_EQ(pace.pcgIterations(), 0u);
    EXPECT_EQ(pace.jacobiSteps(), 0u);
}

// Scenario: conjugate gradients already within twice the preconditioned's residual leave Jacobi to go on alone
//   Given a race in vacuum, where Jacobi's preconditioner changes nothing
//   When the preconditioned conjugate gradients get no further at a millionth of b, and the others are there too
//   Then Jacobi goes on alone, two steps a frame
TEST(RacePace, ConjugateGradientsAlreadyWithinTwiceLeaveJacobiToGoOnAlone) {
    // Given / When
    const Pace pace = doneAt66(1e-6);
    // Then
    EXPECT_EQ(pace.phase(), Phase::JacobiAlone);
    EXPECT_EQ(pace.jacobiSteps(), 2u);
    EXPECT_EQ(pace.cgIterations(), 0u);
    EXPECT_EQ(pace.pcgIterations(), 0u);
}

// Scenario: conjugate gradients at exactly twice the preconditioned's residual are within twice it
//   Given a race whose conjugate gradients without a preconditioner, and Jacobi, are at 2e-6 of b from the first frame
//   When the preconditioned conjugate gradients get no further at a millionth of b
//   Then Jacobi goes on alone
TEST(RacePace, ConjugateGradientsAtExactlyTwiceThePreconditionedAreWithinTwice) {
    // Given / When
    const Pace pace = doneAt66(2e-6);
    // Then
    EXPECT_EQ(pace.phase(), Phase::JacobiAlone);
}

// Scenario: conjugate gradients that got no further while the three ran together stop after their first frame alone
//   Given a race whose conjugate gradients without a preconditioner were at a tenth of b from their first frame
//   And whose preconditioned conjugate gradients got no further at 66 iterations
//   When the conjugate gradients take their first frame alone and are still at a tenth, at iteration 68
//   Then Jacobi goes on alone: they had gone 66 iterations without a twentieth less
TEST(RacePace, ConjugateGradientsThatGotNoFurtherTogetherStopAfterTheirFirstFrameAlone) {
    // Given
    Pace pace = doneAt66(0.1);
    ASSERT_EQ(pace.phase(), Phase::CgAlone);
    // When
    pace.after(1000.0, {66, 0.1}, {68, 0.1}, {66, 1e-6});
    // Then
    EXPECT_EQ(pace.phase(), Phase::JacobiAlone);
}

// Scenario: conjugate gradients alone take as many iterations as a frame has time for
//   Given a race in which conjugate gradients without a preconditioner run alone, at two iterations a frame
//   When their iterations and the read that waits for them take 2 ms, six frames running
//   Then their iterations double each frame up to 64, and stay there: an iteration is seven draws
//   And when they then take 20 ms their iterations halve each frame down to 2, and stay there
TEST(RacePace, ConjugateGradientsAloneTakeAsManyIterationsAsAFrameHasTimeFor) {
    // Given
    Pace pace = doneAt66(0.1);
    ASSERT_EQ(pace.cgIterations(), 2u);
    // When / Then
    uint32_t expected = 2;
    for (int f = 0; f < 6; ++f) {
        pace.stepsTook(2.0);
        expected = expected < 64 ? expected * 2 : expected;
        EXPECT_EQ(pace.cgIterations(), expected) << f;
    }
    EXPECT_EQ(pace.cgIterations(), 64u);
    for (int f = 0; f < 6; ++f) pace.stepsTook(20.0);
    EXPECT_EQ(pace.cgIterations(), 2u);
    EXPECT_EQ(pace.jacobiSteps(), 0u);
}

// Scenario: conjugate gradients alone stop where their residual is within twice the preconditioned's
//   Given a race in which conjugate gradients without a preconditioner run alone, the preconditioned having got no
//     further at a millionth of b
//   When their residual is 2.1e-6, and then 2e-6
//   Then they run on after the first, and after the second Jacobi goes on alone, two steps a frame
TEST(RacePace, ConjugateGradientsAloneStopWithinTwiceThePreconditionedResidual) {
    // Given
    Pace pace = doneAt66(0.1);
    // When
    pace.after(1000.0, {66, 0.1}, {500, 2.1e-6}, {66, 1e-6});
    const Phase before = pace.phase();
    pace.after(1016.0, {66, 0.1}, {502, 2e-6}, {66, 1e-6});
    // Then
    EXPECT_EQ(before, Phase::CgAlone);
    EXPECT_EQ(pace.phase(), Phase::JacobiAlone);
    EXPECT_EQ(pace.jacobiSteps(), 2u);
    EXPECT_EQ(pace.cgIterations(), 0u);
}

// Scenario: conjugate gradients alone stop where they get no further themselves
//   Given a race in which conjugate gradients without a preconditioner run alone
//   When their residual is a hundredth at iteration 100 and stays there, far above the preconditioned's
//   Then they run on at iteration 162, and at 164 Jacobi goes on alone
TEST(RacePace, ConjugateGradientsAloneStopWhereTheyGetNoFurther) {
    // Given
    Pace pace = doneAt66(0.1);
    // When
    pace.after(1000.0, {66, 0.1}, {100, 1e-2}, {66, 1e-6});
    pace.after(1016.0, {66, 0.1}, {162, 1e-2}, {66, 1e-6});
    const Phase at162 = pace.phase();
    pace.after(1032.0, {66, 0.1}, {164, 1e-2}, {66, 1e-6});
    // Then
    EXPECT_EQ(at162, Phase::CgAlone);
    EXPECT_EQ(pace.phase(), Phase::JacobiAlone);
}

// Scenario: conjugate gradients alone stop after 16 times the iterations the preconditioned took
//   Given a race whose preconditioned conjugate gradients got no further at 66 iterations
//   When the others, alone, have taken 1054 iterations, and then 1056, their residual still falling
//   Then they run on after the first, and after the second Jacobi goes on alone
TEST(RacePace, ConjugateGradientsAloneStopAfter16TimesTheIterations) {
    // Given
    Pace pace = doneAt66(0.1);
    // When
    pace.after(1000.0, {66, 0.1}, {1054, 0.05}, {66, 1e-6});
    const Phase before = pace.phase();
    pace.after(1016.0, {66, 0.1}, {1056, 0.04}, {66, 1e-6});
    // Then
    EXPECT_EQ(before, Phase::CgAlone);
    EXPECT_EQ(pace.phase(), Phase::JacobiAlone);
}

// Scenario: Jacobi alone takes as many steps as a frame has time for
//   Given a race in which Jacobi runs alone, at two steps a frame
//   When its steps and the read that waits for them take 2 ms, eleven frames running
//   Then its steps double each frame up to 1024, and stay there
//   And when they then take 20 ms its steps halve each frame down to 2, and stay there
//   And steps that take 4 ms or 10 ms, at either end, change nothing: a frame of a 60 Hz display
//     is 16.7 ms however little its steps took, so what is timed is the steps
TEST(RacePace, JacobiAloneTakesAsManyStepsAsAFrameHasTimeFor) {
    // Given
    Pace pace = doneAt66(1e-6);
    ASSERT_EQ(pace.phase(), Phase::JacobiAlone);
    ASSERT_EQ(pace.jacobiSteps(), 2u);
    // When / Then
    uint32_t expected = 2;
    for (int f = 0; f < 11; ++f) {
        pace.stepsTook(2.0);
        expected = expected < 1024 ? expected * 2 : expected;
        EXPECT_EQ(pace.jacobiSteps(), expected) << f;
    }
    EXPECT_EQ(pace.jacobiSteps(), 1024u);
    for (int f = 0; f < 11; ++f) pace.stepsTook(20.0);
    EXPECT_EQ(pace.jacobiSteps(), 2u);
    for (int f = 0; f < 4; ++f) pace.stepsTook(2.0);
    pace.stepsTook(4.0);
    EXPECT_EQ(pace.jacobiSteps(), 32u);
    pace.stepsTook(10.0);
    EXPECT_EQ(pace.jacobiSteps(), 32u);
    EXPECT_EQ(pace.cgIterations(), 0u);
}

// Scenario: while the three run together, the time their steps take does not change them
//   Given a race in which the three solvers run together
//   When their steps take 1 ms and then 100 ms
//   Then each takes two steps a frame all the same
TEST(RacePace, WhileTogetherTheTimeOfAFrameChangesNothing) {
    // Given
    Pace pace;
    pace.startsAgain(0.0);
    // When
    pace.stepsTook(1.0);
    const uint32_t fast = pace.jacobiSteps();
    pace.stepsTook(100.0);
    // Then
    EXPECT_EQ(fast, 2u);
    EXPECT_EQ(pace.jacobiSteps(), 2u);
    EXPECT_EQ(pace.cgIterations(), 2u);
    EXPECT_EQ(pace.pcgIterations(), 2u);
}

// Scenario: Jacobi alone stops where its residual is within twice the preconditioned's
//   Given a race in which the preconditioned conjugate gradients got no further at 1e-6, and Jacobi runs alone
//   When Jacobi's residual is 2.1e-6, and then 2e-6
//   Then it runs on after the first, and the race rests after the second, with nothing to record
TEST(RacePace, JacobiAloneStopsWithinTwiceThePreconditionedResidual) {
    // Given
    Pace pace = doneAt66(1e-6);
    // When
    pace.after(1000.0, {5000, 2.1e-6}, {66, 1e-6}, {66, 1e-6});
    const Phase before = pace.phase();
    pace.after(1016.0, {6000, 2e-6}, {66, 1e-6}, {66, 1e-6});
    // Then
    EXPECT_EQ(before, Phase::JacobiAlone);
    EXPECT_EQ(pace.phase(), Phase::Rest);
    EXPECT_EQ(pace.jacobiSteps(), 0u);
    EXPECT_EQ(pace.cgIterations(), 0u);
    EXPECT_EQ(pace.pcgIterations(), 0u);
}

// Scenario: Jacobi alone stops after 400 times the iterations the preconditioned took
//   Given a race whose preconditioned conjugate gradients got no further at 66 iterations
//   When Jacobi, alone, has taken 26398 steps, and then 26400, its residual still a tenth of b
//   Then it runs on after the first, and the race rests after the second
TEST(RacePace, JacobiAloneStopsAfter400TimesTheIterations) {
    // Given
    Pace pace = doneAt66(1e-6);
    ASSERT_EQ(pace.doneAt(), 66u);
    // When
    pace.after(1000.0, {26398, 0.1}, {66, 1e-6}, {66, 1e-6});
    const Phase before = pace.phase();
    pace.after(1016.0, {26400, 0.1}, {66, 1e-6}, {66, 1e-6});
    // Then
    EXPECT_EQ(before, Phase::JacobiAlone);
    EXPECT_EQ(pace.phase(), Phase::Rest);
}

// Scenario: a rest lasts four seconds, and then the race starts again with the three together
//   Given a race that came to rest at 1000 ms, after Jacobi had run alone at 1024 steps a frame
//   When frames come at 4999 ms and at 5000 ms
//   Then the first does not start it again and the second does
//   And it starts with the three together, two steps of each, and the preconditioned going on
TEST(RacePace, ARestLastsFourSecondsThenTheRaceStartsAgain) {
    // Given
    Pace pace = doneAt66(1e-6);
    for (int f = 0; f < 11; ++f) pace.stepsTook(2.0);
    ASSERT_EQ(pace.jacobiSteps(), 1024u);
    pace.after(1000.0, {9000, 1e-6}, {66, 1e-6}, {66, 1e-6});
    ASSERT_EQ(pace.phase(), Phase::Rest);
    // When
    const bool early = pace.startsAgain(4999.0);
    const bool then = pace.startsAgain(5000.0);
    // Then
    EXPECT_FALSE(early);
    EXPECT_TRUE(then);
    EXPECT_EQ(pace.phase(), Phase::Together);
    EXPECT_EQ(pace.jacobiSteps(), 2u);
    EXPECT_EQ(pace.cgIterations(), 2u);
    EXPECT_EQ(pace.pcgIterations(), 2u);
    EXPECT_EQ(pace.doneAt(), 0u);
    together(pace, 0, 10, [](uint64_t) { return 1e-6; });
    EXPECT_EQ(pace.phase(), Phase::Together);
}

// Scenario: a rest is timed from when it began, whatever the frames during it come to
//   Given a race that came to rest at 1000 ms, Jacobi within twice the preconditioned's residual
//   When a frame at 3000 ms comes to the same residuals
//   Then the race is still at rest, and the frame at 5000 ms starts it again
TEST(RacePace, ARestIsTimedFromWhenItBegan) {
    // Given
    Pace pace = doneAt66(1e-6);
    pace.after(1000.0, {9000, 1e-6}, {66, 1e-6}, {66, 1e-6});
    ASSERT_EQ(pace.phase(), Phase::Rest);
    // When
    pace.after(3000.0, {9000, 1e-6}, {66, 1e-6}, {66, 1e-6});
    // Then
    EXPECT_EQ(pace.phase(), Phase::Rest);
    EXPECT_TRUE(pace.startsAgain(5000.0));
}

// A race across the slab that came out as it should: the preconditioned
// conjugate gradients at a millionth after 300 iterations, the others at a
// tenth, Jacobi at a third, each residual the CPU's of its x.
Finish wellRun() {
    Finish f;
    f.medium = Medium::Slab;
    f.iterations = 300;
    f.pcg = f.pcgOnCpu = 1e-6;
    f.cg = f.cgOnCpu = 0.1;
    f.jacobi = f.jacobiOnCpu = 0.3;
    return f;
}

// Scenario: a race across the slab in which the preconditioned conjugate gradients solved the problem is judged right
//   Given a race across the slab that ended with the preconditioned conjugate gradients at a millionth of b, the
//     others at a tenth and Jacobi at a third, after 300 steps of each
//   And residuals the CPU's of the x read back: both conjugate gradients' to nine thousandths, as at the floor of
//     32-bit floats a driver that orders the stencil's subtractions otherwise leaves it, and Jacobi's to a
//     ten-thousandth
//   When it is judged
//   Then nothing is wrong with it
TEST(RacePace, ARaceAcrossTheSlabInWhichThePreconditionedSolvedIsRight) {
    // Given
    Finish f = wellRun();
    f.pcgOnCpu = 1.009e-6;
    f.cgOnCpu = 0.1009;
    f.jacobiOnCpu = 0.29997;
    // When
    const std::string said = race::wrong(f);
    // Then
    EXPECT_EQ(said, "");
}

// Scenario: a race in vacuum in which both conjugate gradients solved the problem alike is judged right
//   Given a race in vacuum that ended with both conjugate gradients at a millionth of b, within a hundredth of each
//     other, and Jacobi at a third
//   When it is judged
//   Then nothing is wrong with it: in vacuum Jacobi's preconditioner changes nothing
TEST(RacePace, ARaceInVacuumInWhichBothConjugateGradientsSolvedAlikeIsRight) {
    // Given
    Finish f = wellRun();
    f.medium = Medium::Vacuum;
    f.cg = f.cgOnCpu = 1.009e-6;
    // When
    const std::string said = race::wrong(f);
    // Then
    EXPECT_EQ(said, "");
}

// Scenario: each way a race can come out wrong is said
//   Given races that came out right but for one thing
//   When each is judged
//   Then what is wrong is said: an error of the driver; preconditioned conjugate gradients that did not solve;
//     Jacobi only a hundred times behind them, or not moved; across the slab the others only a hundred times
//     behind them, in vacuum the others more than a hundredth from them; either conjugate gradients' residual more
//     than a hundredth off the CPU's of their x, and Jacobi's more than a thousandth off its
TEST(RacePace, EachWayARaceCanComeOutWrongIsSaid) {
    // Given
    Finish errors = wellRun(), unsolved = wellRun(), close = wellRun(), stuck = wellRun(), slab = wellRun(),
           vacuum = wellRun(), pcg = wellRun(), cg = wellRun(), jacobi = wellRun();
    errors.glErrors = 1;
    unsolved.pcg = unsolved.pcgOnCpu = 1e-2;
    close.jacobi = close.jacobiOnCpu = 100.0 * close.pcg;
    stuck.jacobi = stuck.jacobiOnCpu = 1.0;
    slab.cg = slab.cgOnCpu = 100.0 * slab.pcg;
    vacuum.medium = Medium::Vacuum;
    vacuum.cg = vacuum.cgOnCpu = 1.011e-6;
    pcg.pcgOnCpu = 1.011e-6;
    cg.cgOnCpu = 0.1011;
    jacobi.jacobiOnCpu = 0.2997;
    // When / Then
    EXPECT_EQ(race::wrong(errors), "errors the driver raised: 1");
    EXPECT_EQ(race::wrong(unsolved), "conjugate gradients with Jacobi's preconditioner left 1.000e-02 of b after 300 "
                                     "iterations, not less than a hundredth");
    EXPECT_EQ(race::wrong(close), "Jacobi left 1.000e-04 of b after 300 steps, not more than a hundred times what "
                                  "conjugate gradients with Jacobi's preconditioner left (1.000e-06)");
    EXPECT_EQ(race::wrong(stuck), "Jacobi left 1.000e+00 of b after 300 steps: all of it");
    EXPECT_EQ(race::wrong(slab), "across the slab conjugate gradients without a preconditioner left 1.000e-04 of b "
                                 "after 300 iterations, not more than a hundred times what they left with Jacobi's "
                                 "(1.000e-06)");
    EXPECT_EQ(race::wrong(vacuum), "in vacuum conjugate gradients without a preconditioner left 1.011e-06 of b after "
                                   "300 iterations, not what they left with Jacobi's (1.000e-06)");
    EXPECT_EQ(race::wrong(pcg), "the device's residual of conjugate gradients with Jacobi's preconditioner is "
                                "1.000e-06, the CPU's of their x 1.011e-06");
    EXPECT_EQ(race::wrong(cg), "the device's residual of conjugate gradients without a preconditioner is 1.000e-01, the "
                               "CPU's of their x 1.011e-01");
    EXPECT_EQ(race::wrong(jacobi), "the device's residual of Jacobi is 3.000e-01, the CPU's of its x 2.997e-01");
}

}  // namespace
