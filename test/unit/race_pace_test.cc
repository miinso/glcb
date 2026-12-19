// Unit: demo/race_pace.h, how the race's page paces the two solvers frame by
// frame (both, then Jacobi alone, then a rest), and how it judges a race once
// conjugate gradients get no further
#include "demo/race_pace.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace {

using race::Finish;
using race::Pace;
using race::Phase;

// Frames of both solvers from where `pace` is, `pace.cgIterations()` of each
// a frame, with the conjugate gradients' residual `cg(iterations)` and
// Jacobi's 1, until `frames` frames have run or Jacobi runs alone.
template <class Residual>
uint64_t bothRun(Pace& pace, uint64_t iterations, int frames, Residual cg) {
    for (int f = 0; f < frames && pace.phase() == Phase::Both; ++f) {
        iterations += pace.cgIterations();
        pace.after(0.0, iterations, 1.0, iterations, cg(iterations));
    }
    return iterations;
}

// Scenario: the first frame starts the race, with two steps of each solver a frame
//   Given a new pace
//   When its first frame comes
//   Then that frame starts the race, both solvers run, two steps of each
//   And the next frame does not start it again
TEST(RacePace, TheFirstFrameStartsTheRaceWithTwoStepsOfEach) {
    // Given
    Pace pace;
    // When
    const bool first = pace.startsAgain(0.0);
    // Then
    EXPECT_TRUE(first);
    EXPECT_EQ(pace.phase(), Phase::Both);
    EXPECT_EQ(pace.jacobiSteps(), 2u);
    EXPECT_EQ(pace.cgIterations(), 2u);
    EXPECT_EQ(pace.cgDoneAt(), 0u);
    EXPECT_FALSE(pace.startsAgain(16.0));
}

// Scenario: a race that is running is not started again, however long it runs
//   Given a race that started at 0 ms
//   When a frame comes at 10000 ms while both solvers run, and another at 20000 ms while Jacobi runs alone
//   Then neither starts it again
TEST(RacePace, ARaceThatIsRunningIsNotStartedAgain) {
    // Given
    Pace pace;
    pace.startsAgain(0.0);
    // When
    const bool whileBoth = pace.startsAgain(10000.0);
    bothRun(pace, 0, 1000, [](uint64_t) { return 1e-6; });
    ASSERT_EQ(pace.phase(), Phase::JacobiAlone);
    const bool whileAlone = pace.startsAgain(20000.0);
    // Then
    EXPECT_FALSE(whileBoth);
    EXPECT_FALSE(whileAlone);
    EXPECT_EQ(pace.phase(), Phase::JacobiAlone);
}

// Scenario: conjugate gradients go on while their residual keeps falling
//   Given a race that has started
//   When the conjugate gradients' residual falls by a tenth every frame, for 200 frames
//   Then both solvers still run
TEST(RacePace, ConjugateGradientsGoOnWhileTheirResidualFalls) {
    // Given
    Pace pace;
    pace.startsAgain(0.0);
    double left = 1.0;
    // When
    bothRun(pace, 0, 200, [&](uint64_t) { return left *= 0.9; });
    // Then
    EXPECT_EQ(pace.phase(), Phase::Both);
    EXPECT_EQ(pace.cgDoneAt(), 0u);
}

// Scenario: conjugate gradients that do not lose a twentieth of their residual in 64 iterations get no further
//   Given a race whose conjugate gradients lost a tenth of their residual every frame until iteration 200
//   When their residual then stays a hair under that, less than a twentieth under it, iteration after iteration
//   Then both still run at iteration 262, and at 264 Jacobi runs alone
//   And the conjugate gradients take no more iterations, having got no further at 264
TEST(RacePace, ConjugateGradientsThatLoseNoTwentiethIn64IterationsGetNoFurther) {
    // Given
    Pace pace;
    pace.startsAgain(0.0);
    const auto residual = [](uint64_t iterations) {
        return std::pow(0.9, double(iterations <= 200 ? iterations / 2 : 100)) * (iterations <= 200 ? 1.0 : 0.96);
    };
    uint64_t iterations = bothRun(pace, 0, 100, residual);
    ASSERT_EQ(iterations, 200u);
    // When
    iterations = bothRun(pace, iterations, 31, residual);
    const Phase at262 = pace.phase();
    iterations = bothRun(pace, iterations, 1, residual);
    // Then
    EXPECT_EQ(at262, Phase::Both);
    EXPECT_EQ(iterations, 264u);
    EXPECT_EQ(pace.phase(), Phase::JacobiAlone);
    EXPECT_EQ(pace.cgIterations(), 0u);
    EXPECT_EQ(pace.cgDoneAt(), 264u);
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
    Pace pace;
    pace.startsAgain(0.0);
    bothRun(pace, 0, 1000, [](uint64_t) { return 1e-6; });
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
}

// Scenario: while both run, the time their steps take does not change them
//   Given a race in which both solvers run
//   When their steps take 1 ms and then 100 ms
//   Then Jacobi takes two steps a frame all the same
TEST(RacePace, WhileBothRunTheTimeOfAFrameChangesNothing) {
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
}

// Scenario: Jacobi alone stops where its residual is within twice the conjugate gradients'
//   Given a race in which conjugate gradients got no further at 1e-6, and Jacobi runs alone
//   When Jacobi's residual is 2.1e-6, and then 2e-6
//   Then it runs on after the first, and the race rests after the second
TEST(RacePace, JacobiAloneStopsWithinTwiceTheConjugateGradientsResidual) {
    // Given
    Pace pace;
    pace.startsAgain(0.0);
    const uint64_t iterations = bothRun(pace, 0, 1000, [](uint64_t) { return 1e-6; });
    ASSERT_EQ(pace.phase(), Phase::JacobiAlone);
    // When
    pace.after(1000.0, 5000, 2.1e-6, iterations, 1e-6);
    const Phase before = pace.phase();
    pace.after(1016.0, 6000, 2e-6, iterations, 1e-6);
    // Then
    EXPECT_EQ(before, Phase::JacobiAlone);
    EXPECT_EQ(pace.phase(), Phase::Rest);
    EXPECT_EQ(pace.jacobiSteps(), 0u);
    EXPECT_EQ(pace.cgIterations(), 0u);
}

// Scenario: Jacobi alone stops after 400 times the iterations conjugate gradients took
//   Given a race whose conjugate gradients were at 1e-6 from their first frame and so got no further at 66 iterations
//   When Jacobi, alone, has taken 26398 steps, and then 26400, its residual still a tenth of b
//   Then it runs on after the first, and the race rests after the second
TEST(RacePace, JacobiAloneStopsAfter400TimesTheIterations) {
    // Given
    Pace pace;
    pace.startsAgain(0.0);
    const uint64_t iterations = bothRun(pace, 0, 1000, [](uint64_t) { return 1e-6; });
    ASSERT_EQ(pace.cgDoneAt(), 66u);
    // When
    pace.after(1000.0, 26398, 0.1, iterations, 1e-6);
    const Phase before = pace.phase();
    pace.after(1016.0, 26400, 0.1, iterations, 1e-6);
    // Then
    EXPECT_EQ(before, Phase::JacobiAlone);
    EXPECT_EQ(pace.phase(), Phase::Rest);
}

// Scenario: a rest lasts four seconds, and then the race starts again from both
//   Given a race that came to rest at 1000 ms, after Jacobi had run alone at 1024 steps a frame
//   When frames come at 4999 ms and at 5000 ms
//   Then the first does not start it again and the second does
//   And it starts with both solvers, two steps of each, and the conjugate gradients going on
TEST(RacePace, ARestLastsFourSecondsThenTheRaceStartsAgain) {
    // Given
    Pace pace;
    pace.startsAgain(0.0);
    const uint64_t iterations = bothRun(pace, 0, 1000, [](uint64_t) { return 1e-6; });
    for (int f = 0; f < 11; ++f) pace.stepsTook(2.0);
    ASSERT_EQ(pace.jacobiSteps(), 1024u);
    pace.after(1000.0, 9000, 1e-6, iterations, 1e-6);
    ASSERT_EQ(pace.phase(), Phase::Rest);
    // When
    const bool early = pace.startsAgain(4999.0);
    const bool then = pace.startsAgain(5000.0);
    // Then
    EXPECT_FALSE(early);
    EXPECT_TRUE(then);
    EXPECT_EQ(pace.phase(), Phase::Both);
    EXPECT_EQ(pace.jacobiSteps(), 2u);
    EXPECT_EQ(pace.cgIterations(), 2u);
    EXPECT_EQ(pace.cgDoneAt(), 0u);
    bothRun(pace, 0, 10, [](uint64_t) { return 1e-6; });
    EXPECT_EQ(pace.phase(), Phase::Both);
}

// Scenario: a rest is timed from when it began, whatever the frames during it come to
//   Given a race that came to rest at 1000 ms, Jacobi within twice the conjugate gradients' residual
//   When a frame at 3000 ms comes to the same residuals
//   Then the race is still at rest, and the frame at 5000 ms starts it again
TEST(RacePace, ARestIsTimedFromWhenItBegan) {
    // Given
    Pace pace;
    pace.startsAgain(0.0);
    const uint64_t iterations = bothRun(pace, 0, 1000, [](uint64_t) { return 1e-6; });
    pace.after(1000.0, 9000, 1e-6, iterations, 1e-6);
    ASSERT_EQ(pace.phase(), Phase::Rest);
    // When
    pace.after(3000.0, 9000, 1e-6, iterations, 1e-6);
    // Then
    EXPECT_EQ(pace.phase(), Phase::Rest);
    EXPECT_TRUE(pace.startsAgain(5000.0));
}

// A race that came out as it should: conjugate gradients at a millionth after
// 300 iterations, Jacobi at a third, both residuals the CPU's of their x.
Finish wellRun() {
    Finish f;
    f.iterations = 300;
    f.cg = f.cgOnCpu = 1e-6;
    f.jacobi = f.jacobiOnCpu = 0.3;
    return f;
}

// Scenario: a race in which conjugate gradients solved the problem and Jacobi did not is judged right
//   Given a race that ended with conjugate gradients at a millionth of b and Jacobi at a third, after 300 steps of each
//   And residuals the CPU's of the x read back: the conjugate gradients' to nine thousandths, as at the floor of
//     32-bit floats a driver that orders the stencil's subtractions otherwise leaves it, and Jacobi's to a
//     ten-thousandth
//   When it is judged
//   Then nothing is wrong with it
TEST(RacePace, ARaceInWhichConjugateGradientsSolvedIsRight) {
    // Given
    Finish f = wellRun();
    f.cgOnCpu = 1.009e-6;
    f.jacobiOnCpu = 0.29997;
    // When
    const std::string said = race::wrong(f);
    // Then
    EXPECT_EQ(said, "");
}

// Scenario: each way a race can come out wrong is said
//   Given races that came out right but for one thing
//   When each is judged
//   Then what is wrong is said: an error of the driver, conjugate gradients that did not solve, Jacobi only a
//     hundred times behind or not moved, the conjugate gradients' residual more than a hundredth off the CPU's of
//     their x, and Jacobi's more than a thousandth off its
TEST(RacePace, EachWayARaceCanComeOutWrongIsSaid) {
    // Given
    Finish errors = wellRun(), unsolved = wellRun(), close = wellRun(), stuck = wellRun(), cg = wellRun(),
           jacobi = wellRun();
    errors.glErrors = 1;
    unsolved.cg = unsolved.cgOnCpu = 1e-2;
    close.jacobi = close.jacobiOnCpu = 100.0 * close.cg;
    stuck.jacobi = stuck.jacobiOnCpu = 1.0;
    cg.cgOnCpu = 1.011e-6;
    jacobi.jacobiOnCpu = 0.2997;
    // When / Then
    EXPECT_EQ(race::wrong(errors), "errors the driver raised: 1");
    EXPECT_EQ(race::wrong(unsolved),
              "conjugate gradients left 1.000e-02 of b after 300 iterations, not less than a hundredth");
    EXPECT_EQ(race::wrong(close), "Jacobi left 1.000e-04 of b after 300 steps, not more than a hundred times what "
                                  "conjugate gradients left (1.000e-06)");
    EXPECT_EQ(race::wrong(stuck), "Jacobi left 1.000e+00 of b after 300 steps: all of it");
    EXPECT_EQ(race::wrong(cg), "the device's residual of conjugate gradients is 1.000e-06, the CPU's of their x 1.011e-06");
    EXPECT_EQ(race::wrong(jacobi), "the device's residual of Jacobi is 3.000e-01, the CPU's of its x 2.997e-01");
}

}  // namespace
