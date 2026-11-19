// Feature: the solve stories on a real GLES 3.0 driver with WebGL2's rules
// on. A Poisson problem is taken through Jacobi steps and through conjugate
// gradient iterations whose vectors and scalars all stay on the device: the
// dot products are reductions, and their one-element results are gathered by
// the kernels that need them. What the device leaves is held against the
// CPU's solve (bench/solve.h).
#include "bench/solvers.h"

#include "bench/solve.h"
#include "glcb/angle.h"
#include "test/real_gl/headless.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using bench::kSolveSteps;
using bench::Solver;

// How many elements of the two do not have the same bits.
size_t differing(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size()) return std::max(got.size(), want.size());
    size_t wrong = 0;
    for (size_t i = 0; i < want.size(); ++i) wrong += std::memcmp(&got[i], &want[i], sizeof(float)) != 0;
    return wrong;
}

// The largest |b - A x| over the grid, in doubles: infinite if an element of
// x is not a number, which no comparison would notice.
double residual(const std::vector<float>& x) {
    const uint32_t n = uint32_t(x.size()), side = bench::sideOf(n);
    double worst = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) return std::numeric_limits<double>::infinity();
        const uint32_t col = i % side, row = i / side;
        double ax = 4.0 * double(x[i]);
        if (col > 0) ax -= double(x[i - 1]);
        if (col < side - 1) ax -= double(x[i + 1]);
        if (row > 0) ax -= double(x[i - side]);
        if (row < side - 1) ax -= double(x[i + side]);
        worst = std::max(worst, std::fabs(double(bench::rightHandSide(i)) - ax));
    }
    return worst;
}

class Solvers : public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_TRUE(context_.ok()) << context_.error();
        ASSERT_TRUE(dev_.profile().floatTargets);
    }
    // `solves` solves of the stage, submitted in one pass, after `done` that it has run before.
    void solve(const bench::SolveStage& stage, uint32_t solves, uint32_t done = 0) {
        glcb::CommandBuffer cb(dev_.caps().uboAlign);
        bench::record(cb, stage, done, solves);
        submit(cb);
    }
    void submit(const glcb::CommandBuffer& cb) {
        glcb::PassDesc pass;
        pass.raster = false;
        dev_.submit(pass, cb);
    }
    realgl::Headless context_{/*webglCompatible=*/true, 64, 64};
    glcb::Device dev_{glcb::angle::api([](const char* name) { return eglGetProcAddress(name); })};
};

// Scenario: a solve by Jacobi on the device is the CPU's, to the bit
//   Given a Poisson problem on a grid of 128 by 128, its right-hand side in no pattern
//   When one solve is submitted: x set to zero, then 16 steps as one repeated dispatch between two arrays
//   Then every element of x has the bits of the same 16 steps on the CPU, and the solve is judged right
//   And no gathered array was copied, and the driver raised no error
TEST_F(Solvers, ASolveByJacobiIsTheCpusToTheBit) {
    // Given
    const uint32_t n = 128 * 128;
    const bench::SolveStage stage = bench::solveStage(dev_, Solver::Relax, n);
    ASSERT_TRUE(stage.ok()) << stage.why;
    // When
    solve(stage, 1);
    const std::vector<float> x = bench::solution(dev_, stage);
    // Then
    EXPECT_EQ(differing(x, bench::relaxed(n, kSolveSteps)), 0u) << "of " << n << " elements";
    EXPECT_EQ(bench::judgeSolve(dev_, stage, 0).wrong, "");
    EXPECT_EQ(dev_.gatherCopies(), 0u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: a solve by conjugate gradients on the device follows the CPU's
//   Given the same problem on a grid of 128 by 128
//   When one solve is submitted in one pass: x, r and p set from b, then 16 iterations, their dot products
//     reduced on the device and their scalars gathered from the one element each reduction ends in
//   Then every element of x has the bits of the CPU's x after 16 iterations of the same arithmetic,
//     in which a product is rounded to a float before it is added, as this tier's driver does
//   And the solve is judged right, with nothing off
//   And nothing was copied between a buffer and a texture on the way, and the driver raised no error
TEST_F(Solvers, ASolveByConjugateGradientsFollowsTheCpus) {
    // Given
    const uint32_t n = 128 * 128;
    const bench::SolveStage stage = bench::solveStage(dev_, Solver::Cg, n);
    ASSERT_TRUE(stage.ok()) << stage.why;
    // When
    solve(stage, 1);
    const std::vector<float> x = bench::solution(dev_, stage);
    // Then
    EXPECT_EQ(differing(x, bench::conjugate(n, kSolveSteps)), 0u) << "of " << n << " elements";
    const bench::Drift drift = bench::judgeSolve(dev_, stage, 0);
    EXPECT_EQ(drift.wrong, "");
    EXPECT_EQ(drift.off, 0u);
    EXPECT_EQ(dev_.gatherCopies(), 0u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: every solve of a run starts again from zero
//   Given either solver on a grid of 32 by 32
//   When three solves are submitted in one pass
//   Then x is what one solve leaves, to the bit: the second and third did not go on from the first
TEST_F(Solvers, EverySolveOfARunStartsAgainFromZero) {
    for (const Solver solver : {Solver::Relax, Solver::Cg}) {
        // Given
        const uint32_t n = 1024;
        const bench::SolveStage stage = bench::solveStage(dev_, solver, n);
        ASSERT_TRUE(stage.ok()) << stage.why;
        // When
        solve(stage, 3);
        const std::vector<float> x = bench::solution(dev_, stage);
        // Then
        EXPECT_EQ(differing(x, bench::solved(solver, n, kSolveSteps)), 0u) << bench::name(solver);
        EXPECT_NE(differing(x, bench::solved(solver, n, 3 * kSolveSteps)), 0u) << bench::name(solver);
        EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    }
}

// Scenario: a solve is held to the steps it took
//   Given either solver on a grid of 32 by 32, after one solve
//   When the solve is judged against a CPU that takes one step more
//   Then it is wrong
TEST_F(Solvers, ASolveIsHeldToTheStepsItTook) {
    for (const Solver solver : {Solver::Relax, Solver::Cg}) {
        // Given
        const bench::SolveStage stage = bench::solveStage(dev_, solver, 1024);
        ASSERT_TRUE(stage.ok()) << stage.why;
        solve(stage, 1);
        // When
        const bench::Drift right = bench::judgeSolve(dev_, stage, 0);
        const bench::Drift oneMore = bench::judgeSolve(dev_, stage, 1);
        // Then
        EXPECT_EQ(right.wrong, "") << bench::name(solver);
        EXPECT_NE(oneMore.wrong, "") << bench::name(solver);
    }
}

// Scenario: a run is held to the solves it took
//   Given either solver on a grid of 32 by 32, after three solves in one pass: 48 steps
//   When the run is judged for 48 steps, and for 64, and for 48 expecting a solve more
//   Then 48 is right: every restart added 1 to every element of the tally
//   And the other two name the tally's count, 3, and the 4 they expected
TEST_F(Solvers, ARunIsHeldToTheSolvesItTook) {
    for (const Solver solver : {Solver::Relax, Solver::Cg}) {
        // Given
        const bench::SolveStage stage = bench::solveStage(dev_, solver, 1024);
        ASSERT_TRUE(stage.ok()) << stage.why;
        solve(stage, 3);
        // When
        const std::string ran = bench::mistallied(dev_, stage, 3 * kSolveSteps, 0);
        const std::string claimed = bench::mistallied(dev_, stage, 4 * kSolveSteps, 0);
        const std::string oneMore = bench::mistallied(dev_, stage, 3 * kSolveSteps, 1);
        // Then
        EXPECT_EQ(ran, "") << bench::name(solver);
        EXPECT_EQ(claimed, "over 64 steps element 0 of the tally counts 3 solves, not 4") << bench::name(solver);
        EXPECT_EQ(oneMore, "over 48 steps element 0 of the tally counts 3 solves, not 4") << bench::name(solver);
        EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    }
}

// Scenario: the solves of one pass carry on from those of the pass before
//   Given either solver on a grid of 32 by 32, after one solve in a pass of its own
//   When two more are submitted in a second pass, recorded as the second and third
//   Then the tally counts three solves, and x is what one solve leaves
TEST_F(Solvers, TheSolvesOfOnePassCarryOnFromThoseOfThePassBefore) {
    for (const Solver solver : {Solver::Relax, Solver::Cg}) {
        // Given
        const uint32_t n = 1024;
        const bench::SolveStage stage = bench::solveStage(dev_, solver, n);
        ASSERT_TRUE(stage.ok()) << stage.why;
        solve(stage, 1);
        // When
        solve(stage, 2, /*done=*/1);
        // Then
        EXPECT_EQ(bench::mistallied(dev_, stage, 3 * kSolveSteps, 0), "") << bench::name(solver);
        EXPECT_EQ(bench::judgeSolve(dev_, stage, 0).wrong, "") << bench::name(solver);
        EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    }
}

// Scenario: a solve is held to the copies the device made, which are none
//   Given either solver on a grid of 32 by 32, after two solves: 32 steps
//   When its copies are judged, and then judged expecting one
//   Then nothing is said at first
//   And expecting one names the device's count: none
TEST_F(Solvers, ASolveIsHeldToTheCopiesTheDeviceMade) {
    for (const Solver solver : {Solver::Relax, Solver::Cg}) {
        // Given
        const bench::SolveStage stage = bench::solveStage(dev_, solver, 1024);
        ASSERT_TRUE(stage.ok()) << stage.why;
        solve(stage, 2);
        // When
        const std::string ran = bench::miscopied(dev_, stage, 2 * kSolveSteps, 0);
        const std::string oneMore = bench::miscopied(dev_, stage, 2 * kSolveSteps, 1);
        // Then
        EXPECT_EQ(ran, "") << bench::name(solver);
        EXPECT_EQ(oneMore, "over 32 steps the device copied a gathered array into its texture 0 times, not 1");
        EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    }
}

// Scenario: a part of an iteration taken again leaves the solve as it was, and is drawn
//   Given conjugate gradients on a grid of 64 by 64, after one plain solve
//   When another solve is submitted for each of the five parts, that part taken twice more in every iteration
//   Then every such solve leaves the bits of the plain one in x
//   And the device drew the plain solve's dispatches and the part's own, 32 times
//   And the run is judged to have drawn what it called for, and the driver raised no error
TEST_F(Solvers, APartTakenAgainLeavesTheSolveAsItWasAndIsDrawn) {
    // Given
    const uint32_t n = 64 * 64;
    const bench::SolveStage stage = bench::solveStage(dev_, Solver::Cg, n);
    ASSERT_TRUE(stage.ok()) << stage.why;
    solve(stage, 1);
    const std::vector<float> plain = bench::solution(dev_, stage);
    const uint64_t aSolve = dev_.dispatches();
    ASSERT_EQ(aSolve, bench::draws(Solver::Cg, n, kSolveSteps));
    uint32_t done = 1;
    for (const bench::Part part : bench::kParts) {
        // When
        const bench::Again again{part, 2};
        const uint64_t before = dev_.dispatches();
        glcb::CommandBuffer cb(dev_.caps().uboAlign);
        bench::record(cb, stage, done++, 1, again);
        submit(cb);
        const std::vector<float> x = bench::solution(dev_, stage);
        dev_.invalidate();
        // Then
        EXPECT_EQ(differing(x, plain), 0u) << bench::name(part);
        EXPECT_EQ(dev_.dispatches() - before, aSolve + 32u * bench::draws(part, n)) << bench::name(part);
        EXPECT_EQ(dev_.dispatches() - before, bench::draws(Solver::Cg, n, kSolveSteps, again)) << bench::name(part);
        EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    }
}

// Scenario: a run is held to the dispatches the device drew
//   Given either solver on a grid of 32 by 32, after two solves: 32 steps
//   When its dispatches are judged, and then judged expecting one more
//   Then nothing is said at first
//   And expecting one more names both counts: 34 and 35 for Jacobi, 230 and 231 for conjugate gradients
TEST_F(Solvers, ARunIsHeldToTheDispatchesTheDeviceDrew) {
    for (const Solver solver : {Solver::Relax, Solver::Cg}) {
        // Given
        const uint64_t before = dev_.dispatches();
        const bench::SolveStage stage = bench::solveStage(dev_, solver, 1024);
        ASSERT_TRUE(stage.ok()) << stage.why;
        solve(stage, 2);
        // When
        const uint64_t drew = dev_.dispatches() - before;
        const std::string ran = bench::misdrawn(solver, 1024, 2 * kSolveSteps, drew, bench::Again{}, 0);
        const std::string oneMore = bench::misdrawn(solver, 1024, 2 * kSolveSteps, drew, bench::Again{}, 1);
        // Then
        EXPECT_EQ(ran, "") << bench::name(solver);
        EXPECT_EQ(oneMore, solver == Solver::Relax ? "over 32 steps the device drew 34 dispatches, not 35"
                                                   : "over 32 steps the device drew 230 dispatches, not 231");
        EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    }
}

// Scenario: conjugate gradients on the device solve the system
//   Given a Poisson problem on a grid of 16 by 16
//   When a restart and 40 iterations are submitted in one pass, and the same of Jacobi
//   Then what conjugate gradients leave of b - A x, worked out in doubles on the CPU from the x read back,
//     is nowhere more than a ten-thousandth
//   And 40 steps of Jacobi from the same start leave a hundred times as much, though less than b itself
TEST_F(Solvers, ConjugateGradientsOnTheDeviceSolveTheSystem) {
    // Given
    const uint32_t n = 256, steps = 40;
    const bench::SolveStage cg = bench::solveStage(dev_, Solver::Cg, n);
    const bench::SolveStage jacobi = bench::solveStage(dev_, Solver::Relax, n);
    ASSERT_TRUE(cg.ok()) << cg.why;
    ASSERT_TRUE(jacobi.ok()) << jacobi.why;
    // When
    glcb::CommandBuffer cb(dev_.caps().uboAlign);
    for (const bench::SolveStage* stage : {&cg, &jacobi}) {
        bench::recordRestart(cb, *stage, 0);
        bench::recordSteps(cb, *stage, steps);
    }
    submit(cb);
    const std::vector<float> x = bench::solution(dev_, cg);
    const std::vector<float> relaxed = bench::solution(dev_, jacobi);
    // Then
    EXPECT_LE(residual(x), 1e-4);
    EXPECT_GE(residual(relaxed), 100 * residual(x));
    EXPECT_LT(residual(relaxed), residual(std::vector<float>(n, 0.0f)));
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: an iteration of conjugate gradients is taken apart, operation by operation
//   Given a device, and arrays of 65536 numbers in no pattern
//   When each operation of an iteration is run once by the kernels of the solve and held against the CPU's:
//     A p, the two dot products, a division an element, and the three updates with an alpha and a beta
//     whose quotients are exact
//   Then on this tier's driver A p is the CPU's everywhere
//   And every window of 64 of both dot products is the sum of rounded products, where more than a tenth
//     would show fused ones
//   And every quotient is the rounded one, where more than a tenth would show a product by the reciprocal
//   And every update is the rounded product added, where more than a tenth would show a fused one
//   And the driver raised no error
TEST_F(Solvers, AnIterationIsTakenApartOperationByOperation) {
    // Given / When
    const bench::Probe probe = bench::probe(dev_, 65536);
    ASSERT_TRUE(probe.ok()) << probe.why;
    // Then
    EXPECT_EQ(probe.n, 65536u);
    EXPECT_EQ(probe.apply.count, 65536u);
    EXPECT_EQ(probe.apply.open, 0u);
    EXPECT_EQ(probe.apply.neither, 0u);
    for (const bench::Choice* dot : {&probe.pq, &probe.rr}) {
        EXPECT_EQ(dot->count, 1024u);
        EXPECT_GT(dot->open, 102u);
        EXPECT_EQ(dot->first, dot->open);
        EXPECT_EQ(dot->second, 0u);
        EXPECT_EQ(dot->neither, 0u);
    }
    for (const bench::Choice* each : {&probe.quotient, &probe.xUpdate, &probe.rUpdate, &probe.pUpdate}) {
        EXPECT_EQ(each->count, 65536u);
        EXPECT_GT(each->open, 6553u);
        EXPECT_EQ(each->first, each->open);
        EXPECT_EQ(each->second, 0u);
        EXPECT_EQ(each->neither, 0u);
    }
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: what the probe found is said a line an operation
//   Given the probe of this tier's driver
//   When it is said
//   Then there are seven lines, the first of A p and the last of the direction's update,
//     each naming its operation and what the elements that can tell chose
TEST_F(Solvers, WhatTheProbeFoundIsSaidALineAnOperation) {
    // Given
    const bench::Probe probe = bench::probe(dev_, 65536);
    ASSERT_TRUE(probe.ok()) << probe.why;
    // When
    const std::string lines = bench::said(probe);
    // Then
    EXPECT_EQ(std::count(lines.begin(), lines.end(), '\n'), 6);
    EXPECT_EQ(lines.rfind("A p: 0 of 65536 elements are not the CPU's\n", 0), 0u) << lines;
    EXPECT_NE(lines.find("\np.q by 64: "), std::string::npos) << lines;
    EXPECT_NE(lines.find("\nr.r by 64: "), std::string::npos) << lines;
    EXPECT_NE(lines.find(" of 1024 that can tell\n"), std::string::npos) << lines;
    EXPECT_NE(lines.find("\na / b: "), std::string::npos) << lines;
    EXPECT_NE(lines.find(" rounded, 0 by the reciprocal of the "), std::string::npos) << lines;
    EXPECT_NE(lines.find("\nx + alpha p: "), std::string::npos) << lines;
    EXPECT_NE(lines.find("\nr - alpha q: "), std::string::npos) << lines;
    EXPECT_NE(lines.find("\nr + beta p: "), std::string::npos) << lines;
    EXPECT_EQ(lines.find("neither"), std::string::npos) << lines;
}

// Scenario: a probe over more elements than a texture holds is refused
//   Given a grid with more elements than the largest texture of this device has texels
//   When the probe is asked for
//   Then there is none, and why is said
TEST_F(Solvers, AProbeOverMoreElementsThanATextureHoldsIsRefused) {
    // Given
    const uint64_t side = uint64_t(dev_.caps().textureSize) + 1;
    if (side * side > std::numeric_limits<uint32_t>::max()) GTEST_SKIP() << "no such grid in 32 bits";
    // When
    const bench::Probe probe = bench::probe(dev_, uint32_t(side * side));
    // Then
    EXPECT_FALSE(probe.ok());
    EXPECT_NE(probe.why, "");
}

// Scenario: a device's solve is held against every way a CPU might round it
//   Given a Poisson problem on a grid of 128 by 128
//   When one solve by conjugate gradients on this tier's driver is held against the CPU's with each rounding
//   Then there are eight distances, each named after its rounding
//   And it is 0 from the CPU's that rounds every operation, and more from each of the others
//   And the driver raised no error
TEST_F(Solvers, ADevicesSolveIsHeldAgainstEveryWayACpuMightRoundIt) {
    // Given / When
    const bench::Taken taken = bench::taken(dev_, 128 * 128);
    ASSERT_TRUE(taken.ok()) << taken.why;
    // Then
    const std::vector<bench::Rounding> roundings = bench::roundings();
    EXPECT_EQ(taken.n, 128u * 128u);
    ASSERT_EQ(taken.from.size(), roundings.size());
    EXPECT_EQ(taken.from[0].ulps, 0u);
    for (size_t i = 0; i < roundings.size(); ++i) {
        EXPECT_EQ(taken.from[i].from, roundings[i].name);
        if (i > 0) EXPECT_GT(taken.from[i].ulps, 0u) << roundings[i].name;
    }
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: a device held to small textures is judged by the sums of its own rows
//   Given a Poisson problem on a grid of 256 by 256, whose dot products come to other floats when the
//     arrays are in rows of 256 than when they are in rows of 4096
//   And a device held to textures of 256 a side
//   When it solves by conjugate gradients and the solve is judged, and held against the roundings
//   Then x has the bits of the CPU's x that folds its dot products as rows of 256 are folded
//   And the solve is judged right with nothing off, and is 0 from the CPU's that rounds every operation
TEST_F(Solvers, ADeviceHeldToSmallTexturesIsJudgedByTheSumsOfItsOwnRows) {
    // Given
    const uint32_t side = 256, n = side * side;
    const std::vector<float> want = bench::conjugate(n, kSolveSteps, bench::Leeway{}, side);
    ASSERT_NE(differing(want, bench::conjugate(n, kSolveSteps)), 0u) << "these floats do not tell the rows apart";
    glcb::Device held(glcb::angle::api([](const char* name) { return eglGetProcAddress(name); }), side);
    ASSERT_EQ(held.caps().textureSize, side);
    const bench::SolveStage stage = bench::solveStage(held, Solver::Cg, n);
    ASSERT_TRUE(stage.ok()) << stage.why;
    // When
    glcb::CommandBuffer cb(held.caps().uboAlign);
    bench::record(cb, stage, 0, 1);
    glcb::PassDesc pass;
    pass.raster = false;
    held.submit(pass, cb);
    const bench::Drift drift = bench::judgeSolve(held, stage, 0);
    const bench::Taken taken = bench::taken(held, n);
    // Then
    EXPECT_EQ(differing(bench::solution(held, stage), want), 0u) << "of " << n << " elements";
    EXPECT_EQ(drift.wrong, "");
    EXPECT_EQ(drift.off, 0u);
    ASSERT_TRUE(taken.ok()) << taken.why;
    EXPECT_EQ(taken.from[0].ulps, 0u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: what a solve was found to be from the roundings is said a line a rounding
//   Given a solve on a grid of 32 by 32 held against the roundings, on a device that was asked once before
//   When what was found is said
//   Then there are nine lines: the first names the solve, the second the CPU's that rounds every operation, at 0
//   And the last is the CPU's that takes all three other choices
TEST_F(Solvers, WhatASolveIsFromTheRoundingsIsSaidALineARounding) {
    // Given
    const bench::Taken before = bench::taken(dev_, 1024);
    ASSERT_TRUE(before.ok()) << before.why;
    const bench::Taken taken = bench::taken(dev_, 1024);
    ASSERT_TRUE(taken.ok()) << taken.why;
    // When
    const std::string lines = bench::said(taken);
    // Then
    EXPECT_EQ(std::count(lines.begin(), lines.end(), '\n'), 8);
    EXPECT_EQ(lines.rfind("cg over 1024 after 16 iterations, in ulps of the largest element from a CPU's with\n"
                          "  every operation rounded: 0\n",
                          0),
              0u)
        << lines;
    const std::string last = "\n  quotients by the reciprocal, fused updates, fused dot products: " +
                             std::to_string(taken.from.back().ulps);
    ASSERT_GE(lines.size(), last.size());
    EXPECT_EQ(lines.compare(lines.size() - last.size(), last.size(), last), 0) << lines;
}

// Scenario: a solve over more elements than a texture holds is held against nothing
//   Given a grid with more elements than the largest texture of this device has texels
//   When its solve is to be held against the roundings
//   Then there are no distances, and what is said is why
TEST_F(Solvers, ASolveThatCannotBeMadeIsHeldAgainstNothing) {
    // Given
    const uint64_t side = uint64_t(dev_.caps().textureSize) + 1;
    if (side * side > std::numeric_limits<uint32_t>::max()) GTEST_SKIP() << "no such grid in 32 bits";
    // When
    const bench::Taken taken = bench::taken(dev_, uint32_t(side * side));
    // Then
    EXPECT_FALSE(taken.ok());
    EXPECT_TRUE(taken.from.empty());
    EXPECT_EQ(bench::said(taken).rfind("no solve: ", 0), 0u) << bench::said(taken);
    EXPECT_EQ(bench::said(taken), taken.why);
}

// Scenario: a solve over more elements than a texture holds is refused
//   Given a grid with more elements than the largest texture of this device has texels
//   When a stage is asked for either solver
//   Then there is none, and why is said
TEST_F(Solvers, ASolveOverMoreElementsThanATextureHoldsIsRefused) {
    for (const Solver solver : {Solver::Relax, Solver::Cg}) {
        // Given
        const uint64_t side = uint64_t(dev_.caps().textureSize) + 1;
        if (side * side > std::numeric_limits<uint32_t>::max()) GTEST_SKIP() << "no such grid in 32 bits";
        // When
        const bench::SolveStage stage = bench::solveStage(dev_, solver, uint32_t(side * side));
        // Then
        EXPECT_FALSE(stage.ok());
        EXPECT_NE(stage.why, "");
        EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
    }
}

}  // namespace
