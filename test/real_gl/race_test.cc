// Feature: demo/race.h on a real driver (headless ANGLE with WebGL2's
// validation on): Jacobi and conjugate gradients, with and without Jacobi's
// preconditioner, on one Poisson problem in vacuum or across a slab of water,
// the residual of each worked out on the device, and the picture of the
// three side by side.
//
// The residuals are held to the CPU's bits: that says the device folded the
// squares in the CPU's order. A driver may fuse a product into the sum after
// it; this tier's do not (//bench:solvers_test holds them to it, window by
// window), and the race's page judges a graphics card's within a hundredth or
// a thousandth (race::wrong in demo/race_pace.h says which and why).
#include "bench/solve.h"
#include "demo/race.h"
#include "demo/race_problem.h"
#include "glcb/angle.h"
#include "glcb/glcb.h"
#include "glcb/kernel.h"
#include "test/real_gl/headless.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

using race::Lane;
using race::Medium;
using race::Preconditioner;

constexpr int kWidth = 384, kHeight = 128;
constexpr Lane kLanes[] = {Lane::Jacobi, Lane::Cg, Lane::Pcg};

class RaceOnADevice : public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_TRUE(context_.ok()) << context_.error();
        ASSERT_TRUE(dev_.profile().floatTargets);
    }
    // One pass of compute commands, after whatever a read left bound.
    template <class Record>
    void compute(Record record) {
        dev_.invalidate();
        glcb::PassDesc pass;
        pass.raster = false;
        glcb::CommandBuffer cb(dev_.caps().uboAlign);
        record(cb);
        dev_.submit(pass, cb);
    }
    // The race from zero, then `jacobi` steps, `cg` iterations and `pcg`
    // iterations with Jacobi's preconditioner, then the residuals of all three.
    void run(race::Race& sim, uint32_t jacobi, uint32_t cg, uint32_t pcg = 0) {
        compute([&](glcb::CommandBuffer& cb) {
            sim.recordRestart(cb);
            if (jacobi) sim.recordJacobi(cb, jacobi);
            if (cg) sim.recordCg(cb, cg);
            if (pcg) sim.recordCg(cb, pcg, Preconditioner::Jacobi);
            sim.recordResiduals(cb);
        });
    }
    // The picture, and the pixel of it at (u, v) of a lane's panel: Jacobi's on
    // the left, the conjugate gradients' in the middle, the preconditioned's
    // on the right.
    std::vector<unsigned char> picture(race::Race& sim, float brightest) {
        glcb::PassDesc pass;
        pass.width = kWidth;
        pass.height = kHeight;
        glcb::CommandBuffer cb(dev_.caps().uboAlign);
        sim.recordDraw(cb, kWidth, kHeight, brightest);
        dev_.submit(pass, cb);
        std::vector<unsigned char> pixels(size_t(kWidth) * kHeight * 4);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glReadPixels(0, 0, kWidth, kHeight, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
        dev_.invalidate();
        return pixels;
    }
    static const unsigned char* at(const std::vector<unsigned char>& pixels, Lane lane, float u, float v) {
        const float third = float(kWidth) / 3.0f, size = (third < float(kHeight) ? third : float(kHeight)) * 0.92f;
        const int x = int(float(int(lane)) * third + (third - size) * 0.5f + u * size);
        const int y = int((float(kHeight) - size) * 0.5f + v * size);
        return &pixels[(size_t(y) * kWidth + size_t(x)) * 4];
    }
    realgl::Headless context_{/*webglCompatible=*/true, kWidth, kHeight};
    glcb::Device dev_{glcb::angle::api([](const char* name) { return eglGetProcAddress(name); })};
};

// Scenario: a race starts with all of the right-hand side left
//   Given a race on a grid of 64 a side
//   When it is started and the residuals are taken, with no step of any solver
//   Then x is zero everywhere for all three, and every residual is exactly 1
//   And none has counted a step, and the driver raised no error
TEST_F(RaceOnADevice, ARaceStartsWithAllOfTheRightHandSideLeft) {
    // Given
    race::Race sim(dev_, 64);
    ASSERT_TRUE(sim.ok()) << sim.why();
    // When
    run(sim, 0, 0);
    // Then
    const std::vector<float> zeros(64 * 64, 0.0f);
    for (const Lane lane : kLanes) {
        EXPECT_EQ(sim.x(lane), zeros) << int(lane);
        EXPECT_EQ(sim.residual(lane), 1.0) << int(lane);
    }
    EXPECT_EQ(sim.side(), 64u);
    EXPECT_EQ(sim.jacobiSteps(), 0u);
    EXPECT_EQ(sim.cgIterations(Preconditioner::None), 0u);
    EXPECT_EQ(sim.cgIterations(Preconditioner::Jacobi), 0u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: two Jacobi steps on the device are the CPU's, to the bit
//   Given a race on a grid of 128 a side, whose arrays take four rows of a texture
//   When Jacobi takes two steps from zero
//   Then its x is what the CPU makes of them: a quarter of b, then a quarter of b and that x's four neighbours
//   And the conjugate gradients' x, which took none, is still zero
TEST_F(RaceOnADevice, TwoJacobiStepsAreTheCpusToTheBit) {
    // Given
    const uint32_t side = 128;
    race::Race sim(dev_, side);
    ASSERT_TRUE(sim.ok()) << sim.why();
    // When
    run(sim, 2, 0);
    // Then
    const std::vector<float> b = race::charges(side);
    std::vector<float> first(b.size()), second(b.size());
    for (size_t i = 0; i < b.size(); ++i) first[i] = b[i] * 0.25f;
    for (uint32_t i = 0; i < b.size(); ++i) {
        const bench::detail::Neighbours around = bench::detail::neighbours(first, side, i);
        second[i] = (b[i] + around.l + around.r + around.d + around.u) * 0.25f;
    }
    EXPECT_EQ(sim.x(Lane::Jacobi), second);
    EXPECT_EQ(sim.x(Lane::Cg), std::vector<float>(b.size(), 0.0f));
    EXPECT_EQ(sim.jacobiSteps(), 2u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: across a slab of water, Jacobi's steps on the device are the CPU's, to the bit
//   Given a race on a grid of 128 a side crossed by a slab of water
//   When Jacobi takes 20 steps from zero
//   Then its x is what the CPU makes of them, each neighbour's share through the face between, every product
//     rounded before it is added
//   And it is not the x the same steps leave in vacuum
TEST_F(RaceOnADevice, AcrossASlabJacobisStepsAreTheCpusToTheBit) {
    // Given
    const uint32_t side = 128;
    race::Race sim(dev_, side, Medium::Slab);
    ASSERT_TRUE(sim.ok()) << sim.why();
    // When
    run(sim, 20, 0);
    // Then
    const std::vector<float> b = race::charges(side);
    const std::vector<float> x = sim.x(Lane::Jacobi);
    EXPECT_EQ(x, race::relaxed(b, race::stencil(side, Medium::Slab), 20));
    EXPECT_NE(x, race::relaxed(b, race::stencil(side, Medium::Vacuum), 20));
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: across a slab of water, both conjugate gradients on the device are the CPU's, to the bit
//   Given a race on a grid of 128 a side crossed by a slab of water
//   When conjugate gradients take 16 iterations without a preconditioner and 16 with Jacobi's
//   Then each x is what the CPU makes of the same iterations, the dot products folded as this device folds them
//   And the two are not the same x
//   And no gathered array was copied, and the driver raised no error
TEST_F(RaceOnADevice, AcrossASlabBothConjugateGradientsAreTheCpusToTheBit) {
    // Given
    const uint32_t side = 128, maxSide = dev_.caps().textureSize;
    race::Race sim(dev_, side, Medium::Slab);
    ASSERT_TRUE(sim.ok()) << sim.why();
    const uint64_t copies = dev_.gatherCopies();
    // When
    run(sim, 0, 16, 16);
    // Then
    const std::vector<float> b = race::charges(side);
    const race::Stencil a = race::stencil(side, Medium::Slab);
    const std::vector<float> cg = sim.x(Lane::Cg), pcg = sim.x(Lane::Pcg);
    EXPECT_EQ(cg, race::conjugate(b, a, 16, Preconditioner::None, maxSide));
    EXPECT_EQ(pcg, race::conjugate(b, a, 16, Preconditioner::Jacobi, maxSide));
    EXPECT_NE(cg, pcg);
    EXPECT_EQ(sim.cgIterations(Preconditioner::None), 16u);
    EXPECT_EQ(sim.cgIterations(Preconditioner::Jacobi), 16u);
    EXPECT_EQ(dev_.gatherCopies(), copies);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: in vacuum, Jacobi's preconditioner changes no bit of x on the device
//   Given a race on a grid of 64 a side in vacuum, where the diagonal is 4 everywhere
//   When conjugate gradients take 40 iterations without a preconditioner and 40 with Jacobi's
//   Then the two x are the same, to the bit
TEST_F(RaceOnADevice, InVacuumJacobisPreconditionerChangesNoBitOfX) {
    // Given
    race::Race sim(dev_, 64);
    ASSERT_TRUE(sim.ok()) << sim.why();
    // When
    run(sim, 0, 40, 40);
    // Then
    const std::vector<float> cg = sim.x(Lane::Cg);
    EXPECT_EQ(sim.x(Lane::Pcg), cg);
    EXPECT_NE(cg, std::vector<float>(cg.size(), 0.0f));
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: across a slab of water, Jacobi's preconditioner solves where conjugate gradients have not
//   Given a race on a grid of 64 a side crossed by a slab of water
//   When each conjugate gradients take 100 iterations
//   Then with Jacobi's preconditioner less than a hundredth of b is left, and without it more than a tenth
TEST_F(RaceOnADevice, AcrossASlabJacobisPreconditionerSolvesWhereConjugateGradientsHaveNot) {
    // Given
    race::Race sim(dev_, 64, Medium::Slab);
    ASSERT_TRUE(sim.ok()) << sim.why();
    // When
    run(sim, 0, 100, 100);
    // Then
    EXPECT_LT(sim.residual(Lane::Pcg), 1e-2);
    EXPECT_GT(sim.residual(Lane::Cg), 0.1);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: what the device says is left over is what the CPU makes of the device's x
//   Given a race on a grid of 128 a side crossed by a slab of water
//   When Jacobi takes 20 steps and both conjugate gradients 20 iterations, and the residuals are taken
//   Then for each solver b - A x on the device has the bits of the CPU's b - A x of the x read back, A the slab's
//   And the residual read back is the CPU's of that x, to the last bit of a double
//   And Jacobi and the preconditioned conjugate gradients have less left than they started with,
//     and the conjugate gradients without it more: across the slab their residual rises before it falls
TEST_F(RaceOnADevice, WhatTheDeviceSaysIsLeftOverIsTheCpusOfItsX) {
    // Given
    const uint32_t side = 128;
    race::Race sim(dev_, side, Medium::Slab);
    ASSERT_TRUE(sim.ok()) << sim.why();
    // When
    run(sim, 20, 20, 20);
    // Then
    const std::vector<float> b = race::charges(side);
    const race::Stencil a = race::stencil(side, Medium::Slab);
    for (const Lane lane : kLanes) {
        const std::vector<float> x = sim.x(lane);
        EXPECT_EQ(sim.leftOver(lane), race::leftOver(b, x, a)) << int(lane);
        EXPECT_EQ(sim.residual(lane), race::residualOf(b, x, a, dev_.caps().textureSize)) << int(lane);
        EXPECT_GT(sim.residual(lane), 0.0) << int(lane);
    }
    EXPECT_LT(sim.residual(Lane::Jacobi), 1.0);
    EXPECT_LT(sim.residual(Lane::Pcg), 1.0);
    // Across the slab the residual of conjugate gradients rises before it falls: after 20 it is above 1.
    EXPECT_GT(sim.residual(Lane::Cg), 1.0);
    EXPECT_NE(sim.x(Lane::Jacobi), sim.x(Lane::Cg));
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: the squares of a large grid are summed in blocks, as the CPU sums them for this device
//   Given a race on a grid of 256 a side, whose 65536 elements take 16 rows of 4096 texels
//   When Jacobi takes 10 steps and both conjugate gradients 10 iterations, and the residuals are taken
//   Then for each solver the squares of what is left come to another float summed in runs than in blocks of 8 by 8
//   And the residual read back is the CPU's in blocks, to the last bit of a double
TEST_F(RaceOnADevice, TheSquaresOfALargeGridAreSummedInBlocksAsTheCpuSumsThem) {
    // Given
    const uint32_t side = 256, maxSide = dev_.caps().textureSize;
    race::Race sim(dev_, side);
    ASSERT_TRUE(sim.ok()) << sim.why();
    ASSERT_EQ(glcb::kernel::fold(side * side, maxSide).rows, 16u);
    // When
    run(sim, 10, 10, 10);
    // Then
    const std::vector<float> b = race::charges(side);
    for (const Lane lane : kLanes) {
        const std::vector<float> x = sim.x(lane), left = race::leftOver(b, x, side);
        // Where textures are 64 a side the grid fits no texture, and its first stage sums runs.
        ASSERT_NE(race::foldedSquares(left, 64), race::foldedSquares(left, maxSide)) << int(lane);
        EXPECT_EQ(sim.residual(lane), race::residualOf(b, x, side, maxSide)) << int(lane);
    }
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: conjugate gradients solve the problem where Jacobi has hardly begun
//   Given a race on a grid of 64 a side
//   When each solver takes 200 steps
//   Then the conjugate gradients' x leaves less than a thousandth of b, by the CPU's reckoning of it
//   And Jacobi's leaves more than a hundred times that, though less than it started with
//   And no gathered array was copied, and the driver raised no error
TEST_F(RaceOnADevice, ConjugateGradientsSolveWhereJacobiHasHardlyBegun) {
    // Given
    const uint32_t side = 64;
    race::Race sim(dev_, side);
    ASSERT_TRUE(sim.ok()) << sim.why();
    const uint64_t copies = dev_.gatherCopies();
    // When
    run(sim, 200, 200);
    // Then
    const std::vector<float> b = race::charges(side);
    const uint32_t maxSide = dev_.caps().textureSize;
    const double cg = race::residualOf(b, sim.x(Lane::Cg), side, maxSide);
    const double jacobi = race::residualOf(b, sim.x(Lane::Jacobi), side, maxSide);
    EXPECT_LT(cg, 1e-3);
    EXPECT_GT(jacobi, 100.0 * cg);
    EXPECT_LT(jacobi, 0.5);
    EXPECT_EQ(sim.jacobiSteps(), 200u);
    EXPECT_EQ(sim.cgIterations(), 200u);
    EXPECT_EQ(dev_.gatherCopies(), copies);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: steps recorded in several passes carry on, and a restart takes all three back to zero
//   Given a race on a grid of 64 a side crossed by a slab of water, that has taken 8 and then 4 Jacobi steps,
//     6 and then 2 iterations, and 4 and then 6 iterations with Jacobi's preconditioner
//   When the steps are counted, and then the race is started again
//   Then it had counted 12, 8 and 10, and its x was what one pass of 12, 8 and 10 leaves
//   And after the restart none counts a step, every x is zero and every residual 1
TEST_F(RaceOnADevice, StepsCarryOnAndARestartTakesAllThreeBackToZero) {
    // Given
    const uint32_t side = 64;
    race::Race sim(dev_, side, Medium::Slab), once(dev_, side, Medium::Slab);
    ASSERT_TRUE(sim.ok()) << sim.why();
    ASSERT_TRUE(once.ok()) << once.why();
    run(sim, 8, 6, 4);
    compute([&](glcb::CommandBuffer& cb) {
        sim.recordJacobi(cb, 4);
        sim.recordCg(cb, 2);
        sim.recordCg(cb, 6, Preconditioner::Jacobi);
    });
    run(once, 12, 8, 10);
    // When
    const uint64_t steps = sim.jacobiSteps(), iterations = sim.cgIterations(Preconditioner::None),
                   preconditioned = sim.cgIterations(Preconditioner::Jacobi);
    std::vector<std::vector<float>> xs;
    for (const Lane lane : kLanes) xs.push_back(sim.x(lane));
    run(sim, 0, 0);
    // Then
    EXPECT_EQ(steps, 12u);
    EXPECT_EQ(iterations, 8u);
    EXPECT_EQ(preconditioned, 10u);
    for (const Lane lane : kLanes) EXPECT_EQ(xs[size_t(lane)], once.x(lane)) << int(lane);
    EXPECT_EQ(sim.jacobiSteps(), 0u);
    EXPECT_EQ(sim.cgIterations(Preconditioner::None), 0u);
    EXPECT_EQ(sim.cgIterations(Preconditioner::Jacobi), 0u);
    const std::vector<float> zeros(size_t(side) * side, 0.0f);
    for (const Lane lane : kLanes) {
        EXPECT_EQ(sim.x(lane), zeros) << int(lane);
        EXPECT_EQ(sim.residual(lane), 1.0) << int(lane);
    }
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: the picture shows each lane's x in its own panel, the conjugate gradients' in the middle
//   Given a race on a grid of 64 a side in which only conjugate gradients without a preconditioner have run, 200 iterations
//   When the picture is drawn
//   Then in the middle panel the middle of a disc above zero is warm and that of a disc below zero is cold
//   And the other two panels, whose x is zero, are the background everywhere, as is the canvas between the panels
TEST_F(RaceOnADevice, ThePictureShowsConjugateGradientsInTheMiddle) {
    // Given
    race::Race sim(dev_, 64);
    ASSERT_TRUE(sim.ok()) << sim.why();
    run(sim, 0, 200);
    // When
    const std::vector<unsigned char> pixels = picture(sim, 16.0f);
    // Then
    const race::Charge above = race::discs()[0], below = race::discs()[1];
    ASSERT_GT(above.value, 0.0f);
    ASSERT_LT(below.value, 0.0f);
    const unsigned char* warm = at(pixels, Lane::Cg, above.x, above.y);
    const unsigned char* cold = at(pixels, Lane::Cg, below.x, below.y);
    EXPECT_GT(warm[0], warm[2] + 60) << int(warm[0]) << " " << int(warm[2]);
    EXPECT_GT(cold[2], cold[0] + 60) << int(cold[0]) << " " << int(cold[2]);
    for (const race::Charge& disc : race::discs()) {
        for (const Lane lane : {Lane::Jacobi, Lane::Pcg}) {
            const unsigned char* still = at(pixels, lane, disc.x, disc.y);
            EXPECT_LT(still[0], 12) << int(lane) << " " << disc.x;
            EXPECT_LT(still[2], 12) << int(lane) << " " << disc.x;
        }
    }
    const unsigned char* corner = &pixels[0];
    const unsigned char* between = &pixels[(size_t(kHeight / 2) * kWidth + kWidth / 3) * 4];
    EXPECT_LT(corner[0] + corner[2], 24);
    EXPECT_LT(between[0] + between[2], 24);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: the preconditioned conjugate gradients' x is in the right panel
//   Given a race on a grid of 64 a side in which only conjugate gradients with Jacobi's preconditioner have run, 200 iterations
//   When the picture is drawn
//   Then in the right panel the middle of a disc above zero is warm and that of a disc below zero is cold
//   And the other two panels are the background in the middle of every disc
TEST_F(RaceOnADevice, ThePictureShowsThePreconditionedOnTheRight) {
    // Given
    race::Race sim(dev_, 64);
    ASSERT_TRUE(sim.ok()) << sim.why();
    run(sim, 0, 0, 200);
    // When
    const std::vector<unsigned char> pixels = picture(sim, 16.0f);
    // Then
    const race::Charge above = race::discs()[0], below = race::discs()[1];
    const unsigned char* warm = at(pixels, Lane::Pcg, above.x, above.y);
    const unsigned char* cold = at(pixels, Lane::Pcg, below.x, below.y);
    EXPECT_GT(warm[0], warm[2] + 60) << int(warm[0]) << " " << int(warm[2]);
    EXPECT_GT(cold[2], cold[0] + 60) << int(cold[0]) << " " << int(cold[2]);
    for (const race::Charge& disc : race::discs()) {
        for (const Lane lane : {Lane::Jacobi, Lane::Cg}) {
            const unsigned char* still = at(pixels, lane, disc.x, disc.y);
            EXPECT_LT(still[0], 12) << int(lane) << " " << disc.x;
            EXPECT_LT(still[2], 12) << int(lane) << " " << disc.x;
        }
    }
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: the water of a slab shows behind every panel, and nothing shows in vacuum
//   Given a race on a grid of 64 a side across a slab of water, and another in vacuum, neither of which has taken a step
//   When each picture is drawn
//   Then across the slab, in every panel, a cell of water away from the charges is bluer than a cell of vacuum
//   And in vacuum the same two cells are the same background
TEST_F(RaceOnADevice, TheWaterOfASlabShowsBehindEveryPanel) {
    // Given
    race::Race slab(dev_, 64, race::Medium::Slab), vacuum(dev_, 64);
    ASSERT_TRUE(slab.ok()) << slab.why();
    ASSERT_TRUE(vacuum.ok()) << vacuum.why();
    run(slab, 0, 0);
    run(vacuum, 0, 0);
    // When
    const std::vector<unsigned char> across = picture(slab, 16.0f), without = picture(vacuum, 16.0f);
    // Then
    for (const Lane lane : kLanes) {
        const unsigned char* water = at(across, lane, 0.1f, 0.5f);
        const unsigned char* dry = at(across, lane, 0.1f, 0.2f);
        EXPECT_GE(water[2], dry[2] + 8) << int(lane) << ": " << int(water[2]) << " " << int(dry[2]);
        EXPECT_LT(water[0], 12) << int(lane);
        EXPECT_EQ(std::memcmp(at(without, lane, 0.1f, 0.5f), at(without, lane, 0.1f, 0.2f), 4), 0) << int(lane);
    }
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: the water shows on the rows of water and on no other
//   Given a race on a grid of 64 a side across a slab of water, whose rows of water are 27 to 36, that has taken no step
//   When the picture is drawn
//   Then in Jacobi's panel the middles of rows 27 and 36 are bluer than those of rows 26 and 37, at the left edge
TEST_F(RaceOnADevice, TheWaterShowsOnTheRowsOfWaterAndOnNoOther) {
    // Given
    race::Race slab(dev_, 64, race::Medium::Slab);
    ASSERT_TRUE(slab.ok()) << slab.why();
    run(slab, 0, 0);
    const auto row = [](int r) { return (float(r) + 0.5f) / 64.0f; };
    // When
    const std::vector<unsigned char> pixels = picture(slab, 16.0f);
    // Then
    const int below = at(pixels, Lane::Jacobi, 0.02f, row(26))[2], first = at(pixels, Lane::Jacobi, 0.02f, row(27))[2];
    const int last = at(pixels, Lane::Jacobi, 0.02f, row(36))[2], above = at(pixels, Lane::Jacobi, 0.02f, row(37))[2];
    EXPECT_GE(first, below + 8) << first << " " << below;
    EXPECT_GE(last, above + 8) << last << " " << above;
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: once Jacobi has run too, its panel shows the same charges, fainter
//   Given a race on a grid of 64 a side in which Jacobi and conjugate gradients without a preconditioner took 200 steps each
//   When the picture is drawn
//   Then the middle of a disc above zero is warm in both their panels, and brighter in the conjugate gradients'
TEST_F(RaceOnADevice, OnceJacobiHasRunItsPanelShowsTheSameChargesFainter) {
    // Given
    race::Race sim(dev_, 64);
    ASSERT_TRUE(sim.ok()) << sim.why();
    run(sim, 200, 200);
    // When
    const std::vector<unsigned char> pixels = picture(sim, 16.0f);
    // Then
    const race::Charge above = race::discs()[0];
    const unsigned char* left = at(pixels, Lane::Jacobi, above.x, above.y);
    const unsigned char* right = at(pixels, Lane::Cg, above.x, above.y);
    EXPECT_GT(left[0], left[2] + 30);
    EXPECT_GT(right[0], right[2] + 30);
    EXPECT_GT(right[0], left[0] + 10) << int(right[0]) << " " << int(left[0]);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: a grid of more cells than 16 bits count is drawn up to its last row
//   Given a race on a grid of 256 a side, whose upper half holds the cells from number 32768 on
//   And Jacobi has taken 4 steps, so that x has the sign of the charge in the middle of every disc
//   When the picture is drawn
//   Then in Jacobi's panel a disc in the upper half is warm where it is above zero and cold where it is below
//   And so is a disc in the lower half
TEST_F(RaceOnADevice, AGridOfMoreCellsThan16BitsCountIsDrawnToItsLastRow) {
    // Given
    race::Race sim(dev_, 256);
    ASSERT_TRUE(sim.ok()) << sim.why();
    run(sim, 4, 0);
    // When
    const std::vector<unsigned char> pixels = picture(sim, 0.5f);
    // Then
    int upper = 0;
    for (const race::Charge& disc : race::discs()) {
        if (disc.y > 0.5f + disc.radius) ++upper;
        const unsigned char* pixel = at(pixels, Lane::Jacobi, disc.x, disc.y);
        if (disc.value > 0.0f) {
            EXPECT_GT(pixel[0], pixel[2] + 60) << disc.x << " " << disc.y;
        } else {
            EXPECT_GT(pixel[2], pixel[0] + 60) << disc.x << " " << disc.y;
        }
    }
    EXPECT_GE(upper, 2);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: a grid too coarse to hold a charge is refused
//   Given a grid of 4 a side, in which no cell's middle is inside a disc
//   When a race is asked for
//   Then there is none, and why is said
TEST_F(RaceOnADevice, AGridTooCoarseToHoldAChargeIsRefused) {
    // Given / When
    race::Race sim(dev_, 4);
    // Then
    EXPECT_FALSE(sim.ok());
    EXPECT_EQ(sim.why(), "a grid of 4 by 4 is too coarse to hold the charges");
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: a grid with more cells than a texture holds is refused before its charges are laid out
//   Given a grid one cell wider than the largest texture of this device
//   When a race is asked for
//   Then there is none, and why is said
TEST_F(RaceOnADevice, AGridWithMoreCellsThanATextureHoldsIsRefused) {
    // Given
    const uint32_t side = dev_.caps().textureSize + 1;
    // When
    race::Race sim(dev_, side);
    // Then
    EXPECT_FALSE(sim.ok());
    EXPECT_NE(sim.why(), "");
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

}  // namespace
