// Feature: demo/race.h on a real driver (headless ANGLE with WebGL2's
// validation on): Jacobi and conjugate gradients on one Poisson problem, the
// residual of both worked out on the device, and the picture of both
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
#include <string>
#include <vector>

namespace {

constexpr int kWidth = 256, kHeight = 128;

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
    // The race from zero, then `jacobi` steps and `cg` iterations, then the residuals of both.
    void run(race::Race& sim, uint32_t jacobi, uint32_t cg) {
        compute([&](glcb::CommandBuffer& cb) {
            sim.recordRestart(cb);
            if (jacobi) sim.recordJacobi(cb, jacobi);
            if (cg) sim.recordCg(cb, cg);
            sim.recordResiduals(cb);
        });
    }
    // The picture, and the pixel of it at (u, v) of the left panel or of the right one.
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
    static const unsigned char* at(const std::vector<unsigned char>& pixels, bool right, float u, float v) {
        const float half = float(kWidth) * 0.5f, size = (half < float(kHeight) ? half : float(kHeight)) * 0.92f;
        const int x = int((right ? half : 0.0f) + (half - size) * 0.5f + u * size);
        const int y = int((float(kHeight) - size) * 0.5f + v * size);
        return &pixels[(size_t(y) * kWidth + size_t(x)) * 4];
    }
    realgl::Headless context_{/*webglCompatible=*/true, kWidth, kHeight};
    glcb::Device dev_{glcb::angle::api([](const char* name) { return eglGetProcAddress(name); })};
};

// Scenario: a race starts with all of the right-hand side left
//   Given a race on a grid of 64 a side
//   When it is started and the residuals are taken, with no step of either solver
//   Then x is zero everywhere for both, and both residuals are exactly 1
//   And neither has counted a step, and the driver raised no error
TEST_F(RaceOnADevice, ARaceStartsWithAllOfTheRightHandSideLeft) {
    // Given
    race::Race sim(dev_, 64);
    ASSERT_TRUE(sim.ok()) << sim.why();
    // When
    run(sim, 0, 0);
    // Then
    const std::vector<float> zeros(64 * 64, 0.0f);
    for (int which = 0; which < 2; ++which) {
        EXPECT_EQ(sim.x(which), zeros) << which;
        EXPECT_EQ(sim.residual(which), 1.0) << which;
    }
    EXPECT_EQ(sim.side(), 64u);
    EXPECT_EQ(sim.jacobiSteps(), 0u);
    EXPECT_EQ(sim.cgIterations(), 0u);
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
    EXPECT_EQ(sim.x(0), second);
    EXPECT_EQ(sim.x(1), std::vector<float>(b.size(), 0.0f));
    EXPECT_EQ(sim.jacobiSteps(), 2u);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: what the device says is left over is what the CPU makes of the device's x
//   Given a race on a grid of 128 a side
//   When Jacobi takes 20 steps and conjugate gradients 20 iterations, and the residuals are taken
//   Then for each solver b - A x on the device has the bits of the CPU's b - A x of the x read back
//   And the residual read back is the CPU's of that x, to the last bit of a double
//   And neither is where it started
TEST_F(RaceOnADevice, WhatTheDeviceSaysIsLeftOverIsTheCpusOfItsX) {
    // Given
    const uint32_t side = 128;
    race::Race sim(dev_, side);
    ASSERT_TRUE(sim.ok()) << sim.why();
    // When
    run(sim, 20, 20);
    // Then
    const std::vector<float> b = race::charges(side);
    for (int which = 0; which < 2; ++which) {
        const std::vector<float> x = sim.x(which);
        EXPECT_EQ(sim.leftOver(which), race::leftOver(b, x, side)) << which;
        EXPECT_EQ(sim.residual(which), race::residualOf(b, x, side, dev_.caps().textureSize)) << which;
        EXPECT_LT(sim.residual(which), 1.0) << which;
        EXPECT_GT(sim.residual(which), 0.0) << which;
    }
    EXPECT_NE(sim.x(0), sim.x(1));
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: the squares of a large grid are summed in blocks, as the CPU sums them for this device
//   Given a race on a grid of 256 a side, whose 65536 elements take 16 rows of 4096 texels
//   When Jacobi takes 10 steps and conjugate gradients 10 iterations, and the residuals are taken
//   Then for each solver the squares of what is left come to another float summed in runs than in blocks of 8 by 8
//   And the residual read back is the CPU's in blocks, to the last bit of a double
TEST_F(RaceOnADevice, TheSquaresOfALargeGridAreSummedInBlocksAsTheCpuSumsThem) {
    // Given
    const uint32_t side = 256, maxSide = dev_.caps().textureSize;
    race::Race sim(dev_, side);
    ASSERT_TRUE(sim.ok()) << sim.why();
    ASSERT_EQ(glcb::kernel::fold(side * side, maxSide).rows, 16u);
    // When
    run(sim, 10, 10);
    // Then
    const std::vector<float> b = race::charges(side);
    for (int which = 0; which < 2; ++which) {
        const std::vector<float> x = sim.x(which), left = race::leftOver(b, x, side);
        // Where textures are 64 a side the grid fits no texture, and its first stage sums runs.
        ASSERT_NE(race::foldedSquares(left, 64), race::foldedSquares(left, maxSide)) << which;
        EXPECT_EQ(sim.residual(which), race::residualOf(b, x, side, maxSide)) << which;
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
    const double cg = race::residualOf(b, sim.x(1), side, maxSide), jacobi = race::residualOf(b, sim.x(0), side, maxSide);
    EXPECT_LT(cg, 1e-3);
    EXPECT_GT(jacobi, 100.0 * cg);
    EXPECT_LT(jacobi, 0.5);
    EXPECT_EQ(sim.jacobiSteps(), 200u);
    EXPECT_EQ(sim.cgIterations(), 200u);
    EXPECT_EQ(dev_.gatherCopies(), copies);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: steps recorded in several passes carry on, and a restart takes both back to zero
//   Given a race on a grid of 64 a side that has taken 8 and then 4 Jacobi steps and 6 and then 2 iterations
//   When the steps are counted, and then the race is started again
//   Then it had counted 12 and 8, and its x was what one pass of 12 and 8 leaves
//   And after the restart both count none, both x are zero and both residuals 1
TEST_F(RaceOnADevice, StepsCarryOnAndARestartTakesBothBackToZero) {
    // Given
    const uint32_t side = 64;
    race::Race sim(dev_, side), once(dev_, side);
    ASSERT_TRUE(sim.ok()) << sim.why();
    ASSERT_TRUE(once.ok()) << once.why();
    run(sim, 8, 6);
    compute([&](glcb::CommandBuffer& cb) {
        sim.recordJacobi(cb, 4);
        sim.recordCg(cb, 2);
    });
    run(once, 12, 8);
    // When
    const uint64_t steps = sim.jacobiSteps(), iterations = sim.cgIterations();
    const std::vector<float> jacobi = sim.x(0), cg = sim.x(1);
    run(sim, 0, 0);
    // Then
    EXPECT_EQ(steps, 12u);
    EXPECT_EQ(iterations, 8u);
    EXPECT_EQ(jacobi, once.x(0));
    EXPECT_EQ(cg, once.x(1));
    EXPECT_EQ(sim.jacobiSteps(), 0u);
    EXPECT_EQ(sim.cgIterations(), 0u);
    const std::vector<float> zeros(size_t(side) * side, 0.0f);
    for (int which = 0; which < 2; ++which) {
        EXPECT_EQ(sim.x(which), zeros) << which;
        EXPECT_EQ(sim.residual(which), 1.0) << which;
    }
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: the picture shows Jacobi's x on the left and the conjugate gradients' on the right
//   Given a race on a grid of 64 a side in which only conjugate gradients have run, 200 iterations
//   When the picture is drawn
//   Then in the right panel the middle of a disc above zero is warm and that of a disc below zero is cold
//   And the left panel, whose x is zero, is the background everywhere, as is the canvas outside both panels
TEST_F(RaceOnADevice, ThePictureShowsJacobiOnTheLeftAndConjugateGradientsOnTheRight) {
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
    const unsigned char* warm = at(pixels, true, above.x, above.y);
    const unsigned char* cold = at(pixels, true, below.x, below.y);
    EXPECT_GT(warm[0], warm[2] + 60) << int(warm[0]) << " " << int(warm[2]);
    EXPECT_GT(cold[2], cold[0] + 60) << int(cold[0]) << " " << int(cold[2]);
    for (const race::Charge& disc : race::discs()) {
        const unsigned char* left = at(pixels, false, disc.x, disc.y);
        EXPECT_LT(left[0], 12) << disc.x;
        EXPECT_LT(left[2], 12) << disc.x;
    }
    const unsigned char* corner = &pixels[0];
    const unsigned char* between = &pixels[(size_t(kHeight / 2) * kWidth + kWidth / 2) * 4];
    EXPECT_LT(corner[0] + corner[2], 24);
    EXPECT_LT(between[0] + between[2], 24);
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: once Jacobi has run too, its panel shows the same charges, fainter
//   Given a race on a grid of 64 a side in which both solvers took 200 steps
//   When the picture is drawn
//   Then the middle of a disc above zero is warm in both panels, and brighter on the right
TEST_F(RaceOnADevice, OnceJacobiHasRunItsPanelShowsTheSameChargesFainter) {
    // Given
    race::Race sim(dev_, 64);
    ASSERT_TRUE(sim.ok()) << sim.why();
    run(sim, 200, 200);
    // When
    const std::vector<unsigned char> pixels = picture(sim, 16.0f);
    // Then
    const race::Charge above = race::discs()[0];
    const unsigned char* left = at(pixels, false, above.x, above.y);
    const unsigned char* right = at(pixels, true, above.x, above.y);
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
        const unsigned char* pixel = at(pixels, false, disc.x, disc.y);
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
