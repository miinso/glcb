// Feature: demo/race.h against the mock: what a race of Jacobi steps and
// conjugate gradient iterations, with and without Jacobi's preconditioner,
// draws, what it moves between the CPU and the driver, and when it is
// refused. Its numbers are judged on a real driver, in
// //test/real_gl:race_test.
#include "demo/race.h"

#include "test/gl_test.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

using gltest::calls;
using gltest::js;
using gltest::trace;
using gltest::uploaded;
using race::Lane;
using race::Medium;
using race::Preconditioner;
using ::testing::HasSubstr;

class RaceTest : public gltest::GlTest {
protected:
    // Records with `record` and submits it as one compute pass.
    template <class Record>
    void compute(glcb::Device& dev, Record record) {
        glcb::PassDesc pass;
        pass.raster = false;
        glcb::CommandBuffer cb(dev.caps().uboAlign);
        record(cb);
        dev.submit(pass, cb);
    }
};

// The 4 bytes at `at` of an upload, as an int32_t or a float.
template <class T>
T at(const std::vector<int>& bytes, size_t at) {
    unsigned char raw[4] = {};
    for (size_t k = 0; k < 4 && at + k < bytes.size(); ++k) raw[k] = static_cast<unsigned char>(bytes[at + k]);
    T value{};
    std::memcpy(&value, raw, 4);
    return value;
}

// The texture uploads logged from `from` on whose format is `format`.
int uploadsOf(GLenum format, size_t from) {
    const std::string of = "," + std::to_string(format) + "," + std::to_string(GL_FLOAT) + ",new Float32Array(";
    int count = 0;
    for (size_t i = from; i < g_log.size(); ++i)
        if (g_log[i].rfind("gl.texSubImage2D(", 0) == 0 && g_log[i].find(of) != std::string::npos) ++count;
    return count;
}

// The framebuffers bound for the draws logged from `from` on, one for each draw.
std::vector<std::string> drawnInto(size_t from) {
    std::vector<std::string> into;
    std::string bound;
    for (size_t i = from; i < g_log.size(); ++i) {
        if (g_log[i].rfind("gl.bindFramebuffer(", 0) == 0) bound = g_log[i];
        if (g_log[i].rfind("gl.drawArrays(", 0) == 0) into.push_back(bound);
    }
    return into;
}

// Scenario: a race in a medium sends its stencil to the device with its right-hand side, and nothing else
//   Given a grid of 64 a side crossed by a slab of water
//   When a race is made on it
//   Then four arrays were uploaded: the faces, four floats a cell, and b, the diagonal and its inverse, one float each
//   And the race says which medium it is in
TEST_F(RaceTest, ARaceInAMediumSendsItsStencilWithItsRightHandSide) {
    // Given
    glcb::Device dev;
    const size_t from = g_log.size();
    // When
    race::Race sim(dev, 64, Medium::Slab);
    // Then
    ASSERT_TRUE(sim.ok()) << sim.why();
    EXPECT_EQ(calls("gl.texSubImage2D", from), 4) << trace(from);
    EXPECT_EQ(uploadsOf(GL_RGBA, from), 1) << trace(from);
    EXPECT_EQ(uploadsOf(GL_RED, from), 3) << trace(from);
    EXPECT_EQ(sim.medium(), Medium::Slab);
    EXPECT_EQ(race::Race(dev, 64).medium(), Medium::Vacuum);
}

// Scenario: Jacobi's steps are a draw each, into two arrays in turn, and move no numbers
//   Given a race on a grid of 64 a side that has been started
//   When 6 Jacobi steps are recorded and submitted
//   Then there are 6 draws, all of one program, each into the array the step before did not draw into
//   And no texture was uploaded to, no pixel was read and no gathered array was copied
TEST_F(RaceTest, JacobisStepsAreADrawEachIntoTwoArraysInTurn) {
    // Given
    glcb::Device dev;
    race::Race sim(dev, 64);
    ASSERT_TRUE(sim.ok()) << sim.why();
    compute(dev, [&](glcb::CommandBuffer& cb) { sim.recordRestart(cb); });
    const size_t from = g_log.size();
    // When
    compute(dev, [&](glcb::CommandBuffer& cb) { sim.recordJacobi(cb, 6); });
    // Then
    const std::vector<std::string> into = drawnInto(from);
    ASSERT_EQ(into.size(), 6u) << trace(from);
    EXPECT_EQ(calls("gl.useProgram", from), 1) << trace(from);
    EXPECT_NE(into[0], into[1]) << trace(from);
    for (size_t k = 2; k < into.size(); ++k) EXPECT_EQ(into[k], into[k - 2]) << k << trace(from);
    EXPECT_EQ(calls("gl.texSubImage2D", from), 0) << trace(from);
    EXPECT_EQ(calls("gl.readPixels", from), 0) << trace(from);
    EXPECT_EQ(dev.gatherCopies(), 0u);
    EXPECT_EQ(sim.jacobiSteps(), 6u);
}

// Scenario: an iteration of conjugate gradients never leaves the device
//   Given a race on a grid of 64 a side that has been started, whose 4096 elements sum in two stages
//   When 2 iterations are recorded and submitted
//   Then each is 7 draws: q = A p, the two stages of p.q, the step of x and r, the two stages of r.r, the next direction
//   And no texture was uploaded to, no pixel was read and no gathered array was copied
TEST_F(RaceTest, AnIterationOfConjugateGradientsNeverLeavesTheDevice) {
    // Given
    glcb::Device dev;
    race::Race sim(dev, 64);
    ASSERT_TRUE(sim.ok()) << sim.why();
    ASSERT_EQ(glcb::reduce::stages(4096, bench::kSolveWindow, dev.caps().textureSize).size(), 2u);
    compute(dev, [&](glcb::CommandBuffer& cb) { sim.recordRestart(cb); });
    const size_t from = g_log.size();
    // When
    compute(dev, [&](glcb::CommandBuffer& cb) { sim.recordCg(cb, 2); });
    // Then
    EXPECT_EQ(calls("gl.drawArrays", from), 14) << trace(from);
    EXPECT_EQ(calls("gl.texSubImage2D", from), 0) << trace(from);
    EXPECT_EQ(calls("gl.readPixels", from), 0) << trace(from);
    EXPECT_EQ(dev.gatherCopies(), 0u);
    EXPECT_EQ(sim.cgIterations(), 2u);
}

// Scenario: Jacobi's preconditioner costs an iteration no draw
//   Given a race on a grid of 64 a side crossed by a slab of water, that has been started
//   When 2 iterations with Jacobi's preconditioner are recorded and submitted
//   Then each is 7 draws, as an iteration without it is: z = r / the diagonal is worked out where r.z and p are
//   And no texture was uploaded to, no pixel was read and no gathered array was copied
//   And they count apart from the iterations without it
TEST_F(RaceTest, JacobisPreconditionerCostsAnIterationNoDraw) {
    // Given
    glcb::Device dev;
    race::Race sim(dev, 64, Medium::Slab);
    ASSERT_TRUE(sim.ok()) << sim.why();
    compute(dev, [&](glcb::CommandBuffer& cb) { sim.recordRestart(cb); });
    const size_t from = g_log.size();
    // When
    compute(dev, [&](glcb::CommandBuffer& cb) { sim.recordCg(cb, 2, Preconditioner::Jacobi); });
    // Then
    EXPECT_EQ(calls("gl.drawArrays", from), 14) << trace(from);
    EXPECT_EQ(calls("gl.texSubImage2D", from), 0) << trace(from);
    EXPECT_EQ(calls("gl.readPixels", from), 0) << trace(from);
    EXPECT_EQ(dev.gatherCopies(), 0u);
    EXPECT_EQ(sim.cgIterations(Preconditioner::Jacobi), 2u);
    EXPECT_EQ(sim.cgIterations(Preconditioner::None), 0u);
}

// Scenario: a restart draws the three starts and the first sums, and counts no step
//   Given a race on a grid of 64 a side that has taken 4 steps of each solver
//   When it is restarted
//   Then there are 7 draws: Jacobi's x cleared, and for each conjugate gradients x, r and p started and the two
//     stages of r.r or r.z
//   And no solver has counted a step
TEST_F(RaceTest, ARestartDrawsTheThreeStartsAndTheFirstSums) {
    // Given
    glcb::Device dev;
    race::Race sim(dev, 64);
    ASSERT_TRUE(sim.ok()) << sim.why();
    compute(dev, [&](glcb::CommandBuffer& cb) {
        sim.recordRestart(cb);
        sim.recordJacobi(cb, 4);
        sim.recordCg(cb, 4);
        sim.recordCg(cb, 4, Preconditioner::Jacobi);
    });
    const size_t from = g_log.size();
    // When
    compute(dev, [&](glcb::CommandBuffer& cb) { sim.recordRestart(cb); });
    // Then
    EXPECT_EQ(calls("gl.drawArrays", from), 7) << trace(from);
    EXPECT_EQ(sim.jacobiSteps(), 0u);
    EXPECT_EQ(sim.cgIterations(Preconditioner::None), 0u);
    EXPECT_EQ(sim.cgIterations(Preconditioner::Jacobi), 0u);
}

// Scenario: a frame reads back one number for each solver
//   Given a race on a grid of 64 a side that has taken 2 steps of each, and whose residuals were recorded
//   When the three residuals are read
//   Then the residuals were 9 draws, b - A x and its two stages for each solver
//   And three pixels were read, the first of each result's texture, and nothing was uploaded
TEST_F(RaceTest, AFrameReadsBackOneNumberForEachSolver) {
    // Given
    glcb::Device dev;
    race::Race sim(dev, 64);
    ASSERT_TRUE(sim.ok()) << sim.why();
    const size_t from = g_log.size();
    compute(dev, [&](glcb::CommandBuffer& cb) {
        sim.recordRestart(cb);
        sim.recordJacobi(cb, 2);
        sim.recordCg(cb, 2);
        sim.recordCg(cb, 2, Preconditioner::Jacobi);
    });
    const size_t residuals = g_log.size();
    compute(dev, [&](glcb::CommandBuffer& cb) { sim.recordResiduals(cb); });
    const size_t read = g_log.size();
    // When
    for (const Lane lane : {Lane::Jacobi, Lane::Cg, Lane::Pcg}) (void)sim.residual(lane);
    // Then
    EXPECT_EQ(calls("gl.drawArrays", residuals), 9) << trace(residuals);
    EXPECT_EQ(calls("gl.readPixels", read), 3) << trace(read);
    const std::string onePixel = "gl.readPixels(0,0,1,1," + std::to_string(GL_RGBA) + "," + std::to_string(GL_FLOAT) + ",";
    EXPECT_EQ(calls(onePixel, read), 3) << trace(read);
    EXPECT_EQ(calls("gl.readPixels", from), 3) << trace(from);
    EXPECT_EQ(calls("gl.texSubImage2D", from), 0) << trace(from);
}

// Scenario: the picture is one triangle over the canvas that samples the three solvers' x
//   Given a race on a grid of 64 a side, whose 4096 elements take rows of 2048 texels on this context
//   When the picture is recorded for a canvas of 256 by 128, with 16 drawn brightest, and submitted
//   Then it is one draw of three vertices, with a texture on each of units 0, 1 and 2, no two the same
//   And the View block holds the grid's side, the rows' width, no rows of water, the canvas and the brightest value
TEST_F(RaceTest, ThePictureIsOneTriangleThatSamplesTheThreeSolvers) {
    // Given
    glcb::Device dev;
    race::Race sim(dev, 64);
    ASSERT_TRUE(sim.ok()) << sim.why();
    ASSERT_EQ(dev.caps().textureSize, 2048u);
    glcb::PassDesc pass;
    pass.width = 256;
    pass.height = 128;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const size_t from = g_log.size();
    // When
    sim.recordDraw(cb, 256, 128, 16.0f);
    dev.submit(pass, cb);
    // Then
    EXPECT_EQ(calls("gl.drawArrays", from), 1) << trace(from);
    EXPECT_EQ(calls(js("gl.drawArrays", GL_TRIANGLES, 0, 3), from), 1) << trace(from);
    std::vector<std::string> bound;
    for (size_t i = from; i < g_log.size(); ++i)
        if (g_log[i].rfind("gl.bindTexture(", 0) == 0) bound.push_back(g_log[i]);
    ASSERT_EQ(bound.size(), 3u) << trace(from);  // unit 0 is the one a context starts with
    EXPECT_NE(bound[0], bound[1]);
    EXPECT_NE(bound[1], bound[2]);
    EXPECT_NE(bound[0], bound[2]);
    EXPECT_TRUE(gltest::inOrder({bound[0], js("gl.activeTexture", GL_TEXTURE0 + 1), bound[1],
                                 js("gl.activeTexture", GL_TEXTURE0 + 2), bound[2]},
                                from))
        << trace(from);
    const std::vector<int> bytes = uploaded(from);
    EXPECT_EQ(at<int32_t>(bytes, 0), 64);
    EXPECT_EQ(at<int32_t>(bytes, 4), 2048);
    EXPECT_EQ(at<int32_t>(bytes, 8), 0);
    EXPECT_EQ(at<int32_t>(bytes, 12), 0);
    EXPECT_EQ(at<float>(bytes, 16), 256.0f);
    EXPECT_EQ(at<float>(bytes, 20), 128.0f);
    EXPECT_EQ(at<float>(bytes, 24), 16.0f);
}

// Scenario: the picture of a race across a slab is told which rows are water
//   Given a race on a grid of 64 a side across a slab of water
//   When the picture is recorded and submitted
//   Then the View block holds the rows whose middle is between 0.42 and 0.58 of the side: from 27 to before 37
TEST_F(RaceTest, ThePictureOfARaceAcrossASlabIsToldWhichRowsAreWater) {
    // Given
    glcb::Device dev;
    race::Race sim(dev, 64, race::Medium::Slab);
    ASSERT_TRUE(sim.ok()) << sim.why();
    glcb::PassDesc pass;
    pass.width = 256;
    pass.height = 128;
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const size_t from = g_log.size();
    // When
    sim.recordDraw(cb, 256, 128, 16.0f);
    dev.submit(pass, cb);
    // Then
    const std::vector<int> bytes = uploaded(from);
    EXPECT_EQ(at<int32_t>(bytes, 8), 27);
    EXPECT_EQ(at<int32_t>(bytes, 12), 37);
}

// Scenario: a race that is gone leaves its vertex array's name to be bound again
//   Given a race on a grid of 64 a side that drew its picture and is gone
//   And a driver that hands the name of its deleted vertex array to the next race's
//   When the next race draws its picture
//   Then that vertex array is bound before the draw
TEST_F(RaceTest, ARaceThatIsGoneLeavesItsVertexArraysNameToBeBoundAgain) {
    // Given
    glcb::Device dev;
    glcb::PassDesc pass;
    pass.width = 256;
    pass.height = 128;
    std::string bind;  // the binding of the first race's vertex array, the last before its draw
    {
        race::Race first(dev, 64);
        ASSERT_TRUE(first.ok()) << first.why();
        glcb::CommandBuffer cb(dev.caps().uboAlign);
        const size_t drawn = g_log.size();
        first.recordDraw(cb, 256, 128, 16.0f);
        dev.submit(pass, cb);
        for (size_t i = drawn; i < g_log.size(); ++i)
            if (g_log[i].rfind("gl.bindVertexArray(V[", 0) == 0) bind = g_log[i];
    }
    ASSERT_NE(bind, "");
    g_gl.nextVertexArray = GLuint(std::stoul(bind.substr(std::strlen("gl.bindVertexArray(V["))));
    race::Race next(dev, 64);
    ASSERT_TRUE(next.ok()) << next.why();
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    const size_t from = g_log.size();
    // When
    next.recordDraw(cb, 256, 128, 16.0f);
    dev.submit(pass, cb);
    // Then
    EXPECT_TRUE(gltest::inOrder({bind, js("gl.drawArrays", GL_TRIANGLES, 0, 3)}, from)) << trace(from);
}

// Scenario: a grid too coarse to hold a charge is refused
//   Given a grid of 4 a side, in which no cell's middle is inside a disc
//   When a race is asked for
//   Then there is none, why is said, and no right-hand side was uploaded
TEST_F(RaceTest, AGridTooCoarseToHoldAChargeIsRefused) {
    // Given
    glcb::Device dev;
    const size_t from = g_log.size();
    // When
    race::Race sim(dev, 4);
    // Then
    EXPECT_FALSE(sim.ok());
    EXPECT_EQ(sim.why(), "a grid of 4 by 4 is too coarse to hold the charges");
    EXPECT_EQ(calls("gl.texSubImage2D", from), 0) << trace(from);
}

// Scenario: a grid with more cells than a texture holds is refused before its charges are laid out
//   Given a context whose textures are 2048 a side, and a grid of 2049 a side
//   When a race is asked for
//   Then there is none, the device says why, and no right-hand side was uploaded
TEST_F(RaceTest, AGridWithMoreCellsThanATextureHoldsIsRefused) {
    // Given
    glcb::Device dev;
    ASSERT_EQ(dev.caps().textureSize, 2048u);
    const size_t from = g_log.size();
    // When
    race::Race sim(dev, 2049);
    // Then
    EXPECT_FALSE(sim.ok());
    EXPECT_NE(sim.why(), "");
    EXPECT_EQ(calls("gl.texSubImage2D", from), 0) << trace(from);
}

// Scenario: a grid whose cells 32 bits cannot count is refused
//   Given a grid of 65536 a side, whose cells are 2 to the 32
//   When a race is asked for
//   Then there is none, why is said, and nothing was made on the device
TEST_F(RaceTest, AGridWhoseCells32BitsCannotCountIsRefused) {
    // Given
    glcb::Device dev;
    const size_t from = g_log.size();
    // When
    race::Race sim(dev, 65536);
    // Then
    EXPECT_FALSE(sim.ok());
    EXPECT_EQ(sim.why(), "a grid of 65536 by 65536 has more cells than 32 bits count");
    EXPECT_EQ(calls("gl.texStorage2D", from), 0) << trace(from);
}

// A piece of GLSL that only one of the race's shaders has, and the shader. A
// kernel's body is a function named after the kernel: clear's statement is
// also the first of start's.
struct Refused {
    const char* source;
    const char* shader;
};

class ARefusedShader : public RaceTest, public ::testing::WithParamInterface<Refused> {};

// Scenario: a race one of whose shaders the driver refuses is not made, and says why
//   Given a driver that refuses to compile the shader of one of the race's kernels, sums or picture
//   When a race on a grid of 64 a side is asked for
//   Then there is none, and why is the driver's complaint
TEST_P(ARefusedShader, RefusesTheRace) {
    // Given
    g_gl.compileErrorIfContains = GetParam().source;
    glcb::Device dev;
    // When
    race::Race sim(dev, 64);
    // Then
    EXPECT_FALSE(sim.ok()) << GetParam().shader;
    EXPECT_THAT(sim.why(), HasSubstr("mock compile failure")) << GetParam().shader;
}

INSTANTIATE_TEST_SUITE_P(
    RaceTest, ARefusedShader,
    ::testing::Values(Refused{"_clear(inout State s", "clear"}, Refused{"s.p = s.b;", "start"},
                      Refused{"s.p = s.inverse * s.b;", "start with Jacobi's preconditioner"},
                      Refused{"s.left = s.b", "residual"}, Refused{"(s.b + s.faces.x * l)", "relax"},
                      Refused{"s.q = ", "apply"}, Refused{"float alpha", "advance"},
                      Refused{"s.p = s.r + beta * s.p;", "direct"},
                      Refused{"s.p = s.inverse * s.r + beta * s.p;", "direct with Jacobi's preconditioner"},
                      Refused{"load_r(i) * load_r(i)", "r.r"}, Refused{"load_r(i) * (load_inverse(i) * load_r(i))", "r.z"},
                      Refused{"load_p(i) * load_q(i)", "p.q"}, Refused{"load_left(i) * load_left(i)", "|b - A x|^2"},
                      Refused{"u_jacobi", "picture"}),
    [](const ::testing::TestParamInfo<Refused>& info) { return "Shader" + std::to_string(info.index); });

#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST
// Scenario: an odd number of steps is a contract violation
//   Given a race on a grid of 64 a side
//   When 3 Jacobi steps or 3 iterations, with or without Jacobi's preconditioner, are recorded
//   Then the program dies: x would end in the array the picture and the reads do not look at
TEST_F(RaceTest, AnOddNumberOfStepsDies) {
    // Given
    glcb::Device dev;
    race::Race sim(dev, 64);
    ASSERT_TRUE(sim.ok()) << sim.why();
    glcb::CommandBuffer cb(dev.caps().uboAlign);
    // When / Then
    EXPECT_DEATH(sim.recordJacobi(cb, 3), "an even number of steps");
    EXPECT_DEATH(sim.recordCg(cb, 3), "an even number of iterations");
    EXPECT_DEATH(sim.recordCg(cb, 3, Preconditioner::Jacobi), "an even number of iterations");
}
#endif

}  // namespace
