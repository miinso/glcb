// Feature: the benchmark stories on a real driver count the copies their
// steps cost. What is compared with the story is the device's own count, so
// a device that made other copies than a story calls for is found.
#include "bench/stories.h"
#include "glcb/angle.h"
#include "test/real_gl/headless.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

namespace {

// A stage of the story over 1024 elements stepped `steps` times, on a device of its own.
struct Stepped {
    Stepped(bench::Story story, uint32_t steps)
        : dev(glcb::angle::api([](const char* name) { return eglGetProcAddress(name); })),
          stage(bench::stage(dev, story, 1024)) {
        if (!stage.ok()) return;
        glcb::PassDesc pass;
        pass.raster = false;
        glcb::CommandBuffer cb(dev.caps().uboAlign);
        bench::record(cb, stage, steps, /*oneRepeat=*/true);
        dev.submit(pass, cb);
    }
    glcb::Device dev;
    bench::Stage stage;
};

class Stories : public ::testing::Test {
protected:
    void SetUp() override { ASSERT_TRUE(context_.ok()) << context_.error(); }
    realgl::Headless context_{/*webglCompatible=*/true, 64, 64};
};

// Scenario: a story that gathers a buffer is held to the copies the device made
//   Given the gather story over buffers, stepped 4 times
//   When its copies are judged for 4 steps, and then for 6, as if two more had run
//   Then nothing is said of the 4, every element being what 4 steps leave
//   And for 6 the device's own count is named: 4 copies, not 6
TEST_F(Stories, AStoryThatGathersABufferIsHeldToTheCopiesTheDeviceMade) {
    // Given
    const Stepped s({/*grid=*/false, /*gathers=*/true}, 4);
    ASSERT_TRUE(s.stage.ok()) << s.stage.why;
    // When
    const std::string ran = bench::miscopied(s.dev, s.stage, 4, 0);
    const std::string claimed = bench::miscopied(s.dev, s.stage, 6, 0);
    // Then
    EXPECT_EQ(ran, "");
    EXPECT_EQ(bench::wrong(s.dev, s.stage, 4), "");
    EXPECT_EQ(claimed, "over 6 steps the device copied a gathered array into its texture 4 times, not 6");
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

// Scenario: a story that gathers a texture made no copy, and is held to that
//   Given the gather story over textures, stepped 4 times
//   When its copies are judged, and then judged expecting one more
//   Then nothing is said at first
//   And expecting one more names the device's count: none
TEST_F(Stories, AStoryThatGathersATextureMadeNoCopy) {
    // Given
    const Stepped s({/*grid=*/true, /*gathers=*/true}, 4);
    ASSERT_TRUE(s.stage.ok()) << s.stage.why;
    // When
    const std::string ran = bench::miscopied(s.dev, s.stage, 4, 0);
    const std::string oneMore = bench::miscopied(s.dev, s.stage, 4, 1);
    // Then
    EXPECT_EQ(ran, "");
    EXPECT_EQ(oneMore, "over 4 steps the device copied a gathered array into its texture 0 times, not 1");
    EXPECT_EQ(glGetError(), GLenum(GL_NO_ERROR));
}

}  // namespace
