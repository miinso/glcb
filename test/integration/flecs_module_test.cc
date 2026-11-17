// Feature: the Flecs module gives every pass one stream per stage, lets
// systems record from any worker, and replays on the main thread.
#include "glcb/glcb_flecs.h"

#include "test/gl_test.h"

namespace {

using gltest::calls;
using gltest::inOrder;
using gltest::js;
using gltest::trace;

struct Drawable {
    glcb::PipelineId pipeline;
    GLuint vao;
    int32_t indexCount;
};

class FlecsModuleTest : public gltest::GlTest {
protected:
    void SetUp() override {
        fill = dev.createPipeline(glcb::Pipeline{});
        world.import <glcb::Module>();
        world.set<glcb::Gfx>({&dev});
    }

    flecs::entity addPass(const char* name, int32_t order, bool raster = true) {
        glcb::Pass p;
        p.order = order;
        p.desc.raster = raster;
        p.desc.width = p.desc.height = 16;
        return world.entity(name).set<glcb::Pass>(p);
    }

    // A system that records one indexed draw per Drawable into `target`.
    void addDrawSystem(flecs::entity target, bool multiThreaded) {
        auto s = world.system<const Drawable>("Draw").kind(flecs::OnStore);
        if (multiThreaded) s.multi_threaded();
        s.each([target](flecs::iter& it, size_t, const Drawable& d) {
            glcb::CommandBuffer& cb = glcb::stream(it, target);
            cb.setPipeline(d.pipeline);
            cb.setVertexArray(d.vao);
            cb.drawIndexed(d.indexCount);
        });
    }

    glcb::Device dev;  // outlives the world (declared first)
    flecs::world world;
    glcb::PipelineId fill = 0;
};

// Scenario: passes replay by Pass::order, not creation order
//   Given a raster pass with order 1 created before a compute pass with order 0
//   And a system that records an upload into the compute pass
//   When the world progresses
//   Then the upload reaches GL before the raster pass binds its framebuffer
TEST_F(FlecsModuleTest, PassesReplayInOrderField) {
    // Given
    addPass("Main", 1);
    flecs::entity sim = addPass("Sim", 0, /*raster=*/false);
    world.system("Upload").kind(flecs::OnStore).run([sim](flecs::iter& it) {
        const uint8_t byte = 7;
        glcb::stream(it, sim).updateBuffer(10, 0, &byte, 1);
    });

    // When
    world.progress();

    // Then
    EXPECT_TRUE(inOrder({"gl.bufferSubData", "gl.bindFramebuffer"}));
}

// Scenario: a world without passes
//   Given the module imported and no Pass entity
//   When the world progresses
//   Then nothing reaches GL
TEST_F(FlecsModuleTest, NoPassesMeansNoGlCalls) {
    // Given
    g_log.clear();  // creating the device made its frame UBO

    // When
    world.progress();

    // Then
    EXPECT_TRUE(g_log.empty()) << trace();
}

// Scenario: a pass with nothing recorded still runs
//   Given a raster pass and no recording systems
//   When the world progresses
//   Then its framebuffer is bound and cleared once
TEST_F(FlecsModuleTest, EmptyPassStillClears) {
    // Given
    addPass("Main", 0);

    // When
    world.progress();

    // Then
    EXPECT_EQ(calls("gl.bindFramebuffer"), 1) << trace();
    EXPECT_EQ(calls("gl.clear("), 1) << trace();
}

// Scenario: streams are reset every frame
//   Given one drawable and a system that records it into the main pass
//   When the world progresses three times
//   Then exactly three draws have reached GL
TEST_F(FlecsModuleTest, StreamsAreResetEachFrame) {
    // Given
    flecs::entity main = addPass("Main", 0);
    addDrawSystem(main, /*multiThreaded=*/false);
    world.entity().set<Drawable>({fill, 2, 6});

    // When
    for (int i = 0; i < 3; ++i) world.progress();

    // Then
    EXPECT_EQ(calls("gl.drawElements"), 3) << trace();
}

// Scenario: a single-threaded system always records into stage 0
//   Given a world with four worker threads
//   And a system that is not multi_threaded
//   When the world progresses
//   Then the pass has four streams and only the first is non-empty
TEST_F(FlecsModuleTest, SingleThreadedSystemsLandInStageZero) {
    // Given
    world.set_threads(4);
    flecs::entity main = addPass("Main", 0);
    addDrawSystem(main, /*multiThreaded=*/false);
    for (int i = 0; i < 64; ++i) world.entity().set<Drawable>({fill, 2, 6});

    // When
    world.progress();

    // Then
    const glcb::Pass& pass = main.get<glcb::Pass>();
    ASSERT_EQ(pass.streams.size(), 4u);
    EXPECT_FALSE(pass.streams[0].empty());
    for (size_t i = 1; i < 4; ++i) EXPECT_TRUE(pass.streams[i].empty()) << "stage " << i;
    EXPECT_EQ(calls("gl.drawElements"), 64) << trace();
}

// Scenario: a multi-threaded system spreads its draws over the stage streams
//   Given a world with four worker threads and 256 drawables
//   And a multi_threaded recording system
//   When the world progresses
//   Then more than one stream is non-empty
//   And all 256 draws reach GL, each with the VAO its entity asked for
TEST_F(FlecsModuleTest, MultiThreadedRecordingUsesOneStreamPerStage) {
    // Given
    world.set_threads(4);
    flecs::entity main = addPass("Main", 0);
    addDrawSystem(main, /*multiThreaded=*/true);
    for (int i = 0; i < 256; ++i) world.entity().set<Drawable>({fill, GLuint(100 + i), 3 + i});

    // When
    world.progress();

    // Then
    const glcb::Pass& pass = main.get<glcb::Pass>();
    ASSERT_EQ(pass.streams.size(), 4u);
    int used = 0;
    for (const glcb::CommandBuffer& cb : pass.streams) used += !cb.empty();
    EXPECT_GT(used, 1);
    EXPECT_EQ(calls("gl.drawElements"), 256);
    for (int i = 0; i < 256; ++i) {
        // the draw of entity i directly follows the bind of its own VAO
        const std::ptrdiff_t bind = gltest::firstIndex("gl.bindVertexArray(V[" + std::to_string(100 + i) + "]);");
        ASSERT_GE(bind, 0) << "entity " << i;
        EXPECT_EQ(g_log[size_t(bind) + 1], js("gl.drawElements", GL_TRIANGLES, 3 + i, GL_UNSIGNED_INT, 0)) << "entity " << i;
    }
}

}  // namespace
