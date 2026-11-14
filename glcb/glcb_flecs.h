// glcb_flecs.h — Flecs v4 module for glcb.h. C++17. Tested on v4.1.6 and v4.2.0.
//
// Flecs defers ECS writes into one command queue per stage; this mirrors that
// for GL: every pass entity owns one CommandBuffer per stage, systems record
// into the stream of the stage they run on, and one main-thread system replays
// them. GL is only touched in the Submit phase.
//
//   PreStore   glcb resets the streams
//   OnStore    your systems record (multi_threaded is fine)
//   Submit     glcb replays passes by Pass::order, streams by stage index
//
// Stream order inside a pass follows the stage index, so draws from a
// multi_threaded system interleave differently run to run. Record
// order-dependent passes (blending, UI) from single-threaded systems: those
// always land in stage 0.
//
// Emscripten: creating a Flecs world overflows the default 64 KB stack; link
// with -sSTACK_SIZE=1mb or more.
//
//   glcb::Device dev;                                   // after context creation
//   world.import<glcb::Module>();
//   world.set<glcb::Gfx>({&dev});
//
//   glcb::Pass main; main.desc.width = w; main.desc.height = h;
//   flecs::entity mainPass = world.entity("MainPass").set<glcb::Pass>(main);
//
//   world.system<const Mesh, const Model>("DrawMeshes")
//       .kind(flecs::OnStore)
//       .multi_threaded()
//       .each([mainPass](flecs::iter& it, size_t, const Mesh& m, const Model& x) {
//           glcb::CommandBuffer& cb = glcb::stream(it, mainPass);
//           cb.setPipeline(m.pipeline);
//           cb.setUniforms(0, x);
//           cb.setVertexArray(m.vao);
//           cb.drawIndexed(m.indexCount);
//       });
#pragma once
#include "glcb.h"

#include <flecs.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace glcb {

// Singleton. The Device is owned by the application and must outlive the world.
struct Gfx {
    Device* device = nullptr;
};

// One render (or compute) pass. Lower `order` runs first.
struct Pass {
    PassDesc desc;
    int32_t  order = 0;
    // One stream per stage. Mutable: recording systems reach the pass through
    // a read-only lookup and each writes only its own stage's element.
    mutable std::vector<CommandBuffer> streams;
};

// Pipeline phase that runs after flecs::OnStore.
struct Submit {};

namespace detail {
// v4.2 split the iterator's world in two: it.stage() is the per-thread stage,
// it.world() the real world. Before that it.world() was the stage.
template <class It>
auto stageOf(const It& it, int) -> decltype(it.stage()) { return it.stage(); }
template <class It>
flecs::world stageOf(const It& it, long) { return it.world(); }
}  // namespace detail

inline Device& device(const flecs::world& w) {
    const flecs::entity_t id = w.id<Gfx>();
    const Gfx* g = static_cast<const Gfx*>(ecs_get_id(w.c_ptr(), id, id));
    assert(g && g->device && "set the glcb::Gfx singleton before progress()");
    return *g->device;
}

// Stream of `pass` for the stage the calling system runs on.
inline CommandBuffer& stream(const flecs::iter& it, flecs::entity_t pass) {
    const flecs::world w = detail::stageOf(it, 0);
    const Pass* p = static_cast<const Pass*>(ecs_get_id(w.c_ptr(), pass, w.id<Pass>()));
    assert(p && "entity has no glcb::Pass");
    const size_t stage = size_t(w.get_stage_id());
    assert(stage < p->streams.size() && "record in OnStore, after glcb's PreStore reset");
    return p->streams[stage];
}

struct Module {
    explicit Module(flecs::world& w) {
        w.module<Module>();
        w.component<Gfx>();
        w.component<Pass>();
        w.component<Submit>().add(flecs::Phase).depends_on(flecs::OnStore);

        w.system<Pass>("ResetStreams")
            .kind(flecs::PreStore)
            .each([](flecs::iter& it, size_t, Pass& p) {
                const flecs::world world = it.world();
                const size_t stages = size_t(world.get_stage_count());
                if (p.streams.size() != stages)
                    p.streams.assign(stages, CommandBuffer(device(world).caps().uboAlign));
                for (CommandBuffer& cb : p.streams) cb.reset();
            });

        w.system<const Pass>("SubmitPasses")
            .kind<Submit>()
            .run([](flecs::iter& it) {
                std::vector<const Pass*> passes;
                while (it.next()) {
                    const auto p = it.field<const Pass>(0);
                    for (auto i : it) passes.push_back(&p[i]);
                }
                std::stable_sort(passes.begin(), passes.end(),
                                 [](const Pass* a, const Pass* b) { return a->order < b->order; });
                for (const Pass* p : passes)
                    device(it.world()).submit(p->desc, p->streams.data(), p->streams.size());
            });
    }
};

}  // namespace glcb
