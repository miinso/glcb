// cache.h — key -> handle, created on first use.
#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>

namespace glcb {

// Handle{} is the null handle: a factory that returns it has failed, and the
// failure is not stored, so the next request tries (and reports) again.
template <class Handle>
class KeyedCache {
public:
    template <class Make>
    Handle getOrCreate(uint64_t key, Make&& make) {
        const auto found = map_.find(key);
        if (found != map_.end()) return found->second;
        const Handle h = std::forward<Make>(make)();
        if (!(h == Handle{})) map_.emplace(key, h);
        return h;
    }

    template <class F>
    void forEach(F&& f) const {
        for (const auto& entry : map_) std::forward<F>(f)(entry.second);
    }

    [[nodiscard]] size_t size() const { return map_.size(); }

private:
    std::unordered_map<uint64_t, Handle> map_;
};

}  // namespace glcb
