// arena.h — staging area for the uniform blocks one stream records.
#pragma once

#include "stream.h"

#include <cstdint>
#include <cstring>
#include <vector>

namespace glcb {

// Blocks are copied in at record time, each starting on the uniform buffer
// offset alignment, so an offset stays valid as a glBindBufferRange offset
// after the arena is placed at an aligned base inside a bigger buffer.
class UniformArena {
public:
    explicit UniformArena(uint32_t align) : align_(align) {}

    // Copies `size` bytes in and returns their offset.
    [[nodiscard]] uint32_t put(const void* data, uint32_t size) {
        const size_t at = alignUp(bytes_.size(), align_);
        bytes_.resize(at + size);
        std::memcpy(bytes_.data() + at, data, size);
        return uint32_t(at);
    }

    // Appends this arena to `frame` at the next aligned offset and returns
    // that offset: the base to add to every offset put() returned.
    [[nodiscard]] uint32_t appendTo(std::vector<uint8_t>& frame) const {
        const size_t base = alignUp(frame.size(), align_);
        if (bytes_.empty()) return uint32_t(base);
        frame.resize(base);
        frame.insert(frame.end(), bytes_.begin(), bytes_.end());
        return uint32_t(base);
    }

    void clear() { bytes_.clear(); }
    [[nodiscard]] bool empty() const { return bytes_.empty(); }
    [[nodiscard]] size_t size() const { return bytes_.size(); }
    [[nodiscard]] const uint8_t* data() const { return bytes_.data(); }

private:
    std::vector<uint8_t> bytes_;
    uint32_t align_;
};

}  // namespace glcb
