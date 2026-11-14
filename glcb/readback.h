// readback.h — bookkeeping for readbacks that are waiting on the GPU.
#pragma once

#include "ring.h"

#include <cstdint>
#include <vector>

namespace glcb {

// Up to N requests are in flight at once, finishing in the order they began.
// The queue stores no GL objects: the owner keeps arrays of N (staging
// buffer, fence) and indexes them with the slot numbers handed out here.
// The payload of the most recently finished request stays available until
// the next one finishes.
template <uint32_t N>
class ReadbackQueue {
public:
    [[nodiscard]] bool full() const { return ring_.full(); }
    [[nodiscard]] bool pending() const { return !ring_.empty(); }

    // Starts a request for `size` bytes and returns the slot it uses.
    [[nodiscard]] uint32_t begin(uint32_t size) {
        const uint32_t slot = ring_.push();
        size_[slot] = size;
        return slot;
    }
    // The oldest request in flight.
    [[nodiscard]] uint32_t frontSlot() const { return ring_.front(); }
    [[nodiscard]] uint32_t frontSize() const { return size_[ring_.front()]; }

    // Finishes the oldest request. Returns storage of frontSize() bytes for
    // the caller to fill; that storage is the payload from now on.
    [[nodiscard]] uint8_t* completeFront() {
        bytes_.resize(size_[ring_.front()]);
        ring_.pop();
        ++sequence_;
        return bytes_.data();
    }

    // Payload of the latest finished request; empty before the first.
    [[nodiscard]] const std::vector<uint8_t>& bytes() const { return bytes_; }
    // Number of finished requests. A caller that remembers the last value it
    // saw can tell whether bytes() is new.
    [[nodiscard]] uint64_t sequence() const { return sequence_; }

private:
    Ring<N> ring_;
    uint32_t size_[N] = {};
    std::vector<uint8_t> bytes_;
    uint64_t sequence_ = 0;
};

}  // namespace glcb
