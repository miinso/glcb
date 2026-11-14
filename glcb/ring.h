// ring.h — slot bookkeeping for a fixed ring of in-flight items.
#pragma once

#include <cassert>
#include <cstdint>

namespace glcb {

// Hands out slot indices 0..N-1 in FIFO order. It stores no items: the owner
// keeps an array of N and indexes it with push() and front().
template <uint32_t N>
class Ring {
    static_assert(N && (N & (N - 1)) == 0, "N must be a power of two");

public:
    [[nodiscard]] bool empty() const { return head_ == tail_; }
    [[nodiscard]] bool full() const { return head_ - tail_ == N; }
    [[nodiscard]] uint32_t size() const { return head_ - tail_; }

    // Slot for a new item.
    [[nodiscard]] uint32_t push() {
        assert(!full());
        return head_++ % N;
    }
    // Slot of the oldest item.
    [[nodiscard]] uint32_t front() const {
        assert(!empty());
        return tail_ % N;
    }
    void pop() {
        assert(!empty());
        ++tail_;
    }

private:
    uint32_t head_ = 0, tail_ = 0;
};

}  // namespace glcb
