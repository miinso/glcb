// hash.h — FNV-1a, the hash behind cache keys.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace glcb {

// Streaming FNV-1a, 64 bit. text() and u32() are for hashing structured data:
// text() feeds the length before the characters so adjacent fields cannot
// run together ("ab","c" vs "a","bc").
class Hasher {
public:
    Hasher& bytes(const void* p, size_t n) {
        const unsigned char* b = static_cast<const unsigned char*>(p);
        for (size_t i = 0; i < n; ++i) {
            h_ ^= b[i];
            h_ *= 0x100000001b3ull;
        }
        return *this;
    }
    Hasher& u32(uint32_t v) { return bytes(&v, sizeof v); }
    Hasher& text(const std::string& s) {
        u32(uint32_t(s.size()));
        return bytes(s.data(), s.size());
    }
    [[nodiscard]] uint64_t value() const { return h_; }

private:
    uint64_t h_ = 0xcbf29ce484222325ull;
};

inline uint64_t fnv1a(const std::string& text) { return Hasher().bytes(text.data(), text.size()).value(); }

}  // namespace glcb
