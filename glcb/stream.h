// stream.h — the byte stream commands are recorded into.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace glcb {

constexpr size_t alignUp(size_t v, size_t a) { return (v + a - 1) / a * a; }

// Append-only sequence of records: {op, size} header, a POD payload, optional
// trailing bytes, padding to 8. Writing and reading go through memcpy, so the
// stream has no alignment or aliasing requirements of its own.
class Stream {
public:
    struct Record {
        uint32_t op = 0;
        uint32_t size = 0;               // payload + trailing bytes + padding
        const uint8_t* bytes = nullptr;  // start of the payload

        template <class T>
        [[nodiscard]] T as() const {
            T c{};
            std::memcpy(&c, bytes, sizeof c);
            return c;
        }
        // Start of the trailing bytes behind a payload of type T.
        template <class T>
        [[nodiscard]] const uint8_t* after() const { return bytes + sizeof(T); }
    };

    class Reader {
    public:
        explicit Reader(const Stream& s) : p_(s.data_.data()), end_(p_ + s.data_.size()) {}
        bool next(Record& r) {
            if (p_ == end_) return false;
            Header h{};
            std::memcpy(&h, p_, sizeof h);
            r.op = h.op;
            r.size = h.size;
            r.bytes = p_ + sizeof h;
            p_ += sizeof h + h.size;
            return true;
        }

    private:
        const uint8_t* p_;
        const uint8_t* end_;
    };

    template <class T>
    void push(uint32_t op, const T& payload) { close(open(op, payload)); }

    // open(), any number of blob()s, close(): a record with trailing bytes.
    template <class T>
    [[nodiscard]] size_t open(uint32_t op, const T& payload) {
        static_assert(std::is_trivially_copyable<T>::value, "payloads are POD");
        const size_t at = data_.size();
        const Header h{op, 0};
        blob(&h, sizeof h);
        blob(&payload, sizeof payload);
        return at;
    }
    void blob(const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        data_.insert(data_.end(), b, b + n);
    }
    void close(size_t at) {
        data_.resize(alignUp(data_.size(), 8));
        const uint32_t size = uint32_t(data_.size() - at - sizeof(Header));
        std::memcpy(data_.data() + at + offsetof(Header, size), &size, sizeof size);
    }

    void clear() { data_.clear(); }
    [[nodiscard]] bool empty() const { return data_.empty(); }
    [[nodiscard]] size_t bytes() const { return data_.size(); }
    [[nodiscard]] size_t capacity() const { return data_.capacity(); }

private:
    struct Header {
        uint32_t op, size;
    };
    std::vector<uint8_t> data_;
};

}  // namespace glcb
