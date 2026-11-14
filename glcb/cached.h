// cached.h — one slot of the redundant-state filter.
#pragma once

#include <cassert>

namespace glcb {

// What the device believes one piece of GL state currently is. Starts
// unknown, so the first set() always reports a change, whatever the value.
template <class T>
class Cached {
public:
    // Records `v`; true if GL has to be told (unknown or different).
    bool set(const T& v) {
        if (known_ && value_ == v) return false;
        value_ = v;
        known_ = true;
        return true;
    }
    [[nodiscard]] bool is(const T& v) const { return known_ && value_ == v; }
    [[nodiscard]] bool known() const { return known_; }
    [[nodiscard]] const T& value() const {
        assert(known_);
        return value_;
    }
    void reset() { known_ = false; }

private:
    T value_{};
    bool known_ = false;
};

}  // namespace glcb
