// How a benchmark page sizes a run and sums up its samples. No GL here.
//
// A page cannot hand its loop to a benchmark library: it gets the clock of a
// browser, which is coarse on purpose (0.1 ms in Chrome, 1 ms in Firefox), and
// one run per frame. So a case is first tried with few steps, and the steps
// are doubled until a run is long enough for that clock; then that run is
// repeated and the times are summed up.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace bench {

// The steps of the next trial, after one of `steps` steps took `ms`: twice as
// many while the trial was shorter than `wantedMs` and twice as many are no
// more than `most`. The same number back means: measure with this.
inline uint32_t nextSteps(uint32_t steps, double ms, double wantedMs, uint32_t most) {
    if (ms >= wantedMs || steps > most / 2) return steps;
    return steps * 2;
}

// The least of the samples is the run nothing got in the way of; the mean is
// what a run costs with whatever does.
struct Summary {
    size_t count = 0;
    double min = 0.0, mean = 0.0;
};

inline Summary summarize(const std::vector<double>& samples) {
    Summary s;
    s.count = samples.size();
    if (samples.empty()) return s;
    s.min = samples.front();
    double sum = 0.0;
    for (const double sample : samples) {
        s.min = std::min(s.min, sample);
        sum += sample;
    }
    s.mean = sum / double(samples.size());
    return s;
}

}  // namespace bench
