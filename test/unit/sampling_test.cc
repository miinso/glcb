// Unit: bench/sampling.h, how a benchmark page sizes a run and sums up its samples
#include "bench/sampling.h"

#include <gtest/gtest.h>

#include <vector>

namespace {

using bench::nextSteps;
using bench::summarize;
using bench::Summary;

// Scenario: a trial that was too short to time is run again with twice the steps
//   Given a trial of 8 steps that took 3 ms, where 100 ms are wanted
//   When the steps of the next trial are asked for
//   Then they are 16
TEST(Sampling, ATrialThatWasTooShortDoublesItsSteps) {
    // Given
    const uint32_t steps = 8;
    const double took = 3.0, wanted = 100.0;
    // When
    const uint32_t next = nextSteps(steps, took, wanted, 4096);
    // Then
    EXPECT_EQ(next, 16u);
}

// Scenario: a trial that took long enough keeps its steps
//   Given trials of 8 steps that took exactly the 100 ms wanted, and more
//   When the steps of the next trial are asked for
//   Then they are still 8: this is the size to measure
TEST(Sampling, ATrialThatTookLongEnoughKeepsItsSteps) {
    // Given
    const uint32_t steps = 8;
    const double wanted = 100.0;
    // When
    const uint32_t atTheMark = nextSteps(steps, 100.0, wanted, 4096);
    const uint32_t beyond = nextSteps(steps, 250.0, wanted, 4096);
    // Then
    EXPECT_EQ(atTheMark, steps);
    EXPECT_EQ(beyond, steps);
}

// Scenario: the steps never grow past the most a run may take
//   Given a most of 4096 steps
//   When a trial of 4096 steps was too short, and one of 2048, and one of 3000
//   Then the first keeps its 4096, the second goes to 4096
//   And the third keeps its 3000, twice that being more than a run may take
TEST(Sampling, TheStepsStopAtTheMostARunMayTake) {
    // Given
    const uint32_t most = 4096;
    // When
    const uint32_t atTheMost = nextSteps(4096, 0.5, 100.0, most);
    const uint32_t halfWay = nextSteps(2048, 0.5, 100.0, most);
    const uint32_t between = nextSteps(3000, 0.5, 100.0, most);
    // Then
    EXPECT_EQ(atTheMost, 4096u);
    EXPECT_EQ(halfWay, 4096u);
    EXPECT_EQ(between, 3000u);
}

// Scenario: a trial the clock saw nothing of doubles like any short one
//   Given a clock too coarse for the trial: it took 0 ms
//   When the steps of the next trial are asked for
//   Then they are doubled
TEST(Sampling, ATrialTheClockSawNothingOfDoublesItsSteps) {
    // Given
    const double took = 0.0;
    // When
    const uint32_t next = nextSteps(2, took, 100.0, 4096);
    // Then
    EXPECT_EQ(next, 4u);
}

// Scenario: samples are summed up as their least and their mean
//   Given the samples 4, 2 and 9
//   When they are summed up
//   Then there are 3 of them, the least is 2 and the mean is 5
TEST(Sampling, SamplesAreSummedUpAsTheirLeastAndTheirMean) {
    // Given
    const std::vector<double> samples = {4.0, 2.0, 9.0};
    // When
    const Summary s = summarize(samples);
    // Then
    EXPECT_EQ(s.count, 3u);
    EXPECT_DOUBLE_EQ(s.min, 2.0);
    EXPECT_DOUBLE_EQ(s.mean, 5.0);
}

// Scenario: the least sample may be the first or the last
//   Given samples whose least comes first, and samples whose least comes last
//   When each is summed up
//   Then the least is found in both
TEST(Sampling, TheLeastSampleMayBeTheFirstOrTheLast) {
    // Given
    const std::vector<double> leastFirst = {1.5, 3.0, 2.0}, leastLast = {3.0, 2.0, 0.5};
    // When
    const Summary first = summarize(leastFirst), last = summarize(leastLast);
    // Then
    EXPECT_DOUBLE_EQ(first.min, 1.5);
    EXPECT_DOUBLE_EQ(last.min, 0.5);
}

// Scenario: no samples sum up to nothing
//   Given a GPU timer that reported no sample at all
//   When the samples are summed up
//   Then there are 0 of them, and the least and the mean are 0
TEST(Sampling, NoSamplesSumUpToNothing) {
    // Given
    const std::vector<double> none;
    // When
    const Summary s = summarize(none);
    // Then
    EXPECT_EQ(s.count, 0u);
    EXPECT_EQ(s.min, 0.0);
    EXPECT_EQ(s.mean, 0.0);
}

// Scenario: one sample is its own least and mean
//   Given a single sample of 7
//   When it is summed up
//   Then the least and the mean are both 7
TEST(Sampling, OneSampleIsItsOwnLeastAndMean) {
    // Given
    const std::vector<double> one = {7.0};
    // When
    const Summary s = summarize(one);
    // Then
    EXPECT_EQ(s.count, 1u);
    EXPECT_DOUBLE_EQ(s.min, 7.0);
    EXPECT_DOUBLE_EQ(s.mean, 7.0);
}

}  // namespace
