// Feature: the dispatch benchmarks run on the real driver and say so through
// the program's exit status when a result is wrong. The benchmark program is
// run as it is, for one timed iteration of each benchmark.
#include <gtest/gtest.h>

#include <cstdlib>
#include <string>

#include <sys/wait.h>

namespace {

// The exit status of the benchmark program run with `flags`, or -1 if it did not exit.
int run(const std::string& flags) {
    const int status = std::system(("bench/dispatch_bench --benchmark_min_time=1x " + flags).c_str());
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

}  // namespace

// Scenario: every benchmark runs and computes what it times
//   Given the dispatch benchmarks, over buffers and over textures
//   When each runs for one timed iteration
//   Then the program exits with 0: the arrays hold what the steps add up to
//     and the context reported no error
TEST(DispatchBench, EveryBenchmarkComputesWhatItTimes) {
    // Given / When
    const int status = run("");

    // Then
    EXPECT_EQ(status, 0);
}

// Scenario: a benchmark whose numbers are wrong fails the run
//   Given the benchmarks of the step kernel over 1024 elements
//   When they run expecting one step more than they do
//   Then the program exits with 1
TEST(DispatchBench, AWrongResultFailsTheRun) {
    // Given / When
    const int status = run("--benchmark_filter=step/.*/n:1024/ --expect_extra_step");

    // Then
    EXPECT_EQ(status, 1);
}

// Scenario: floats that are not what the CPU computes fail the run
//   Given the benchmarks of the blend kernel over 1024 elements
//   When they run with a CPU that takes one step more than they do
//   Then the program exits with 1
TEST(DispatchBench, FloatsFarFromTheCpusFailTheRun) {
    // Given / When
    const int status = run("--benchmark_filter=blend/.*/n:1024/ --expect_extra_step");

    // Then
    EXPECT_EQ(status, 1);
}

// Scenario: a flag the program does not know is refused
//   Given a flag that neither the program nor the benchmark library has
//   When the program is run with it
//   Then it exits with 1 without running
TEST(DispatchBench, AnUnknownFlagIsRefused) {
    // Given / When
    const int status = run("--expect_extra_steps");

    // Then
    EXPECT_EQ(status, 1);
}
