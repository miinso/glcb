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
//   Given the dispatch benchmarks, over buffers and over textures, the solves with a part taken again
//     at their smallest size only: the larger ones are the same rows over more elements, each with a
//     reference solve of its own to wait for, and CI's windows job runs them all
//   When each runs for one timed iteration
//   Then the program exits with 0: the arrays hold what the steps add up to
//     and the context reported no error
TEST(DispatchBench, EveryBenchmarkComputesWhatItTimes) {
    // Given / When
    const int status = run("--benchmark_filter='-cg/grid/again/.*/n:(65536|1048576|4194304)/'");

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

// Scenario: a last step that is not what the CPU computes fails the run by itself
//   Given the benchmarks of the blend kernel over 1024 elements
//   When they run with a CPU that takes one step more only in the step after the timing
//   Then the program exits with 1: the accuracy run before the timing passed, the last step did not
TEST(DispatchBench, ALastStepFarFromTheCpusFailsTheRun) {
    // Given / When
    const int status = run("--benchmark_filter=blend/.*/n:1024/ --expect_extra_last_step");

    // Then
    EXPECT_EQ(status, 1);
}

// Scenario: the run that fails the blend story's last step leaves counted steps alone
//   Given the benchmarks of the step kernel over 1024 elements
//   When they run with that flag
//   Then the program exits with 0
TEST(DispatchBench, TheLastStepFlagLeavesCountedStepsAlone) {
    // Given / When
    const int status = run("--benchmark_filter=step/.*/n:1024/ --expect_extra_last_step");

    // Then
    EXPECT_EQ(status, 0);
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

// Scenario: a backend that is asked for by name and starts runs the benchmarks
//   Given the backend that needs no display, by its name
//   When the step kernel over 1024 elements in textures runs on it
//   Then the program exits with 0: the name is the program's own flag, not one the benchmark library is left to refuse
TEST(DispatchBench, ABackendAskedForByNameRunsTheBenchmarks) {
    // Given / When
    const int status = run("--benchmark_filter=step/grid/repeat/n:1024/ --angle_backend=gles");

    // Then
    EXPECT_EQ(status, 0);
}

// Scenario: a backend the program does not know fails the run
//   Given a name that is no backend's
//   When the program is asked to draw with it
//   Then it exits with 1 before any benchmark runs: a table from another driver than the one asked for misleads
TEST(DispatchBench, AnUnknownBackendFailsTheRun) {
    // Given / When
    const int status = run("--benchmark_filter=step/grid/repeat/n:1024/ --angle_backend=direct3d");

    // Then
    EXPECT_EQ(status, 1);
}

// Scenario: a backend that cannot start fails the run
//   Given a machine with no display, where ANGLE cannot reach a desktop OpenGL driver
//   When the program is asked to draw with the OpenGL backend
//   Then it exits with 1: it does not fall back to the backend it uses when none is named
TEST(DispatchBench, ABackendThatCannotStartFailsTheRun) {
    // Given
    unsetenv("DISPLAY");
    unsetenv("WAYLAND_DISPLAY");

    // When
    const int status = run("--benchmark_filter=step/grid/repeat/n:1024/ --angle_backend=gl");

    // Then
    EXPECT_EQ(status, 1);
}

// Scenario: a count of copies that is not the story's fails the run
//   Given the gather benchmark over 1024 elements in buffers, which has an array copied before every step
//   When it runs expecting one copy more than its steps call for
//   Then the program exits with 1: every element was right, the copies were not
TEST(DispatchBench, ACountOfCopiesThatIsNotTheStorysFailsTheRun) {
    // Given / When
    const int status = run("--benchmark_filter=gather/feedback/repeat/n:1024/ --expect_extra_copy");

    // Then
    EXPECT_EQ(status, 1);
}

// Scenario: a story that copies nothing is held to that
//   Given the step benchmark over 1024 elements in textures, where nothing is gathered
//   When it runs expecting one copy
//   Then the program exits with 1
TEST(DispatchBench, AStoryThatCopiesNothingIsHeldToThat) {
    // Given / When
    const int status = run("--benchmark_filter=step/grid/repeat/n:1024/ --expect_extra_copy");

    // Then
    EXPECT_EQ(status, 1);
}

// Scenario: the float story is held to its copies as well
//   Given the blend benchmark over 1024 elements in buffers, whose floats are within what is allowed
//   When it runs expecting one copy
//   Then the program exits with 1
TEST(DispatchBench, TheFloatStoryIsHeldToItsCopiesAsWell) {
    // Given / When
    const int status = run("--benchmark_filter=blend/feedback/repeat/n:1024/ --expect_extra_copy");

    // Then
    EXPECT_EQ(status, 1);
}

// Scenario: a solve that is not the CPU's fails the run
//   Given the Jacobi and the conjugate gradient benchmarks over 1024 elements
//   When each runs with a CPU that takes one step more in its solve
//   Then the program exits with 1, for either
TEST(DispatchBench, ASolveThatIsNotTheCpusFailsTheRun) {
    // Given / When
    const int jacobi = run("--benchmark_filter=relax/grid/repeat/n:1024/ --expect_extra_step");
    const int cg = run("--benchmark_filter=cg/grid/dispatches/n:1024/ --expect_extra_step");

    // Then
    EXPECT_EQ(jacobi, 1);
    EXPECT_EQ(cg, 1);
}

// Scenario: a solve is held to copying nothing
//   Given the same two benchmarks, whose arrays all live in textures
//   When each runs expecting one copy
//   Then the program exits with 1, for either: the solves were right, the copies were not
TEST(DispatchBench, ASolveIsHeldToCopyingNothing) {
    // Given / When
    const int jacobi = run("--benchmark_filter=relax/grid/repeat/n:1024/ --expect_extra_copy");
    const int cg = run("--benchmark_filter=cg/grid/dispatches/n:1024/ --expect_extra_copy");

    // Then
    EXPECT_EQ(jacobi, 1);
    EXPECT_EQ(cg, 1);
}

// Scenario: the solve benchmarks are there to be run, and the last-step flag leaves them alone
//   Given the same two benchmarks, and a name no benchmark has
//   When the two run with the flag that fails the blend story's step after the timing
//   Then the program exits with 0: both ran and were right
//   And for the name no benchmark has it exits with 1, so a filter that matches nothing cannot pass for a run
TEST(DispatchBench, TheSolveBenchmarksRunAndAreRight) {
    // Given / When
    const int solves = run("--benchmark_filter='(relax|cg)/grid/.*/n:1024/' --expect_extra_last_step");
    const int none = run("--benchmark_filter=relaxed/grid/");

    // Then
    EXPECT_EQ(solves, 0);
    EXPECT_EQ(none, 1);
}

// Scenario: a run that took fewer solves than its steps make fails
//   Given the Jacobi and the conjugate gradient benchmarks over 1024 elements
//   When each runs expecting one solve more than it restarts
//   Then the program exits with 1, for either: the last solve was right, the count of solves was not
//   And the step benchmark, which has no solves, runs with that flag and exits with 0
TEST(DispatchBench, ARunThatTookFewerSolvesThanItsStepsMakeFails) {
    // Given / When
    const int jacobi = run("--benchmark_filter=relax/grid/repeat/n:1024/ --expect_extra_solve");
    const int cg = run("--benchmark_filter=cg/grid/dispatches/n:1024/ --expect_extra_solve");
    const int counted = run("--benchmark_filter=step/grid/repeat/n:1024/ --expect_extra_solve");

    // Then
    EXPECT_EQ(jacobi, 1);
    EXPECT_EQ(cg, 1);
    EXPECT_EQ(counted, 0);
}

// Scenario: the CPU's solves by Eigen are there to be run, and are the reference's
//   Given the Jacobi and the conjugate gradient benchmarks that Eigen takes over 1024 unknowns, with no device
//   When each runs for one timed iteration
//   Then the program exits with 0: Eigen's x is within what it is allowed of the reference's
TEST(DispatchBench, TheSolvesByEigenRunAndAreRight) {
    // Given / When
    const int jacobi = run("--benchmark_filter=relax/eigen/n:1024/");
    const int cg = run("--benchmark_filter=cg/eigen/n:1024/");

    // Then
    EXPECT_EQ(jacobi, 0);
    EXPECT_EQ(cg, 0);
}

// Scenario: a solve by Eigen that is not the reference's fails the run
//   Given the same two benchmarks
//   When each runs with a reference that takes one step more in its solve
//   Then the program exits with 1, for either
TEST(DispatchBench, ASolveByEigenThatIsNotTheReferencesFailsTheRun) {
    // Given / When
    const int jacobi = run("--benchmark_filter=relax/eigen/n:1024/ --expect_extra_step");
    const int cg = run("--benchmark_filter=cg/eigen/n:1024/ --expect_extra_step");

    // Then
    EXPECT_EQ(jacobi, 1);
    EXPECT_EQ(cg, 1);
}

// Scenario: a run by Eigen that took fewer steps than its time is divided by fails
//   Given the same two benchmarks
//   When each runs expecting one solve more than it takes
//   Then the program exits with 1, for either: the last solve was right, the count of steps was not
TEST(DispatchBench, ARunByEigenThatTookFewerStepsThanItsTimeIsDividedByFails) {
    // Given / When
    const int jacobi = run("--benchmark_filter=relax/eigen/n:1024/ --expect_extra_solve");
    const int cg = run("--benchmark_filter=cg/eigen/n:1024/ --expect_extra_solve");

    // Then
    EXPECT_EQ(jacobi, 1);
    EXPECT_EQ(cg, 1);
}

// Scenario: the flags that are about a device leave the CPU's solves alone
//   Given the same two benchmarks, which have no device to copy an array or to step floats on
//   When they run expecting a copy, and expecting the blend story's last step to be off
//   Then the program exits with 0 both times
TEST(DispatchBench, TheFlagsAboutADeviceLeaveTheSolvesByEigenAlone) {
    // Given / When
    const int copy = run("--benchmark_filter='(relax|cg)/eigen/n:1024/' --expect_extra_copy");
    const int last = run("--benchmark_filter='(relax|cg)/eigen/n:1024/' --expect_extra_last_step");

    // Then
    EXPECT_EQ(copy, 0);
    EXPECT_EQ(last, 0);
}

// Scenario: a row by Eigen says how Eigen took the solve, and it is the solver of the row's name
//   Given the Jacobi and the conjugate gradient benchmarks that Eigen takes over 1024 unknowns
//   When each runs and its row is read
//   Then Jacobi's row says the product with the sparse matrix, and no row of conjugate gradients does
//   And the conjugate gradients' row names Eigen's solver, and no row of Jacobi does
TEST(DispatchBench, ARowByEigenSaysHowEigenTookTheSolve) {
    // Given
    const std::string jacobi = "--benchmark_filter=relax/eigen/n:1024/", cg = "--benchmark_filter=cg/eigen/n:1024/";
    const std::string product = " | grep -q 'x = (b - R x) / 4, R sparse'";
    const std::string solver = " | grep -q 'Eigen::ConjugateGradient, no preconditioner'";

    // When / Then: grep exits with 0 if a row has the words and with 1 if none has
    EXPECT_EQ(run(jacobi + product), 0);
    EXPECT_EQ(run(jacobi + solver), 1);
    EXPECT_EQ(run(cg + solver), 0);
    EXPECT_EQ(run(cg + product), 1);
}

// Scenario: the solves Eigen takes with no matrix run too, are the reference's, and say what they are
//   Given the Jacobi and the conjugate gradient benchmarks that Eigen takes on the grid itself, over 1024 unknowns
//   When each runs for one timed iteration and its row is read
//   Then the program exits with 0: Jacobi's x is the reference's to the bit, the conjugate gradients' within a driver's allowance
//   And each row names Eigen's arrays and its own solver, and neither names what the solves with a matrix do
TEST(DispatchBench, TheSolvesByEigenWithNoMatrixRunAreRightAndSayWhatTheyAre) {
    // Given
    const std::string jacobi = "--benchmark_filter=relax/eigen_stencil/n:1024/";
    const std::string cg = "--benchmark_filter=cg/eigen_stencil/n:1024/";

    // When / Then: grep exits with 0 if a row has the words and with 1 if none has
    EXPECT_EQ(run(jacobi), 0);
    EXPECT_EQ(run(cg), 0);
    EXPECT_EQ(run(jacobi + " | grep -q 'Eigen arrays: x = (b + l + r + d + u) / 4, a row at a time'"), 0);
    EXPECT_EQ(run(cg + " | grep -q 'Eigen arrays: conjugate gradients, the stencil a row at a time'"), 0);
    EXPECT_EQ(run(jacobi + " | grep -q 'conjugate gradients'"), 1);
    EXPECT_EQ(run(cg + " | grep -q 'x = (b'"), 1);
    EXPECT_EQ(run(jacobi + " | grep -q 'sparse'"), 1);
    EXPECT_EQ(run(cg + " | grep -q 'Eigen::ConjugateGradient'"), 1);
}

// Scenario: a solve by Eigen with no matrix is held to the reference and to its steps as well
//   Given the same two benchmarks
//   When each runs with a reference that takes one step more, and then expecting one solve more than it takes
//   Then the program exits with 1 every time
//   And with the flags that are about a device it exits with 0: there is none
TEST(DispatchBench, ASolveByEigenWithNoMatrixIsHeldToTheReferenceAndToItsSteps) {
    for (const char* solve : {"relax/eigen_stencil", "cg/eigen_stencil"}) {
        // Given
        const std::string filter = std::string("--benchmark_filter=") + solve + "/n:1024/";

        // When / Then
        EXPECT_EQ(run(filter + " --expect_extra_step"), 1) << solve;
        EXPECT_EQ(run(filter + " --expect_extra_solve"), 1) << solve;
        EXPECT_EQ(run(filter + " --expect_extra_copy"), 0) << solve;
        EXPECT_EQ(run(filter + " --expect_extra_last_step"), 0) << solve;
    }
}

// Scenario: a row of a solve on the device says how many dispatches a step was
//   Given the solve benchmarks on the device over 1024 unknowns, a frame of which is four solves: 64 steps
//   When each runs for one timed iteration and its row is read
//   Then Jacobi's row says 1.0625 dispatches a step: 16 steps and a restart a solve
//   And the conjugate gradients' says 7.1875: seven an iteration, and the restart with its dot product
TEST(DispatchBench, ARowOfASolveOnTheDeviceSaysHowManyDispatchesAStepWas) {
    // Given
    const std::string jacobi = "--benchmark_filter=relax/grid/repeat/n:1024/";
    const std::string cg = "--benchmark_filter=cg/grid/dispatches/n:1024/";

    // When / Then: grep exits with 0 if a row has the words and with 1 if none has
    EXPECT_EQ(run(jacobi + " | grep -q 'draws/step=1.0625 '"), 0);
    EXPECT_EQ(run(cg + " | grep -q 'draws/step=7.1875 '"), 0);
}

// Scenario: each part of an iteration is timed by a solve that takes it four times more
//   Given the benchmarks of conjugate gradients with a part taken again, over 1024 unknowns
//   When each runs for one timed iteration, by itself and then after the plain solve
//   Then the program exits with 0 every time: the solve is the CPU's whichever part is taken again
//   And a row says its dispatches a step: four more for a kernel, eight more for a dot product of two stages
//   And a row says what its part takes only when the plain solve ran before it, which is what it is taken from
TEST(DispatchBench, EachPartOfAnIterationIsTimedByASolveThatTakesItFourTimesMore) {
    for (const char* part : {"apply", "pq", "advance", "rr", "direct"}) {
        // Given
        const bool dot = std::string(part) == "pq" || std::string(part) == "rr";
        const std::string alone = std::string("--benchmark_filter=cg/grid/again/") + part + "/n:1024/";
        const std::string after = std::string("--benchmark_filter='cg/grid/(dispatches|again/") + part + ")/n:1024/'";

        // When / Then
        EXPECT_EQ(run(alone), 0) << part;
        EXPECT_EQ(run(alone + (dot ? " | grep -q 'draws/step=15.1875 '" : " | grep -q 'draws/step=11.1875 '")), 0) << part;
        EXPECT_EQ(run(alone + " | grep -q 's/part='"), 1) << part;
        EXPECT_EQ(run(after), 0) << part;
        EXPECT_EQ(run(after + " | grep -q 's/part='"), 0) << part;
    }
}

// Scenario: a solve on the device is held to the dispatches it drew
//   Given the solve benchmarks on the device over 1024 unknowns, plain and with a part taken again
//   When each runs expecting one dispatch more than its steps call for
//   Then the program exits with 1 every time
//   And the solves by Eigen, which have no device, exit with 0
TEST(DispatchBench, ASolveOnTheDeviceIsHeldToTheDispatchesItDrew) {
    // Given
    const std::string flag = " --expect_extra_draw";

    // When / Then
    EXPECT_EQ(run("--benchmark_filter=relax/grid/repeat/n:1024/" + flag), 1);
    EXPECT_EQ(run("--benchmark_filter=cg/grid/dispatches/n:1024/" + flag), 1);
    EXPECT_EQ(run("--benchmark_filter=cg/grid/again/pq/n:1024/" + flag), 1);
    EXPECT_EQ(run("--benchmark_filter=cg/eigen/n:1024/" + flag), 0);
    EXPECT_EQ(run("--benchmark_filter=relax/eigen_stencil/n:1024/" + flag), 0);
}

// Scenario: the parts are timed on the grids the solve is timed on
//   Given the names of the benchmarks with a part taken again over 1024, 65536, 1048576 and 4194304 unknowns
//   When the program is asked to list them, without running them
//   Then it exits with 0 for each part at each size, and with 1 for a part an iteration does not have
//   And with 1 for Jacobi, a step of which has no parts to take again
TEST(DispatchBench, ThePartsAreTimedOnTheGridsTheSolveIsTimedOn) {
    // Given
    const std::string list = "--benchmark_list_tests --benchmark_filter=cg/grid/again/";

    // When / Then
    for (const char* part : {"apply", "pq", "advance", "rr", "direct"})
        for (const char* n : {"1024", "65536", "1048576", "4194304"})
            EXPECT_EQ(run(list + part + "/n:" + n + "/"), 0) << part << " " << n;
    EXPECT_EQ(run(list + "restart/n:1024/"), 1);
    EXPECT_EQ(run("--benchmark_list_tests --benchmark_filter=relax/grid/again/"), 1);
}

// Scenario: a device and Eigen are timed on the same four grids
//   Given the names of the solve benchmarks over 1024, 65536, 1048576 and 4194304 unknowns
//   When the program is asked to list those of the device and those by Eigen, without running them
//   Then it exits with 0 for each size and each solver, on the device and by Eigen with a matrix and with none:
//     a name no benchmark has exits with 1
//   And it exits with 1 for a size none of them has
TEST(DispatchBench, ADeviceAndEigenAreTimedOnTheSameFourGrids) {
    for (const char* n : {"1024", "65536", "1048576", "4194304"})
        for (const char* solve : {"relax/grid/repeat", "relax/eigen", "relax/eigen_stencil", "cg/grid/dispatches",
                                  "cg/eigen", "cg/eigen_stencil"}) {
            // Given / When
            const int status = run(std::string("--benchmark_list_tests --benchmark_filter=") + solve + "/n:" + n + "/");

            // Then
            EXPECT_EQ(status, 0) << solve << " over " << n;
        }
    EXPECT_EQ(run("--benchmark_list_tests --benchmark_filter=relax/eigen/n:16777216/"), 1);
}

// Scenario: the large grids are there when they are asked for, on the device alone
//   Given the names of the device's solve benchmarks over 16777216 and 67108864 unknowns
//   When the program is asked to list them with --large, and without it
//   Then with the flag it exits with 0 for both solvers and both sizes, and without it with 1: a run on a CPU
//     rasterizer does not take grids of 4096 and 8192 a side unasked
//   And with the flag it still exits with 1 for a solve by Eigen and for a part of an iteration over such a grid
TEST(DispatchBench, TheLargeGridsAreThereWhenAskedFor) {
    for (const char* n : {"16777216", "67108864"})
        for (const char* solve : {"relax/grid/repeat", "cg/grid/dispatches"}) {
            // Given
            const std::string list = std::string("--benchmark_list_tests --benchmark_filter=") + solve + "/n:" + n + "/";

            // When / Then
            EXPECT_EQ(run(list + " --large"), 0) << solve << " over " << n;
            EXPECT_EQ(run(list), 1) << solve << " over " << n;
        }
    EXPECT_EQ(run("--large --benchmark_list_tests --benchmark_filter=cg/eigen/n:16777216/"), 1);
    EXPECT_EQ(run("--large --benchmark_list_tests --benchmark_filter=cg/eigen_stencil/n:67108864/"), 1);
    EXPECT_EQ(run("--large --benchmark_list_tests --benchmark_filter=cg/grid/again/pq/n:16777216/"), 1);
}

// Scenario: the devices of a run can be held to smaller textures, and a solve is then judged as that context folds
//   Given the solves over 65536 unknowns, and devices held to textures of 1024 a side: the grid is 64 rows of 1024
//     there, where it is 16 rows of 4096 unheld, so the dot products are added in another order
//   When they run
//   Then the program exits with 0: the reference folded as the device did
//   And held to 64 a side, where 65536 unknowns fit no texture, it exits with 1
//   And it exits with 1 for a side that is no number, a number with something after it, or 0
TEST(DispatchBench, TheDevicesOfARunCanBeHeldToSmallerTextures) {
    // Given
    const std::string solves = "--benchmark_filter='(relax/grid/repeat|cg/grid/dispatches)/n:65536/' ";

    // When
    const int held = run(solves + "--texture_side=1024");
    const int tooSmall = run(solves + "--texture_side=64");
    const int noNumber = run(solves + "--texture_side=wide");
    const int numberAndMore = run(solves + "--texture_side=1024x");
    const int zero = run(solves + "--texture_side=0");

    // Then
    EXPECT_EQ(held, 0);
    EXPECT_EQ(tooSmall, 1);
    EXPECT_EQ(noNumber, 1);
    EXPECT_EQ(numberAndMore, 1);
    EXPECT_EQ(zero, 1);
}
