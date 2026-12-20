#!/usr/bin/env bash
# Builds the targets tagged "wasm" with emcc and runs them: the tests under
# node (bazel test --config=wasm //...), the smoke page, the benchmark page
# and the race's page in headless Chrome (software WebGL2). Prints one line per test and what each
# page reports; exits 0 if all of them pass, 1 otherwise.
#
#   tools/wasm/run.sh
#   CHROME=chromium tools/wasm/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

chrome="${CHROME:-}"
if [ -z "$chrome" ]; then
    for candidate in google-chrome google-chrome-stable chromium chromium-browser; do
        if command -v "$candidate" >/dev/null 2>&1; then
            chrome="$candidate"
            break
        fi
    done
fi
[ -n "$chrome" ] || { echo "no Chrome found; set CHROME=/path/to/chrome" >&2; exit 2; }
command -v node >/dev/null 2>&1 || { echo "no node found (tools/wasm/page.js needs one)" >&2; exit 2; }

status=0
if log="$(bazel test --config=wasm //... 2>&1)"; then
    echo "$log" | grep -E '^//.* PASSED|^Executed|Elapsed time|processes:'
else
    echo "$log"
    status=1
fi

# Scenario: the "wasm" tag splits the workspace in two
#   Given the targets and tests a plain build selects, and those --config=wasm selects
#   When both are counted against the selection with no tag filter at all
#   Then they add up to it: nothing is built by both, nothing by neither
#   And every rule that builds or runs WebAssembly is on the wasm side
found() {
    bazel test --nobuild "$@" //... 2>&1 |
        sed -n 's/^INFO: Found \([0-9]*\) targets and \([0-9]*\) test targets.*/\1 \2/p'
}
read -r host_targets host_tests <<<"$(found)"
read -r wasm_targets wasm_tests <<<"$(found --config=wasm)"
read -r all_targets all_tests <<<"$(found --build_tag_filters= --test_tag_filters=)"
split="host $host_targets targets, $host_tests tests + wasm $wasm_targets, $wasm_tests = all $all_targets, $all_tests"
if [ "$((host_targets + wasm_targets))" -eq "$all_targets" ] && [ "$((host_tests + wasm_tests))" -eq "$all_tests" ]; then
    echo "tag split: $split"
else
    echo "tag split is off: $split"
    status=1
fi
untagged="$(bazel query 'kind("wasm_cc_binary|wasm_node_test", //...) except attr(tags, "[\[ ]wasm[,\]]", //...)' 2>/dev/null)"
if [ -n "$untagged" ]; then
    echo "not tagged \"wasm\": $untagged"
    status=1
fi

# The one test that has to fail (see test/wasm/BUILD.bazel). Bazel exits 3
# when a test fails and with something else when it could not build or run it.
code=0
bazel test --config=wasm //test/wasm:exit_status_mismatch >/dev/null 2>&1 || code=$?
if [ "$code" -eq 3 ]; then
    echo "//test/wasm:exit_status_mismatch                                         FAILED, as it must"
else
    echo "//test/wasm:exit_status_mismatch: bazel exited $code, expected 3 (a failed test)"
    status=1
fi

if title="$(node tools/wasm/page.js "$chrome" test/wasm/smoke.html)"; then
    :
else
    status=1
fi
echo "test/wasm/smoke.html: $title"

# The benchmark page, cut short: on a CPU rasterizer its times say nothing,
# but every story has to compute what it times.
if report="$(node tools/wasm/page.js "$chrome" 'bench/dispatch_page.html?quick')"; then
    :
else
    status=1
fi
echo "bench/dispatch_page.html?quick: $report"
# Scenario: the solve stories are among the cases the page ran
#   Given the page's report of a run that passed
#   When its table is read
#   Then it has a row for Jacobi and one for conjugate gradients
case "$report" in
    *relax/grid*cg/grid*) ;;
    *)
        echo "bench/dispatch_page.html?quick: no row for relax/grid and cg/grid"
        status=1
        ;;
esac
# Scenario: under its table the page says how this driver rounds an iteration of conjugate gradients
#   Given the page's report of a run that passed
#   When what follows the table is read
#   Then an iteration is taken apart in seven lines, an operation each
#   And a solve on each of two grids is held against the eight ways a CPU might round it
case "$report" in
    *"A p: "*"p.q by 64: "*"r.r by 64: "*"a / b: "*"x + alpha p: "*"r - alpha q: "*"r + beta p: "*"cg over 1024 after 16 iterations"*"every operation rounded: "*"fused updates, fused dot products: "*"cg over 65536 after 16 iterations"*"every operation rounded: "*"fused updates, fused dot products: "*) ;;
    *)
        echo "bench/dispatch_page.html?quick: the report does not say how the driver rounds an iteration"
        status=1
        ;;
esac

# Scenario: a benchmark page whose numbers are not what it computed fails
#   Given the page told to expect one step more than each case runs
#   When it runs
#   Then it reports FAIL
#   And every story is among the failures: counted steps, floats and solves alike
wrong="$(node tools/wasm/page.js "$chrome" 'bench/dispatch_page.html?quick&expect_extra_step' | head -n 1 || true)"
case "$wrong" in
    FAIL*step/feedback\ over*gather/feedback\ over*step/grid\ over*gather/grid\ over*blend/feedback\ over*blend/grid\ over*relax/grid\ over*cg/grid\ over*)
        echo "bench/dispatch_page.html?quick&expect_extra_step: FAIL in every story, as it must"
        ;;
    *)
        echo "bench/dispatch_page.html?quick&expect_extra_step: expected FAIL in every story, got: $wrong"
        status=1
        ;;
esac

# Scenario: floats whose last step is not what the CPU computes fail the page by themselves
#   Given the page told that the CPU takes one step more in the blend story's step after the timing
#   When it runs
#   Then it reports FAIL, for the blend story over buffers and over textures and for nothing else
last="$(node tools/wasm/page.js "$chrome" 'bench/dispatch_page.html?quick&expect_extra_last_step' | head -n 1 || true)"
case "$last" in
    *step/*\ over* | *gather/*\ over* | *relax/*\ over* | *cg/*\ over*)
        echo "bench/dispatch_page.html?quick&expect_extra_last_step: a counted story or a solve failed: $last"
        status=1
        ;;
    FAIL*blend/feedback\ over*blend/grid\ over*)
        echo "bench/dispatch_page.html?quick&expect_extra_last_step: FAIL in the blend story alone, as it must"
        ;;
    *)
        echo "bench/dispatch_page.html?quick&expect_extra_last_step: expected FAIL in the blend story, got: $last"
        status=1
        ;;
esac

# Scenario: a device that did not make the copies a story calls for fails the page by itself
#   Given the page told to expect one copy more than each case's steps call for
#   When it runs
#   Then it reports FAIL
#   And every story is among the failures: the one that copies every step and those that copy nothing,
#     the solves among them
copies="$(node tools/wasm/page.js "$chrome" 'bench/dispatch_page.html?quick&expect_extra_copy' | head -n 1 || true)"
case "$copies" in
    FAIL*step/feedback\ over*gather/feedback\ over*step/grid\ over*gather/grid\ over*blend/feedback\ over*blend/grid\ over*relax/grid\ over*cg/grid\ over*)
        echo "bench/dispatch_page.html?quick&expect_extra_copy: FAIL in every story, as it must"
        ;;
    *)
        echo "bench/dispatch_page.html?quick&expect_extra_copy: expected FAIL in every story, got: $copies"
        status=1
        ;;
esac

# Scenario: a run that took fewer solves than its steps make fails the page by itself
#   Given the page told to expect one solve more than each solve story restarted
#   When it runs
#   Then it reports FAIL, for Jacobi and for conjugate gradients and for nothing else
solves="$(node tools/wasm/page.js "$chrome" 'bench/dispatch_page.html?quick&expect_extra_solve' | head -n 1 || true)"
case "$solves" in
    *step/*\ over* | *gather/*\ over* | *blend/*\ over*)
        echo "bench/dispatch_page.html?quick&expect_extra_solve: a story with no solves failed: $solves"
        status=1
        ;;
    FAIL*relax/grid\ over*cg/grid\ over*)
        echo "bench/dispatch_page.html?quick&expect_extra_solve: FAIL in the solve stories alone, as it must"
        ;;
    *)
        echo "bench/dispatch_page.html?quick&expect_extra_solve: expected FAIL in the solve stories, got: $solves"
        status=1
        ;;
esac

# Scenario: the race's page judges its first race, across a slab of water and in vacuum
#   Given the race page on a grid of 64 a side, across the slab or in vacuum
#   When the conjugate gradients with Jacobi's preconditioner get no further
#   Then it reports PASS: they solved the problem where Jacobi, in as many steps, had not; across the slab the
#     conjugate gradients without a preconditioner had not either, and in vacuum they came to the same; and each
#     residual the device summed is the CPU's of the x read back
for medium in "" "&medium=vacuum"; do
    query="demo/race.html?side=64${medium}&report"
    if race="$(node tools/wasm/page.js "$chrome" "$query")"; then
        :
    else
        status=1
    fi
    echo "$query: $race"
done
# Scenario: the race's page races no grid smaller than 32 a side
#   Given the race page asked for a grid of 8 a side, where conjugate gradients reach r.z = 0, and then 0 / 0, before
#     they are judged to get no further
#   When the conjugate gradients with Jacobi's preconditioner get no further
#   Then it reports PASS, of a grid of 32 by 32
said="$(node tools/wasm/page.js "$chrome" 'demo/race.html?side=8&report' || true)"
case "$said" in
    "PASS |"*"a grid of 32 by 32 "*)
        echo "demo/race.html?side=8&report: PASS on a grid of 32 by 32, as it must"
        ;;
    *)
        echo "demo/race.html?side=8&report: expected PASS on a grid of 32 by 32, got: $said"
        status=1
        ;;
esac
# Scenario: a race page that holds a residual to another solver's x fails, on that residual
#   Given the race page told to hold the residual of one solver to another's x
#   When the conjugate gradients with Jacobi's preconditioner get no further
#   Then it reports FAIL, for the residual it was told to hold to the wrong x
for wrong in "expect_jacobi_x_for_cg|conjugate gradients without a preconditioner" "expect_cg_x_for_jacobi|Jacobi" \
    "expect_cg_x_for_pcg|conjugate gradients with Jacobi's preconditioner"; do
    query="demo/race.html?side=64&report&${wrong%%|*}"
    solver="${wrong#*|}"
    said="$(node tools/wasm/page.js "$chrome" "$query" | head -n 1 || true)"
    case "$said" in
        "FAIL | the device's residual of $solver is "*)
            echo "$query: FAIL for the residual of $solver, as it must"
            ;;
        *)
            echo "$query: expected FAIL for the residual of $solver, got: $said"
            status=1
            ;;
    esac
done
exit "$status"
