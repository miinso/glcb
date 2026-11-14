#!/usr/bin/env bash
# Builds the targets tagged "wasm" with emcc and runs them: the unit suites in
# node, the smoke page in headless Chrome (software WebGL2). Prints one line
# per suite and the page title; exits 0 if all of them pass, 1 otherwise.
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
command -v node >/dev/null 2>&1 || { echo "no node found" >&2; exit 2; }

if ! log="$(bazel build --config=wasm //... 2>&1)"; then
    echo "$log" >&2
    exit 2
fi

status=0
suites=0
for suite in bazel-bin/test/unit/*_test.js; do
    [ -e "$suite" ] || continue
    suites=$((suites + 1))
    if result="$(node "$suite" 2>&1)" && summary="$(echo "$result" | grep -F '[  PASSED  ]')"; then
        printf '%-22s %s\n' "$(basename "$suite" .js)" "$summary"
    else
        echo "$result"
        printf '%-22s FAIL\n' "$(basename "$suite" .js)"
        status=1
    fi
done
[ "$suites" -gt 0 ] || { echo "no unit suite was built for wasm"; status=1; }

if title="$(node tools/wasm/page.js "$chrome" test/wasm/smoke.html)"; then
    :
else
    status=1
fi
echo "smoke                  $title"
exit "$status"
