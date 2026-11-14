#!/usr/bin/env bash
# Records the mock GL trace and replays it in headless Chrome (software WebGL2).
# Prints the page title and exits 0 on PASS, 1 otherwise.
#
#   tools/replay/run.sh
#   CHROME=chromium tools/replay/run.sh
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

if ! log="$(bazel run //tools/replay:dump_trace -- "$PWD/tools/replay/trace.js" 2>&1)"; then
    echo "$log" >&2
    exit 2
fi

title="$("$chrome" --headless=new --no-sandbox --disable-gpu-sandbox \
    --use-angle=swiftshader --enable-unsafe-swiftshader \
    --allow-file-access-from-files --virtual-time-budget=4000 \
    --dump-dom "file://$PWD/tools/replay/index.html" 2>/dev/null |
    grep -o '<title>.*</title>' | sed -e 's/<[^>]*>//g' || true)"
echo "${title:-no title: the page did not load}"
case "$title" in PASS*) exit 0 ;; *) exit 1 ;; esac
