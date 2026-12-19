#!/usr/bin/env bash
# Reads the files of a change, one a line, and says what they call for:
#
#   code=false     every file is a document, or the workflow of the review,
#                  which builds nothing: no job has anything to build
#   native=false   no file can change what the benchmark program computes or
#                  how long it takes, so the graphics card need not time it
#
# A file is code unless it is known to be a document, and it reaches the
# benchmark program unless it is known not to: a path nobody has classified
# runs everything. So does an empty list.
set -euo pipefail

code=false
native=false
any=false
# `read` fails on a last line that no line break ends, and has read it.
while IFS= read -r file || [ -n "$file" ]; do
    [ -n "$file" ] || continue
    any=true
    case "$file" in
        *.md | docs/*) ;;
        .github/workflows/review.yml) ;;
        *) code=true ;;
    esac
    case "$file" in
        *.md | docs/*) ;;
        .github/workflows/review.yml) ;;
        test/unit/* | test/integration/* | test/mock_gl/* | test/wasm/* | demo/*) ;;
        tools/replay/* | tools/wasm/* | tools/gpu/* | tools/cloud/* | tools/ci/*) ;;
        tools/coverage.py | tools/tidy.py | tools/compile_commands.py | .clang-tidy) ;;
        *) native=true ;;
    esac
done

if [ "$any" = false ]; then
    code=true
    native=true
fi
echo "code=$code"
echo "native=$native"
