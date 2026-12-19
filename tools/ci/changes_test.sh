#!/usr/bin/env bash
# Feature: tools/ci/changes.sh says which jobs the files of a change call for.
# Run by the `changes` job before it trusts the answer.
set -euo pipefail
cd "$(dirname "$0")"

failed=0
# expect <scenario> <code> <native> <file>...
expect() {
    local scenario="$1" code="$2" native="$3"
    shift 3
    local got
    got="$(printf '%s\n' "$@" | ./changes.sh | tr '\n' ' ')"
    if [ "$got" != "code=$code native=$native " ]; then
        echo "FAIL: $scenario: got '$got', expected 'code=$code native=$native '"
        failed=1
    fi
}

# Scenario: a change to the documents alone
#   Given a pull request that changes the readme and two files under docs/
#   When its files are classified
#   Then no job has anything to build, and the graphics card nothing to time
expect "documents alone" false false README.md docs/testing.md docs/measurements.md

# Scenario: a change to the working rules alone
#   Given a pull request that changes only CLAUDE.md
#   When its files are classified
#   Then no job has anything to build
expect "the working rules alone" false false CLAUDE.md

# Scenario: a change to the review alone
#   Given a pull request that changes only the workflow that has Claude review
#   When its files are classified
#   Then no job has anything to build: that workflow builds nothing and runs
#     by itself
expect "the review alone" false false .github/workflows/review.yml

# Scenario: a change to the review beside the workflow that builds
#   Given a pull request that changes both workflows
#   When its files are classified
#   Then the one that builds decides: everything runs
expect "the review beside ci" true true .github/workflows/review.yml .github/workflows/ci.yml

# Scenario: a change to a suite that needs no GL
#   Given a pull request that changes a unit suite and an integration suite
#   When its files are classified
#   Then the jobs build and test
#   But the benchmark program on the card would time what it timed before
expect "suites that need no GL" true false test/unit/arena_test.cc test/integration/compute_test.cc

# Scenario: a change to the library
#   Given a pull request that changes a header of the library
#   When its files are classified
#   Then the jobs build and test, and the card times the benchmark program
expect "the library" true true glcb/glcb.h

# Scenario: a change to the benchmark, beside a document
#   Given a pull request that changes a story and the document on benchmarks
#   When its files are classified
#   Then the one file that is code decides: everything runs
expect "a benchmark beside a document" true true docs/benchmarks.md bench/story.h

# Scenario: a change to the real driver's tier
#   Given a pull request that changes the headless context
#   When its files are classified
#   Then the card times the benchmark program, which runs on that context
expect "the real driver's tier" true true test/real_gl/headless.h

# Scenario: a change to the smoke page
#   Given a pull request that changes the smoke program and the page runner
#   When its files are classified
#   Then the jobs build and test: the card opens the pages
#   But the benchmark program is the one it was
expect "the smoke page" true false test/wasm/smoke.cc tools/wasm/page.js

# Scenario: a change to a demo
#   Given a pull request that changes a header of a demo and its unit suite
#   When its files are classified
#   Then the jobs build and test
#   But the benchmark program reaches no demo: the card would time what it
#     timed before
expect "a demo" true false demo/race_problem.h test/unit/race_problem_test.cc

# Scenario: a file nobody has classified
#   Given a pull request that changes a file in a directory that is new
#   When its files are classified
#   Then everything runs: an unknown file is taken for code the card must time
expect "an unknown file" true true vendor/new.h

# Scenario: a change to the workflow itself
#   Given a pull request that changes the workflow
#   When its files are classified
#   Then everything runs, so that the change is seen to work
expect "the workflow" true true .github/workflows/ci.yml

# Scenario: a file called like a document, in the library
#   Given a pull request that changes glcb/docs/notes.txt
#   When its files are classified
#   Then it is code: docs/ means the directory at the root
expect "docs/ deeper down" true true glcb/docs/notes.txt

# Scenario: a document in a directory of code
#   Given a pull request that changes bench/README.md
#   When its files are classified
#   Then no job has anything to build: a .md file is a document wherever it is
expect "a .md file among code" false false bench/README.md

# Scenario: no files at all
#   Given a pull request with an empty list of files
#   When it is classified
#   Then everything runs: nothing was shown to be skippable
got="$(printf '' | ./changes.sh | tr '\n' ' ')"
if [ "$got" != "code=true native=true " ]; then
    echo "FAIL: no files at all: got '$got'"
    failed=1
fi

# Scenario: a list whose last line does not end
#   Given a list of two files, a document and then a header of the library,
#     with no line break after the header
#   When it is classified
#   Then the header counts: the jobs build and test
got="$(printf 'docs/a.md\nglcb/glcb.h' | ./changes.sh | tr '\n' ' ')"
if [ "$got" != "code=true native=true " ]; then
    echo "FAIL: a list whose last line does not end: got '$got'"
    failed=1
fi

# Scenario: a header moved into the documents
#   Given a pull request that moves a header of the library under docs/ and
#     calls it a document
#   When its files are listed and classified
#   Then the path the header left is among them, and the jobs build and test:
#     what was built from it is gone
here="$PWD"
repo="$(mktemp -d)"
trap 'rm -rf "$repo"' EXIT
commit() {
    git -C "$repo" -c user.name=test -c user.email=test@example.com -c commit.gpgsign=false \
        commit -q -m "$1"
}
git -C "$repo" init -q
mkdir -p "$repo/glcb" "$repo/docs"
printf '%s\n' '// a header' 'int one();' 'int two();' 'int three();' > "$repo/glcb/old.h"
git -C "$repo" add -A
commit "a header"
git -C "$repo" mv glcb/old.h docs/old.md
commit "the header becomes a document"
listed="$(cd "$repo" && "$here/changed.sh" HEAD^1 HEAD)"
got="$(printf '%s\n' "$listed" | ./changes.sh | tr '\n' ' ')"
if [ "$got" != "code=true native=true " ]; then
    echo "FAIL: a header moved into the documents: listed '$(echo "$listed" | tr '\n' ' ')', got '$got'"
    failed=1
fi

if [ "$failed" -ne 0 ]; then exit 1; fi
echo "changes_test: PASS"
