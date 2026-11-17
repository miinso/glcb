#!/usr/bin/env bash
# For a Claude Code cloud session only. There, github.com serves git reads of
# public repositories but answers 403 to their source archives
# (github.com/<owner>/<repo>/archive/<ref>.tar.gz), which is how the emsdk
# module, one of its dependencies and Google Benchmark are fetched. This rebuilds those archives
# from a git clone, byte for byte (Bazel still checks each against the sha256
# its registry records), and points Bazel at them through user.bazelrc, which
# is machine-local and never checked in. Safe to run again.
#
#   tools/cloud/github_archives.sh            # the archives listed below
#   tools/cloud/github_archives.sh <url>...   # plus the ones a failed fetch names
set -euo pipefail
cd "$(dirname "$0")/../.."

# The emsdk and benchmark tags are the bazel_dep versions in MODULE.bazel;
# bats-core is pinned by bazel_lib, which emsdk depends on.
version() { sed -n "s/^bazel_dep(name = \"$1\", version = \"\([^\"]*\)\".*/\1/p" MODULE.bazel; }
urls=(
    "https://github.com/emscripten-core/emsdk/archive/refs/tags/$(version emsdk).tar.gz"
    "https://github.com/bats-core/bats-core/archive/v1.10.0.tar.gz"
    "https://github.com/google/benchmark/archive/refs/tags/v$(version google_benchmark).tar.gz"
    "$@"
)

root="${GLCB_DISTDIR:-$HOME/.cache/glcb-distdir}"
touch user.bazelrc
for url in "${urls[@]}"; do
    rest="${url#https://github.com/}"
    owner="${rest%%/*}"
    rest="${rest#*/}"
    repo="${rest%%/*}"
    ref="${rest#*/archive/}"
    ref="${ref%.tar.gz}"
    ref="${ref#refs/tags/}"
    # One directory per archive: Bazel looks a file up by its base name, and
    # two repositories can both have a v1.0.0.tar.gz.
    dir="$root/$owner-$repo-${ref//\//_}"
    file="$dir/$(basename "$url")"
    if [ ! -f "$file" ]; then
        tmp="$(mktemp -d)"
        git -c advice.detachedHead=false clone -q --depth 1 --branch "$ref" "https://github.com/$owner/$repo" "$tmp/src"
        mkdir -p "$dir"
        # GitHub's archive of a tag: `git archive` with the prefix <repo>-<tag
        # without its leading v>/, gzipped without a timestamp.
        git -C "$tmp/src" archive --format=tar --prefix="$repo-${ref#v}/" HEAD | gzip -n >"$file"
        rm -rf "$tmp"
    fi
    line="common --distdir=$dir"
    grep -qxF "$line" user.bazelrc || echo "$line" >>user.bazelrc
    echo "$file"
done
