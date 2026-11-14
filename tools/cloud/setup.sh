#!/usr/bin/env bash
# Setup script for a Claude Code cloud environment that works on this repo.
# Paste the contents into the environment's "Setup script" field; it only uses
# apt, npm and pip, so it runs under "Limited" network access with package
# managers allowed. Safe to run again.
#
# The builds themselves need more than that. Add to the environment's allowed
# domains (or use "Full"):
#   bcr.bazel.build  mirror.bazel.build  releases.bazel.build
#   storage.googleapis.com               # Bazel's own downloads, and the Emscripten binaries
#   nodejs.org                           # node for emcc (bazel build --config=wasm)
#
# A cloud session cannot download GitHub source archives of repositories it
# was not started with, and the emsdk module is fetched as one. Run
# tools/cloud/github_archives.sh in the checkout once before the first build.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

sudo=""
[ "$(id -u)" -eq 0 ] || sudo="sudo"

# clang-tidy for tools/tidy.py; Mesa's software EGL/GLES for the real_gl tests.
$sudo apt-get update -qq
$sudo apt-get install -y -qq --no-install-recommends \
    clang-tidy libegl1 libgles2 libgl1-mesa-dri python3-pip

# Bazel through bazelisk (.bazelversion picks the release) and buildifier.
# A global npm install needs root unless npm's prefix is user-owned.
npm_global() { npm install -g "$1" || $sudo npm install -g "$1"; }
command -v bazel >/dev/null 2>&1 || npm_global @bazel/bazelisk
command -v buildifier >/dev/null 2>&1 || npm_global @bazel/buildifier

# clangd for `clangd --check` (compile_commands.json comes from tools/compile_commands.py).
command -v clangd >/dev/null 2>&1 || pip install --break-system-packages clangd

# tools/replay/run.sh also needs Chrome; the stock image has it. If yours does
# not, install google-chrome-stable here.
for tool in bazel buildifier clang-tidy clangd; do
    printf '%-12s %s\n' "$tool" "$(command -v "$tool" || echo MISSING)"
done
