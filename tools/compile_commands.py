#!/usr/bin/env python3
"""Writes compile_commands.json for clangd from Bazel's action graph.

    python3 tools/compile_commands.py            # all targets
    python3 tools/compile_commands.py //test/... # some targets

Re-run after changing BUILD files or dependencies. Extra arguments that start
with "--" are passed to `bazel aquery` (for example --config=asan).

Headers get entries too, borrowed from a test that includes them, so clangd
does not have to guess flags for the header-only library.
"""
import glob
import json
import os
import subprocess
import sys

# Flags Bazel passes to gcc that clang does not understand.
DROP = {"-fno-canonical-system-headers", "-Wunused-but-set-parameter", "-Wno-free-nonheap-object"}
# Headers borrow the flags of a source file that includes them: (donor, globs).
HEADER_DONORS = [
    ("test/integration/flecs_module_test.cc", ["glcb/*.h", "test/*.h", "test/mock_gl/**/*.h"]),
    ("test/real_gl/webgl_compat_test.cc", ["test/real_gl/**/*.h"]),
]

def bazel(*args):
    return subprocess.check_output(["bazel", *args], text=True, stderr=subprocess.DEVNULL).strip()


def main():
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    targets = " + ".join(a for a in sys.argv[1:] if not a.startswith("--")) or "//..."
    workspace = bazel("info", "workspace")
    os.chdir(workspace)
    execroot = bazel("info", *flags, "execution_root")
    external = os.path.join(bazel("info", "output_base"), "external") + "/"
    graph = json.loads(bazel("aquery", *flags, f'mnemonic("CppCompile", {targets})', "--output=jsonproto"))

    def absolute(arg):
        # Paths are relative to the execroot; point them at places that exist
        # from the workspace so clangd opens the real files.
        for prefix in ("", "-I"):
            if arg.startswith(prefix + "external/"):
                return prefix + external + arg[len(prefix) + len("external/"):]
            if arg.startswith(prefix + "bazel-out/"):
                return prefix + os.path.join(execroot, arg[len(prefix):])
        return arg

    commands = {}
    for action in graph.get("actions", []):
        args = action["arguments"]
        if "-c" not in args:
            continue  # emcc's, listed after a --config=wasm build: its arguments are in a params file
        source = args[args.index("-c") + 1]
        if source.startswith(("external/", "bazel-out/")):
            continue  # third-party and generated sources
        kept, skip = [], False
        for arg in args:
            if skip:
                skip = False
            elif arg in ("-o", "-MF"):
                skip = True  # drop outputs; clangd only parses
            elif arg not in DROP and arg != "-MD":
                kept.append(absolute(arg))
        commands[source] = kept

    entries = [{"directory": workspace, "file": src, "arguments": args} for src, args in sorted(commands.items())]
    for donor_file, patterns in HEADER_DONORS:
        donor = commands.get(donor_file)
        if not donor:
            continue
        at = donor.index(donor_file)
        for pattern in patterns:
            for header in sorted(glob.glob(pattern, recursive=True)):
                entries.append({"directory": workspace, "file": header,
                                "arguments": donor[:at] + ["-xc++", header] + donor[at + 1:]})

    with open("compile_commands.json", "w") as out:
        json.dump(entries, out, indent=1)
    print(f"compile_commands.json: {len(commands)} sources, {len(entries) - len(commands)} headers")


if __name__ == "__main__":
    main()
