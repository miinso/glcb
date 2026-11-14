#!/usr/bin/env python3
"""Runs clang-tidy (.clang-tidy) over the library headers.

    python3 tools/compile_commands.py   # once, and after BUILD changes
    python3 tools/tidy.py               # exit 1 if anything is reported
    python3 tools/tidy.py glcb/shader.h

Findings in other files (tests, third-party headers) are not reported.

Runs `clang-tidy`, or the newest `clang-tidy-N` where there is no plain one:
GitHub's runner image has clang-tidy-18 and no `clang-tidy`.
"""
import glob
import os
import re
import shutil
import subprocess
import sys


def clang_tidy():
    for name in ["clang-tidy"] + [f"clang-tidy-{version}" for version in range(30, 13, -1)]:
        if shutil.which(name):
            return name
    sys.exit("no clang-tidy found on PATH")


def main():
    workspace = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(workspace)
    if not os.path.exists("compile_commands.json"):
        sys.exit("compile_commands.json not found: run tools/compile_commands.py first")
    headers = sys.argv[1:] or sorted(glob.glob("glcb/*.h"))
    finding = re.compile(r"^(glcb/[a-z_]+\.h:\d+:\d+): (?:warning|error): (.*)$")
    seen = set()
    tidy = clang_tidy()
    for header in headers:
        out = subprocess.run([tidy, "-p", ".", "--quiet", header], capture_output=True, text=True).stdout
        for line in out.splitlines():
            m = finding.match(line)
            if m and line not in seen:
                seen.add(line)
                print(f"{m.group(1)}  {m.group(2)}")
    print(f"{len(seen)} finding(s) in {len(headers)} header(s) ({tidy})")
    sys.exit(1 if seen else 0)


if __name__ == "__main__":
    main()
