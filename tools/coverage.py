#!/usr/bin/env python3
"""Summarises the lcov report that `bazel coverage` writes.

    bazel coverage //test/...
    python3 tools/coverage.py                   # library headers (glcb/)
    python3 tools/coverage.py --fail-under 100  # exit 1 below 100% line coverage
    python3 tools/coverage.py --include test/   # some other path prefix

Honours lcov's exclusion markers in the source, which Bazel's own report does
not apply:

    LCOV_EXCL_LINE                  this line
    LCOV_EXCL_START / LCOV_EXCL_STOP    a region
    LCOV_EXCL_BR_LINE               branches on this line
    LCOV_EXCL_BR_START / LCOV_EXCL_BR_STOP

Branches on `assert(` lines are excluded by default (the failing side aborts;
death tests cover the ones that matter). This is lcovrc's lcov_excl_br_line.

Put a marker only on a line no test can reach, and say why next to it.
"""
import argparse
import collections
import os
import re
import subprocess
import sys


def parse(path):
    """lcov tracefile -> {file: (lines {n: hits}, branches {(n, id): hits})}, merged over records."""
    lines = collections.defaultdict(lambda: collections.defaultdict(int))
    branches = collections.defaultdict(lambda: collections.defaultdict(int))
    current = None
    with open(path) as f:
        for raw in f:
            key, _, value = raw.strip().partition(":")
            if key == "SF":
                current = value
            elif key == "DA" and current:
                n, hits = value.split(",")[:2]
                lines[current][int(n)] += int(hits)
            elif key == "BRDA" and current:
                n, block, branch, taken = value.split(",")
                branches[current][(int(n), block, branch)] += 0 if taken == "-" else int(taken)
    return lines, branches


def exclusions(path, branch_line):
    """Line numbers excluded for lines and for branches, from markers in the source."""
    no_line, no_branch = set(), set()
    in_line = in_branch = False
    try:
        with open(path) as f:
            for n, text in enumerate(f, 1):
                if "LCOV_EXCL_START" in text:
                    in_line = True
                if "LCOV_EXCL_BR_START" in text:
                    in_branch = True
                if in_line or "LCOV_EXCL_LINE" in text:
                    no_line.add(n)
                if in_branch or in_line or "LCOV_EXCL_LINE" in text or branch_line.search(text):
                    no_branch.add(n)
                if "LCOV_EXCL_STOP" in text:
                    in_line = False
                if "LCOV_EXCL_BR_STOP" in text:
                    in_branch = False
    except OSError:
        pass
    return no_line, no_branch


def ranges(numbers):
    """[1, 2, 3, 7] -> '1-3, 7'"""
    out, start, prev = [], None, None
    for n in sorted(numbers):
        if start is None:
            start = prev = n
        elif n == prev + 1:
            prev = n
        else:
            out.append(f"{start}-{prev}" if prev > start else str(start))
            start = prev = n
    if start is not None:
        out.append(f"{start}-{prev}" if prev > start else str(start))
    return ", ".join(out)


def percent(hit, total):
    return 100.0 if total == 0 else 100.0 * hit / total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report", nargs="?", help="lcov file (default: bazel-out/_coverage/_coverage_report.dat)")
    ap.add_argument("--include", default="glcb/", help="only files under this path prefix")
    ap.add_argument("--excl-br-line", default=r"LCOV_EXCL_BR_LINE|\bassert\(", metavar="REGEX",
                    help="lines whose branches do not count (default: %(default)s)")
    ap.add_argument("--show-branches", action="store_true", help="also list lines with an untaken branch")
    ap.add_argument("--fail-under", type=float, default=None, metavar="PCT", help="minimum total line coverage")
    args = ap.parse_args()

    workspace = os.environ.get("BUILD_WORKSPACE_DIRECTORY") or subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip() or os.getcwd()
    report = args.report or os.path.join(workspace, "bazel-out/_coverage/_coverage_report.dat")
    if not os.path.exists(report):
        sys.exit(f"{report} not found: run `bazel coverage //test/...` first")

    branch_line = re.compile(args.excl_br_line)
    lines, branches = parse(report)
    total_hit = total_lines = total_bhit = total_branches = 0
    print(f"{'file':<24}{'lines':>16}{'branches':>18}   uncovered lines")
    for path in sorted(lines):
        if not path.startswith(args.include):
            continue
        no_line, no_branch = exclusions(os.path.join(workspace, path), branch_line)
        counted = {n: h for n, h in lines[path].items() if n not in no_line}
        br = {k: h for k, h in branches[path].items() if k[0] not in no_branch}
        hit, bhit = sum(1 for h in counted.values() if h), sum(1 for h in br.values() if h)
        missed = [n for n, h in counted.items() if not h]
        total_hit, total_lines = total_hit + hit, total_lines + len(counted)
        total_bhit, total_branches = total_bhit + bhit, total_branches + len(br)
        excluded = f"  ({len(lines[path]) - len(counted)} excluded)" if len(counted) != len(lines[path]) else ""
        print(f"{path:<24}{hit:>5}/{len(counted):<4}{percent(hit, len(counted)):>5.1f}%"
              f"{bhit:>6}/{len(br):<4}{percent(bhit, len(br)):>5.1f}%   {ranges(missed) or '-'}{excluded}")
        if args.show_branches:
            untaken = sorted({k[0] for k, h in br.items() if not h})
            if untaken:
                print(f"{'':<24}untaken branch on: {ranges(untaken)}")
    line_pct = percent(total_hit, total_lines)
    print(f"{'total':<24}{total_hit:>5}/{total_lines:<4}{line_pct:>5.1f}%"
          f"{total_bhit:>6}/{total_branches:<4}{percent(total_bhit, total_branches):>5.1f}%")
    if args.fail_under is not None and line_pct < args.fail_under:
        sys.exit(f"line coverage {line_pct:.1f}% is below {args.fail_under}%")


if __name__ == "__main__":
    main()
