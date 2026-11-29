#!/usr/bin/env bash
# Lists the files that differ between two commits, one a line, for
# changes.sh to classify. A file that moved is listed at both ends
# (--no-renames): the path it left is a file the change deleted, and whatever
# was built from it is gone, wherever the file went.
set -euo pipefail
git diff --name-only --no-renames "$1" "$2"
