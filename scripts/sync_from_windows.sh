#!/usr/bin/env bash
# Run INSIDE WSL. Copies changes made in the Windows folder (for example by an agent
# that can only see Windows files) into the WSL working copy, without ever deleting
# anything and without overwriting files that are newer in WSL (rsync -u).
#   bash scripts/sync_from_windows.sh --dry-run   # show what would change
#   bash scripts/sync_from_windows.sh             # do it
set -euo pipefail
SRC="${CD_WINDOWS_DIR:-/mnt/c/Users/Anirudh Chaitanya/Documents/acad/constrained_decoding}/"
DST="${CD_WSL_DIR:-$HOME/constrained_decoding}/"
[ -d "$SRC" ] || { echo "source folder not found: $SRC"; exit 1; }
mkdir -p "$DST"
FLAGS=(-a -u -v --exclude .venv --exclude .venv-linux --exclude build --exclude .git
       --exclude __pycache__ --exclude '*.egg-info' --exclude .pytest_cache)
[ "${1:-}" = "--dry-run" ] && FLAGS+=(-n)
rsync "${FLAGS[@]}" "$SRC" "$DST"
echo
echo "Next, in $DST: source .venv-linux/bin/activate && pip install . && pytest -q"
