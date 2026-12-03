#!/bin/sh
# Download the NAPA AprilTag detector source (https://github.com/zwatx/NAPA) for
# the comparison benchmark in benchmarks/bench_vs_napa.cpp.
#
# NAPA is GPL-3.0-only. It is fetched into a git-ignored build directory and is
# never committed to or distributed with this repository.
#
#   scripts/fetch_napa.sh [dest_dir]     (default: benchmarks/build/napa)
set -eu

VERSION="${NAPA_VERSION:-0.6.1}"
DEST="${1:-benchmarks/build/napa}"

if [ -f "$DEST/src/napa_vision/_native/napa_core.c" ]; then
  echo "NAPA $VERSION already present in $DEST"
  exit 0
fi

URL=$(curl -fsS "https://pypi.org/pypi/napa-vision/$VERSION/json" | python3 -c '
import json, sys
for f in json.load(sys.stdin)["urls"]:
    if f["filename"].endswith(".tar.gz"):
        print(f["url"])
        break
')
[ -n "$URL" ] || { echo "could not find the napa-vision $VERSION source archive on PyPI" >&2; exit 1; }

mkdir -p "$DEST"
curl -fsSL "$URL" | tar xz -C "$DEST" --strip-components 1
echo "Fetched NAPA $VERSION into $DEST"
