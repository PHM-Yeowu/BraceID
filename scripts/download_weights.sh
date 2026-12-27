#!/bin/bash
# The trained weights of the paper (release v1.0 of this repository, 144 MB each) into results/<name>/weights.pt:
# parent-e2 is the pretrained generator, the others are adapted from it. Checked against weights.sha256.
# usage: scripts/download_weights.sh [NAME ...]
set -e
cd "$(dirname "$0")/.."
R="${BRACEID_RESULTS:-results}"
URL=https://github.com/PHM-Yeowu/BraceID/releases/download/v1.0
[ $# -gt 0 ] || set -- parent-e2 ubc-s0 ubc-s1 ubc-s2 lumo-s0 lumo-s1 lumo-s2
for name in "$@"; do
  mkdir -p "$R/$name"
  curl -fL --retry 3 -o "$R/$name/weights.pt" "$URL/$name.pt"
  echo "$(grep " $name.pt\$" weights.sha256 | cut -d ' ' -f 1)  $R/$name/weights.pt" | sha256sum -c
done
