#!/bin/bash
# The pretrained model: two epochs over the population (python -m braceid.train), the second from the best weights of
# the first, about 26 h each on one RTX 3090. A stopped epoch resumes from its last check; finished epochs are skipped.
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R="${BRACEID_RESULTS:-results}"
for name in parent-e1 parent-e2; do
  [ -f "$R/$name/train.json" ] || python -m braceid.train --name "$name"
done
