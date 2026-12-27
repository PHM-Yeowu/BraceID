#!/bin/bash
# The six adapted generators of the paper: parent-e2 adapted to each structure with the seeds 0, 1 and 2 (python -m
# braceid.adapt), 1.1 to 1.4 h each on one RTX 3090. The micro-batches of the paper keep a run within 8 GB of GPU
# memory. Finished runs are skipped.
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R="${BRACEID_RESULTS:-results}"
for s in 0 1 2; do
  [ -f "$R/ubc-s$s/train.json" ] || python -m braceid.adapt --structure ubc --seed "$s" --accum 2
  [ -f "$R/lumo-s$s/train.json" ] || python -m braceid.adapt --structure lumo --seed "$s" --accum 4
done
