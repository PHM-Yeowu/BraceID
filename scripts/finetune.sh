#!/bin/bash
# The six fine-tuned models of the paper: parent-e2 fine-tuned for each structure with the random seeds 0, 1 and 2
# (python -m braceid.finetune), 1.1 to 1.4 h each on one RTX 3090. The micro-batches of the paper keep a run within
# 8 GB of GPU memory. Finished runs are skipped.
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R="${BRACEID_RESULTS:-results}"
for s in 0 1 2; do
  [ -f "$R/ubc-s$s/train.json" ] || python -m braceid.finetune --structure ubc --seed "$s" --accum 2
  [ -f "$R/lumo-s$s/train.json" ] || python -m braceid.finetune --structure lumo --seed "$s" --accum 4
done
