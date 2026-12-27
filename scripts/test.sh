#!/bin/bash
# Candidates of the six adapted generators for the measured records (python -m braceid.sample) with the draws of the
# paper: 64 candidates for every test, drawn with the seeds 0-4 for the frame and with the seed 0 for the tower, in
# batches of 64 and 128 sequences. One BLAS thread, as in the paper: the last digits of the tokens depend on the number
# of threads. Then the scores (python -m braceid.evaluate).
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in 0 1 2; do
  python -m braceid.sample --name "ubc-s$s" --tests ubc ubc-mirror --seeds 0 1 2 3 4 --batch 64
  python -m braceid.sample --name "lumo-s$s" --tests lumo-one lumo-three lumo-six lumo-cases lumo-healthy --batch 128
done
python -m braceid.evaluate
