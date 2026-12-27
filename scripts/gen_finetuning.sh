#!/bin/bash
# The 30,000 training samples of the fine-tuning for each structure (python -m braceid.simulate finetuning), on CPU
# processes with one thread each, after scripts/prepare_data.sh (the nominal models come from the downloads).
# usage: scripts/gen_finetuning.sh [PROCS]
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D="${BRACEID_DERIVED:-${BRACEID_DATA:-data}/derived}"
for s in ubc lumo; do
  [ -f "$D/finetuning/$s.pkl" ] || python -m braceid.simulate finetuning --structure "$s" --procs "${1:-12}"
done
