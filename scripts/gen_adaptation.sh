#!/bin/bash
# The 30,000 adaptation problems of each structure (python -m braceid.simulate adaptation), on CPU processes with one
# thread each, after scripts/prepare_data.sh (the design models come from the downloads).
# usage: scripts/gen_adaptation.sh [PROCS]
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D="${BRACEID_DERIVED:-${BRACEID_DATA:-data}/derived}"
for s in ubc lumo; do
  [ -f "$D/adaptation/$s.pkl" ] || python -m braceid.simulate adaptation --structure "$s" --procs "${1:-12}"
done
