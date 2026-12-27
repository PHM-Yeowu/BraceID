#!/bin/bash
# The population of the pretraining: 1,000 validation samples and the 3,000,000 training samples in shards of 1,000
# (python -m braceid.simulate population), on CPU processes with one thread each. A sample takes about half a second
# of one core; existing shards are skipped, and FIRST lets a second machine start at a later shard.
# usage: scripts/gen_population.sh [PROCS] [FIRST]
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P="${1:-12}"
python -m braceid.simulate population --split val --procs "$P"
python -m braceid.simulate population --split train --procs "$P" --first "${2:-0}"
