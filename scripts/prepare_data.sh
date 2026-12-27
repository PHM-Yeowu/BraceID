#!/bin/bash
# The records and models of the two structures from their downloads into BRACEID_DATA, and the sets of tests made of
# them (python -m braceid.real, CPU processes with one thread each): DERIVED/tests/<set>.pkl. The 10-minute records of
# the tower are linked, not copied (43 GB).
# usage: scripts/prepare_data.sh PRJ6393 LUMO RECORDS [PROCS]      (the folders of the downloads, see README.md)
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D="${BRACEID_DATA:-data}"
mkdir -p "$D/ubc" "$D/lumo/records"
cp "$(find "$1" -name cal_model.m | head -1)" "$D/ubc/"
for z in Hammer Shaker Ambient; do
  unzip -q -o "$(find "$1" -name "$z.zip" | head -1)" -d "$D/ubc"
done
cp "$(find "$2" -name 'lumo_fem_healthy.inp*' | head -1)" "$D/lumo/lumo_fem_healthy.inp"
for c in dam3_111 dam3_010 dam4_111 dam4_010 dam6_111 dam6_010; do
  unzip -q -o "$(find "$2" -name "exemplary_datasets_$c.zip" | head -1)" -d "$D/lumo/$c"
done
find "$(realpath "$3")" -name 'SHMTS_*.mat' -exec ln -sf -t "$D/lumo/records" {} +
python -m braceid.real --procs "${4:-6}"
