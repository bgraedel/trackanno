#!/bin/bash
# Submits every configuration of the accuracy check, each on the same seeds (20 cells per task).
# The configurations run one after another, at most PARALLEL tasks (default 5) at a time.
# Run from the repository root; extra sbatch options (partition, account) go in SBATCH_ARGS.
#   SIM=/path/synthetic_leishmania.py ROOT=/path/out SBATCH_ARGS="--partition=all" \
#       bash validation/accuracy_sweep.sh
# When every task has finished, merge each configuration and put them on one page:
#   for d in "$ROOT"/*/; do uv run python validation/accuracy.py merge --parts "$d" --out "$d/report" \
#       --real REAL.parquet; done   # REAL.parquet from validation/real_table.py
#   uv run python validation/accuracy.py report real="$ROOT/real/report" iid="$ROOT/iid/report" \
#       fps50="$ROOT/fps50/report" ... --out docs/accuracy.md
set -euo pipefail
: "${SIM:?set SIM}" "${ROOT:?set ROOT}"
mkdir -p logs/out logs/err "$ROOT"
PARALLEL=${PARALLEL:-5}
previous=""
submit() {   # name, array, arguments
    local name=$1 array=$2
    shift 2
    # shellcheck disable=SC2086
    previous=$(sbatch --parsable ${SBATCH_ARGS:-} ${previous:+--dependency=afterany:$previous} \
        --job-name="accuracy_$name" --array="$array%$PARALLEL" \
        --export=ALL,SIM="$SIM",OUT="$ROOT/$name",ARGS="$*" validation/accuracy.sbatch)
    previous=${previous%%;*}
    echo "accuracy_$name: job $previous"
}
submit iid       0-24 --noise iid --centerline
submit real      0-24 --noise real --centerline
submit fast_iid  0-9  --noise iid --fast 24 40
submit fast_real 0-9  --noise real --fast 24 40
submit turn_iid  0-9  --noise iid --turn 8
submit turn_real 0-9  --noise real --turn 8
submit fps50     0-9  --noise real --fps 50
submit fps200    0-9  --noise real --fps 200
submit px065     0-9  --noise real --pixel-size-um 0.65
