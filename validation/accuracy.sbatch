#!/bin/bash
# One block of CELLS simulated cells per array task, seeds FIRST + task * CELLS onwards, on as
# many processes as the task has CPUs. Submit from the repository root after one `uv sync`:
#
#   sbatch --array=0-24 --export=ALL,SIM=/path/synthetic_leishmania.py,OUT=/path/out/real,ARGS="--noise real" \
#       validation/accuracy.sbatch
#   uv run python validation/accuracy.py merge --parts /path/out/real --out /path/out/real/report \
#       --real REAL.parquet   # from validation/real_table.py
#
# OUT must be on storage every node reaches if the array may run on any node.
#SBATCH --job-name=trackanno_accuracy
#SBATCH --output=logs/out/%x_%A_%a.out
#SBATCH --error=logs/err/%x_%A_%a.err
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
set -euo pipefail
# SLURM runs a copy of this script from its spool folder, so the repository is the submit folder.
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
: "${SIM:?set SIM to synthetic_leishmania.py}" "${OUT:?set OUT to the output folder}"
CELLS=${CELLS:-20}
FIRST=${FIRST:-0}
task=${SLURM_ARRAY_TASK_ID:-0}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_NO_SYNC=1 PYTHONUNBUFFERED=1
cd "$REPO_DIR"
# shellcheck disable=SC2086
uv run python validation/accuracy.py simulate --simulator "$SIM" \
    --out "$OUT/part_$(printf %04d "$task")" --first-seed $((FIRST + task * CELLS)) \
    --cells "$CELLS" --workers "${SLURM_CPUS_PER_TASK:-1}" ${ARGS:-}
