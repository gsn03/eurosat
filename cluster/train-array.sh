#!/usr/bin/env bash
set -euo pipefail

: "${SLURM_ARRAY_TASK_ID:?Submeta como um array Slurm}"
: "${EUROSAT_DATA:?Informe o ZIP ou diretório do EuroSAT RGB}"
: "${EUROSAT_MANIFEST:?Informe o caminho do manifesto congelado}"
: "${EUROSAT_MATRIX:?Informe a matriz CSV de execuções}"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
exec "${EUROSAT_PYTHON:-python}" -m eurosat train \
    --data "$EUROSAT_DATA" --manifest "$EUROSAT_MANIFEST" \
    --matrix "$EUROSAT_MATRIX" --row "$SLURM_ARRAY_TASK_ID" \
    --output "${EUROSAT_RUNS:-runs}" --device cuda \
    --workers "${EUROSAT_WORKERS:-4}" --threads "${EUROSAT_THREADS:-2}" "$@"
