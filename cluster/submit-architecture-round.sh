#!/usr/bin/env bash
set -euo pipefail

round=${1:-convnext}
if [[ "$round" == noturno ]]; then
    runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/submit-architecture-round.sh
    result=0
    for batch in patches supervisao adicionais; do
        if ! bash "$runner" "$batch"; then
            printf 'Falha ao submeter a rodada %s.\n' "$batch" >&2
            result=1
        fi
    done
    exit "$result"
fi

seeds=(42)
regimes=(G0)
supervision=fine
code_dir=
case "$round" in
    convnext)
        run_date=20261220
        models=(convnext-hrm-replace convnext-hrm-complement convnext-attention convnext-hrm-no-resistance)
        ;;
    variantes)
        run_date=20261221
        models=(
            metaformer-identity metaformer-pool metaformer-conv metaformer-attention metaformer-hrm64-no-resistance
            resnet18-hrm32 resnet18-hrm64-no-resistance
            hybrid-h0 hybrid-h2 hybrid-h3 hybrid-h6 hybrid-h7 hybrid-h8
        )
        ;;
    sementes)
        run_date=20261221
        seeds=(43 46)
        models=(
            resnet18 resnet18-attention resnet18-hrm64 resnet18-hrm64-no-resistance
            metaformer-identity metaformer-attention metaformer-hrm64 metaformer-hrm64-no-resistance
        )
        ;;
    regularizacao)
        run_date=20261222
        seeds=(42 43 46)
        regimes=(G1 G2 G3)
        models=(resnet18 resnet18-hrm64)
        ;;
    supervisao)
        run_date=20261224
        seeds=(42 43 46)
        regimes=(G0 G1 G2 G3)
        supervision=hierarchical
        models=(
            resnet18 resnet18-hrm64
            metaformer-identity metaformer-attention metaformer-hrm64 metaformer-hrm64-no-resistance
        )
        ;;
    experimentos|robustez|patches|adicionais|cronograma)
        code_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
        case "$round" in
            patches) models=(metaformer-identity metaformer-attention metaformer-hrm64-no-resistance) ;;
            adicionais) models=(resnet18 resnet18-hrm64 hybrid-h0 hybrid-h1 hybrid-h2) ;;
            *) models=(resnet18 resnet18-hrm64) ;;
        esac
        ;;
    *)
        printf 'Rodada desconhecida: %s\n' "$round" >&2
        exit 2
        ;;
esac

cd "$HOME/eurosat-apuana"

export EUROSAT_PYTHON="$HOME/HRM-experimento-convnext/.venv/bin/python"
export EUROSAT_DATA="$PWD/data/EuroSAT_RGB.zip"
export EUROSAT_MANIFEST="$PWD/data/manifest.csv"
export EUROSAT_RUNS="$PWD/runs"
export EUROSAT_WORKERS=3 EUROSAT_THREADS=1
export EUROSAT_CODE_DIR="$code_dir"

mkdir -p runs logs
exec 9>"runs/.familias-$round.lock"
flock -x 9

job_name="eurosat-familias-$round"
active=$(squeue -h -u "$USER" -n "$job_name" -o '%i %T %R')
if [[ -n "$active" ]]; then
    printf 'Rodada já enviada ao Slurm: %s\n' "$active"
    exit 0
fi

test -r "$EUROSAT_DATA"
test -r "$EUROSAT_MANIFEST"
test -r cluster/train-array.sh
(
    cd "${EUROSAT_CODE_DIR:-$PWD}"
    "$EUROSAT_PYTHON" - "${models[@]}" <<'PYTHON'
import sys

import torch
import torchvision

from eurosat.models import MODEL_NAMES

if torch.version.cuda is None:
    sys.exit("O PyTorch do Apuana foi instalado sem CUDA.")
missing = set(sys.argv[1:]) - set(MODEL_NAMES)
if missing:
    sys.exit("Modelos ausentes no Apuana: " + ", ".join(sorted(missing)))
PYTHON
)

header='run_id,model,seed,supervision,regime,epochs,patience,batch_size,accumulation,precision,stage'
rows=()
if [[ -n "$code_dir" ]]; then
    {
        IFS= read -r header
        mapfile -t rows
    } < "$code_dir/cluster/$round.csv"
else
    for seed in "${seeds[@]}"; do
        for model in "${models[@]}"; do
            for regime in "${regimes[@]}"; do
                if [[ "$round" == supervisao && "$model" == metaformer-* && "$regime" != G0 ]]; then
                    continue
                fi
                model_tag=$model
                if [[ "$supervision" == hierarchical ]]; then
                    model_tag+="-hierarchical"
                fi
                if [[ "$regime" != G0 ]]; then
                    model_tag+="-${regime,,}"
                fi
                run_id="familias-$run_date-$model_tag-s$seed"
                rows+=("$run_id,$model,$seed,$supervision,$regime,50,15,32,1,fp32,official")
            done
        done
    done
fi
if [[ "$round" == convnext ]]; then
    for run_dir in runs/overnight-20261218-*-s42 runs/familias-20261218-*-s42; do
        [[ -d "$run_dir" ]] || continue
        if [[ -s "$run_dir/val-spatial/metrics.json" && -s "$run_dir/val-spatial/predictions.csv.gz" ]]; then
            continue
        fi
        if [[ ! -s "$run_dir/summary.json" || ! -s "$run_dir/best.pt" ]]; then
            printf 'Avaliação pendente em %s: confira summary.json e best.pt.\n' "$run_dir" >&2
            continue
        fi
        rows+=("${run_dir##*/},,,,,,,,,,")
    done
fi
pending=()
for row in "${rows[@]}"; do
    run_dir="runs/${row%%,*}"
    if [[ -s "$run_dir/val-spatial/metrics.json" && -s "$run_dir/val-spatial/predictions.csv.gz" ]]; then
        continue
    fi
    pending+=("$row")
done
rows=("${pending[@]}")
if (( ${#rows[@]} == 0 )); then
    printf 'As avaliações da rodada já estão salvas.\n'
    exit 0
fi

EUROSAT_MATRIX=$(mktemp "$PWD/runs/familias-$round-XXXXXX.csv")
export EUROSAT_MATRIX
{
    printf '%s\n' "$header"
    printf '%s\n' "${rows[@]}"
} > "$EUROSAT_MATRIX"

submission=$(sbatch --parsable --job-name="$job_name" \
    --partition=short-simple --qos=simple --gres=gpu:1 --cpus-per-task=4 \
    --mem=16G --time=04:00:00 --array="0-$((${#rows[@]} - 1))%1" \
    --output=logs/%x_%A_%a.out <<'SBATCH'
#!/usr/bin/env bash
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
if [[ -n "$EUROSAT_CODE_DIR" ]]; then
    cd "$EUROSAT_CODE_DIR"
    export SLURM_SUBMIT_DIR="$EUROSAT_CODE_DIR"
fi
row=$(sed -n "$((SLURM_ARRAY_TASK_ID + 2))p" "$EUROSAT_MATRIX")
IFS=, read -r run_id model rest <<< "$row"
: "${run_id:?Linha do array não encontrada}"
run_dir="$EUROSAT_RUNS/$run_id"

if [[ ! -s "$run_dir/summary.json" ]]; then
    : "${model:?Treino anterior sem resumo}"
    options=()
    if [[ -s "$run_dir/last.pt" ]]; then
        options+=(--resume)
    fi
    bash cluster/train-array.sh "${options[@]}"
fi

if [[ -s "$run_dir/val-spatial/metrics.json" && -s "$run_dir/val-spatial/predictions.csv.gz" ]]; then
    exit 0
fi
exec "$EUROSAT_PYTHON" -m eurosat evaluate \
    --data "$EUROSAT_DATA" --manifest "$EUROSAT_MANIFEST" \
    --checkpoint "$run_dir/best.pt" --output "$run_dir/val-spatial" \
    --split val --repetitions 2 --perturb-seed 2026 --device cuda \
    --workers "$EUROSAT_WORKERS" --threads "$EUROSAT_THREADS"
SBATCH
)
printf 'Array %s enviado com %s tarefas. Matriz: %s\n' "$submission" "${#rows[@]}" "$EUROSAT_MATRIX"
