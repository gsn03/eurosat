#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/eurosat-apuana"

export EUROSAT_PYTHON="$HOME/HRM-experimento-convnext/.venv/bin/python"
export EUROSAT_DATA="$PWD/data/EuroSAT_RGB.zip"
export EUROSAT_MANIFEST="$PWD/data/manifest.csv"
export EUROSAT_MATRIX="$PWD/runs/familias-expandidas.csv"
export EUROSAT_RUNS="$PWD/runs"
export EUROSAT_WORKERS=3 EUROSAT_THREADS=1

job_name=eurosat-familias-exp
existing_jobs=$(squeue -h -u "$USER" -n "$job_name" -o '%i %T %R')
if [[ -n "$existing_jobs" ]]; then
    printf 'Rodada já está no Slurm:\n%s\n' "$existing_jobs"
    exit 0
fi

previous_arrays=$(squeue -h -u "$USER" -n eurosat-familias-5 -o '%F' | sort -u | paste -sd ':' -)
additional_models=(inception-v3 swin-tiny maxvit-tiny)
candidates=("${additional_models[@]}")
if [[ -z "$previous_arrays" ]]; then
    candidates=(alexnet vgg16 resnet50 densenet121 efficientnetv2-s "${additional_models[@]}")
else
    printf 'As novas arquiteturas aguardam o término do array %s.\n' "$previous_arrays"
fi

models=()
for model in "${candidates[@]}"; do
    run_dir="runs/familias-20261218-$model-s42"
    if [[ -f "$run_dir/summary.json" ]]; then
        printf '%s já foi concluído.\n' "$model"
    elif [[ -e "$run_dir" ]]; then
        printf '%s tem um diretório de treino anterior. A retomada deve usar os checkpoints em %s.\n' "$model" "$run_dir" >&2
    else
        models+=("$model")
    fi
done
if (( ${#models[@]} == 0 )); then
    printf 'Nenhuma arquitetura nova para submeter.\n'
    exit 0
fi

test -r "$EUROSAT_DATA"
test -r "$EUROSAT_MANIFEST"
test -r cluster/train-array.sh
"$EUROSAT_PYTHON" -c 'import torch, torchvision, numpy, PIL; assert torch.version.cuda; print(torch.__version__, torchvision.__version__)'

mkdir -p runs logs
{
    printf '%s\n' 'run_id,model,seed,supervision,regime,epochs,patience,batch_size,accumulation,precision,stage'
    for model in "${models[@]}"; do
        batch_size=32
        accumulation=1
        if [[ "$model" == maxvit-tiny ]]; then
            batch_size=16
            accumulation=2
        fi
        printf 'familias-20261218-%s-s42,%s,42,fine,G0,50,15,%s,%s,fp32,official\n' \
            "$model" "$model" "$batch_size" "$accumulation"
    done
} > "$EUROSAT_MATRIX"

submit=(
    sbatch --job-name="$job_name"
    --partition=short-simple --qos=simple
    --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=04:00:00
    --array="0-$((${#models[@]} - 1))%1" --output=logs/%x_%A_%a.out
)
if [[ -n "$previous_arrays" ]]; then
    submit+=(--dependency="afterany:$previous_arrays")
fi
"${submit[@]}" cluster/train-array.sh
