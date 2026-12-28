#!/usr/bin/env bash
# Avalia no conjunto de teste as receitas listadas em cluster/teste.csv.
# Só lê os best.pt escolhidos na validação. Não treina e não altera val-spatial.
set -euo pipefail

code_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$HOME/eurosat-apuana"

export EUROSAT_CODE_DIR="$code_dir"
export EUROSAT_PYTHON="${EUROSAT_PYTHON:-$HOME/HRM-experimento-convnext/.venv/bin/python}"
export EUROSAT_DATA="$PWD/data/EuroSAT_RGB.zip"
export EUROSAT_MANIFEST="$PWD/data/manifest.csv"
export EUROSAT_RUNS="$PWD/runs"
export EUROSAT_LISTA="$code_dir/cluster/teste.csv"
export EUROSAT_DEVICE="${EUROSAT_DEVICE:-cuda}"
export EUROSAT_WORKERS=3 EUROSAT_THREADS=1

mkdir -p runs logs
exec 9>"runs/.familias-teste.lock"
flock -x 9

job_name=eurosat-familias-teste
active=$(squeue -h -u "$USER" -n "$job_name" -o '%i %T %R')
if [[ -n "$active" ]]; then
    printf 'O teste já está no Slurm: %s\n' "$active"
    exit 0
fi

test -r "$EUROSAT_DATA"
test -r "$EUROSAT_MANIFEST"
test -x "$EUROSAT_PYTHON"

total=0 feitos=0 faltando=0
while IFS=, read -r run_id _; do
    total=$((total + 1))
    run_dir="runs/$run_id"
    if [[ -s "$run_dir/test-spatial/metrics.json" && -s "$run_dir/test-spatial/predictions.csv.gz" ]]; then
        feitos=$((feitos + 1))
    elif [[ ! -s "$run_dir/best.pt" ]]; then
        printf 'Sem best.pt: %s\n' "$run_id" >&2
        faltando=$((faltando + 1))
    fi
done < <(tail -n +2 "$EUROSAT_LISTA")
printf '%s treinos na lista, %s já testados, %s sem pesos.\n' "$total" "$feitos" "$faltando"
if (( faltando > 0 )); then
    printf 'Nada foi enviado: sem todos os pesos, as médias de três treinos ficariam incompletas.\n' >&2
    exit 1
fi
if (( feitos == total )); then
    printf 'O teste já está completo. Baixe com ver-teste.cmd.\n'
    exit 0
fi

submission=$(sbatch --parsable --job-name="$job_name" \
    --partition=short-simple --qos=simple --gres=gpu:1 --cpus-per-task=4 \
    --mem=16G --time=04:00:00 --output=logs/%x_%j.out <<'SBATCH'
#!/usr/bin/env bash
set -euo pipefail
cd "$EUROSAT_CODE_DIR"

avaliar() {  # checkpoint, saída, partição
    "$EUROSAT_PYTHON" -m eurosat evaluate \
        --data "$EUROSAT_DATA" --manifest "$EUROSAT_MANIFEST" \
        --checkpoint "$1" --output "$2" --split "$3" \
        --repetitions 2 --perturb-seed 2026 --device "$EUROSAT_DEVICE" \
        --workers "$EUROSAT_WORKERS" --threads "$EUROSAT_THREADS" ${EUROSAT_EVAL_ARGS:-}
}

# Antes de abrir o teste, refaz uma validação e exige o mesmo resultado já salvo.
primeiro=$(sed -n 2p "$EUROSAT_LISTA" | cut -d, -f1)
conferencia=$(mktemp -d "$EUROSAT_RUNS/.conferencia-teste-XXXXXX")
avaliar "$EUROSAT_RUNS/$primeiro/best.pt" "$conferencia/val" val
"$EUROSAT_PYTHON" - "$EUROSAT_RUNS/$primeiro/val-spatial/metrics.json" "$conferencia/val/metrics.json" <<'PYTHON'
import json, sys
salvo, novo = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:])
pares = [(salvo["original"]["f1_macro"], novo["original"]["f1_macro"])]
pares += [(a["shuffle_f1_macro"], b["shuffle_f1_macro"]) for a, b in zip(salvo["sensitivities"], novo["sensitivities"])]
maior = 100 * max(abs(a - b) for a, b in pares)
print(f"Conferência na validação: maior diferença de {maior:.3f} p.p.")
if maior > 0.1:
    sys.exit("A validação não se repetiu. O teste não foi aberto.")
PYTHON

falhas=0
while IFS=, read -r run_id receita _; do
    run_dir="$EUROSAT_RUNS/$run_id"
    if [[ -s "$run_dir/test-spatial/metrics.json" && -s "$run_dir/test-spatial/predictions.csv.gz" ]]; then
        continue
    fi
    printf '\n== %s | %s\n' "$receita" "$run_id"
    if ! avaliar "$run_dir/best.pt" "$run_dir/test-spatial" test < /dev/null; then
        printf 'Falhou: %s\n' "$run_id" >&2
        falhas=$((falhas + 1))
    fi
done < <(tail -n +2 "$EUROSAT_LISTA")
printf '\nTeste terminado com %s falhas.\n' "$falhas"
(( falhas == 0 ))
SBATCH
)
printf 'Job %s enviado. Log: ~/eurosat-apuana/logs/%s_%s.out\n' "$submission" "$job_name" "$submission"
