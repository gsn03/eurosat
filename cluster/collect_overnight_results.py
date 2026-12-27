"""Package EuroSAT histories on Apuana, with or without the expanded families."""

import argparse
import csv
import getpass
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

MATRIX = Path("runs/overnight-8.csv")
ARCHIVE = Path("results/eurosat-101936-resultados.zip")
ALL_ARCHIVE = "eurosat-apuana-resultados"
FAMILY_MODELS = (
    "alexnet", "vgg16", "resnet50", "densenet121", "efficientnetv2-s",
    "inception-v3", "swin-tiny", "maxvit-tiny",
)
RUN_ID = re.compile(r"(?:overnight|familias)[a-z0-9-]+-s[0-9]+")
FAMILY_RUN_ID = re.compile(
    r"familias-[0-9]{8}-(?P<model>[a-z0-9-]+?)(?:-(?P<supervision>hierarchical))?"
    r"(?:-(?P<regime>g[1-6]))?(?:-(?:wd10|shift8|shuffle4|shuffle8(?:-p25|-linear-up|-linear-down)?"
    r"|shuffle-multiscale|mix8|mix-multiscale))?"
    r"-s(?P<seed>[0-9]+)"
)
EPOCH_FIELDS = (
    "epoch", "lr", "optimization_loss", "f1_gap_pp", "loss_gap", "train_seconds",
    "val_seconds", "epoch_seconds", "train_images_per_second", "peak_vram_bytes",
)
METRIC_FIELDS = (
    "f1_macro", "accuracy", "precision_macro", "recall_macro", "balanced_accuracy",
    "cross_entropy", "within_superclass_errors", "between_superclass_errors",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read_matrix(path):
    with path.open(newline="", encoding="utf-8-sig") as matrix:
        return list(csv.DictReader(matrix))


def run_columns(run):
    weight_decay = run.get("weight_decay")
    probability = run.get("spatial_probability")
    return {"run_id": run["run_id"], "model": run["model"], "seed": int(run["seed"]),
            "supervision": run["supervision"], "regime": run["regime"],
            "weight_decay": float(weight_decay) if weight_decay not in (None, "") else 0.0001,
            "spatial_augmentation": run.get("spatial_augmentation") or "none",
            "spatial_probability": float(probability) if probability not in (None, "") else 0.5,
            "spatial_scales": run.get("spatial_scales") or "8",
            "spatial_schedule": run.get("spatial_schedule") or "constant"}


def expanded_runs(matrices):
    candidates = [row for matrix in matrices for row in read_matrix(matrix)]
    for path in sorted(MATRIX.parent.glob("familias*/config.json")):
        candidates.append(read_json(path)["run"])
    discovered = {}
    for run in candidates:
        match = FAMILY_RUN_ID.fullmatch(run["run_id"])
        if (match and match["model"] == run["model"] and match["seed"] == str(run["seed"])
                and (match["supervision"] or "fine") == run["supervision"]
                and (match["regime"] or "g0").upper() == run["regime"]):
            discovered[run["run_id"]] = run
    discovered_seed_42 = {run["model"] for run in discovered.values()
                          if str(run["seed"]) == "42" and run["regime"] == "G0" and run["supervision"] == "fine"}
    for model in FAMILY_MODELS:
        if model not in discovered_seed_42:
            run_id = f"familias-20261218-{model}-s42"
            discovered[run_id] = {
                "run_id": run_id, "model": model, "seed": 42, "supervision": "fine", "regime": "G0",
            }
    return list(discovered.values())


def collect_rows(runs, allow_partial=False):
    run_ids = [run["run_id"] for run in runs]
    if len(set(run_ids)) != len(runs):
        raise ValueError("A matriz da rodada tem identificadores repetidos.")

    archive_paths, summary_rows, epoch_rows, status_rows = [], [], [], []
    for run in runs:
        run_id = run["run_id"]
        if not RUN_ID.fullmatch(run_id):
            raise ValueError(f"Identificador inesperado na matriz: {run_id}")
        run_dir = MATRIX.parent / run_id
        config_path = run_dir / "config.json"
        history_path = run_dir / "history.json"
        summary_path = run_dir / "summary.json"
        common = run_columns(run)
        optional_paths = (config_path, history_path, summary_path, run_dir / "train-clean-ids.json")
        archive_paths.extend(path for path in optional_paths if path.is_file())
        if allow_partial and not summary_path.is_file():
            status = "sem_resumo" if run_dir.is_dir() else "sem_diretorio"
            status_rows.append({**common, "status": status})
            continue

        config, history, summary = map(read_json, (config_path, history_path, summary_path))
        if run_columns(config["run"]) != common:
            raise ValueError(f"Configuração de treino divergente para {run_id}.")
        if [row["epoch"] for row in history] != list(range(1, summary["last_epoch"] + 1)) or not history:
            raise ValueError(f"Histórico incompleto para {run_id}.")
        best_epoch = summary["best_epoch"]
        if not 1 <= best_epoch <= len(history):
            raise ValueError(f"Melhor época inválida para {run_id}.")
        best = max(history, key=lambda row: row["validation"]["f1_macro"])
        if best["epoch"] != best_epoch or best["validation"]["f1_macro"] != summary["best_f1_macro"]:
            raise ValueError(f"Resumo e histórico divergem para {run_id}.")
        status_rows.append({**common, "status": "concluido"})
        summary_rows.append({
            **common, "gpu": config["gpu"], "best_epoch": best_epoch,
            "best_f1_macro": summary["best_f1_macro"],
            "accuracy_at_best_epoch": history[best_epoch - 1]["validation"]["accuracy"],
            "last_epoch": summary["last_epoch"], "reason": summary["reason"],
            "epoch_seconds_total": summary["epoch_seconds_total"],
        })
        default_probability = common["spatial_probability"] if common["spatial_augmentation"] != "none" else 0.0
        for epoch in history:
            row = {**common, **{key: epoch[key] for key in EPOCH_FIELDS}}
            row["training_spatial_probability"] = epoch.get("training_spatial_probability", default_probability)
            for split in ("validation", "train_clean"):
                row.update({f"{split}_{key}": epoch[split][key] for key in METRIC_FIELDS})
            epoch_rows.append(row)

    summary_rows.sort(key=lambda row: -row["best_f1_macro"])
    return archive_paths, summary_rows, epoch_rows, status_rows


def write_archive(archive_path, archive_name, sources, tables, slurm=None):
    with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
        for path in sources:
            archive.write(path, f"{archive_name}/{path.as_posix()}")
        for filename, rows in tables.items():
            if rows:
                csv_path = archive_path.parent / filename
                write_csv(csv_path, rows)
                archive.write(csv_path, f"{archive_name}/{filename}")
        if slurm is not None:
            archive.writestr(f"{archive_name}/slurm.txt", slurm)
    with ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("O pacote de resultados falhou no teste de integridade.")


def collect():
    runs = read_matrix(MATRIX)
    if len(runs) != 8:
        raise ValueError("Esperava oito treinos na matriz da rodada inicial.")
    paths, summary, epochs, _ = collect_rows(runs)
    logs = sorted(Path("logs").glob("eurosat-8_101936_*.out"))
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ARCHIVE.parent, prefix=".eurosat-101936-") as temporary:
        archive_path = Path(temporary) / ARCHIVE.name
        write_archive(archive_path, ARCHIVE.stem, [MATRIX, *paths, *logs],
                      {"epocas.csv": epochs, "resumo.csv": summary})
        archive_path.replace(ARCHIVE)

    print(f"{len(summary)} modelos e {len(epochs)} épocas reunidos em {ARCHIVE}.")


def slurm_status():
    names = "--name=" + ",".join(("eurosat-8", "eurosat-familias-5", "eurosat-familias-exp",
                                  "eurosat-familias-convnext", "eurosat-familias-variantes", "eurosat-familias-sementes",
                                  "eurosat-familias-regularizacao", "eurosat-familias-supervisao",
                                  "eurosat-familias-experimentos", "eurosat-familias-robustez",
                                  "eurosat-familias-patches", "eurosat-familias-adicionais", "eurosat-familias-cronograma"))
    user = f"--user={getpass.getuser()}"
    commands = (
        ["squeue", user, names, "--format=%i %j %T %R"],
        ["sacct", user, names, "--starttime=2026-12-18", "--allocations",
         "--format=JobID,JobName%32,State,ExitCode,Elapsed"],
    )
    sections = []
    for command in commands:
        try:
            result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace", timeout=12)
            output = result.stdout + result.stderr
        except (OSError, subprocess.TimeoutExpired) as error:
            output = str(error)
        sections.append(f"{command[0]}\n{output.strip()}")
    return "\n\n".join(sections) + "\n"


def collect_spatial(runs):
    paths, original_rows, sensitivity_rows = [], [], []
    for run in runs:
        run_dir = MATRIX.parent / run["run_id"]
        for evaluation in ("val-spatial", "test-spatial"):
            path = run_dir / evaluation / "metrics.json"
            if not path.is_file() or not path.with_name("predictions.csv.gz").is_file():
                continue
            result = read_json(path)
            config = read_json(run_dir / "config.json")
            summary = read_json(run_dir / "summary.json")
            common = run_columns(run)
            if (run_columns(result["run"]) != common
                    or result["manifest_sha256"] != config["manifest_sha256"]
                    or result["checkpoint_epoch"] != summary["best_epoch"]
                    or result["split"] != evaluation.split("-", 1)[0]
                    or result["sample_count"] != 4050):
                raise ValueError(f"Avaliação incompatível: {path}")
            paths.append(path)
            original = result["original"]
            common.update({key: result[key] for key in ("split", "sample_count", "checkpoint_epoch",
                                                        "perturb_seed", "repetitions")})
            superclass = original.get("superclass", {})
            auxiliary = original.get("auxiliary", {})
            original_rows.append({**common, **{key: original[key] for key in METRIC_FIELDS},
                                  "superclass_f1_macro": superclass.get("f1_macro"),
                                  "superclass_accuracy": superclass.get("accuracy"),
                                  "auxiliary_f1_macro": auxiliary.get("f1_macro"),
                                  "auxiliary_accuracy": auxiliary.get("accuracy")})
            sensitivity_rows.extend({**common, **{key: value for key, value in row.items()
                                                  if key != "recall_drop_pp"}}
                                    for row in result["sensitivities"])
    return paths, original_rows, sensitivity_rows


def collect_all():
    matrices = sorted(MATRIX.parent.glob("familias*.csv"))
    runs = [*read_matrix(MATRIX), *expanded_runs(matrices)]
    paths, summary, epochs, status = collect_rows(runs, allow_partial=True)
    spatial_paths, original, sensitivity = collect_spatial(runs)
    logs = sorted(Path("logs").glob("eurosat-8_101936_*.out"))
    logs += sorted(path for path in Path("logs").glob("eurosat-familias-*")
                   if path.is_file() and path.suffix in {".out", ".err"})
    with tempfile.TemporaryDirectory(prefix="eurosat-results-") as temporary:
        archive_path = Path(temporary) / f"{ALL_ARCHIVE}.zip"
        write_archive(archive_path, ALL_ARCHIVE, [MATRIX, *matrices, *paths, *logs, *spatial_paths],
                      {"epocas.csv": epochs, "resumo.csv": summary, "status.csv": status,
                       "metricas-originais.csv": original, "sensibilidade-espacial.csv": sensitivity},
                      slurm_status())
        with archive_path.open("rb") as archive:
            shutil.copyfileobj(archive, sys.stdout.buffer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="stream both rounds as a ZIP to stdout")
    if parser.parse_args().all:
        collect_all()
    else:
        collect()
