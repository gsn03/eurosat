"""Exportação dos resultados do treino e das avaliações espaciais."""

import csv
import json
import tempfile
from pathlib import Path
from statistics import mean


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(directory, name, rows):
    if rows:
        with (directory / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run_columns(run):
    return {key: run[key] for key in ("run_id", "model", "seed", "supervision", "regime")}


def training_tables(root):
    costs, curves = [], []
    for summary_file in sorted(root.glob("*/summary.json")):
        directory = summary_file.parent
        summary = read_json(summary_file)
        config = read_json(directory / "config.json")
        history = read_json(directory / "history.json")
        common = run_columns(config["run"])
        steady = history[1:] or history
        best = history[summary["best_epoch"] - 1]["validation"]
        elapsed = mean(row["epoch_seconds"] for row in steady)
        measured_on_full_benchmark = config["run"]["stage"] == "benchmark" and config["gpu"] is not None
        peaks = [row["peak_vram_bytes"] for row in history if row["peak_vram_bytes"] is not None]
        costs.append({**common, "stage": config["run"]["stage"], "gpu": config["gpu"],
                      "parameters": config["parameters"], "trainable_parameters": config["trainable_parameters"],
                      "effective_batch_size": config["effective_batch_size"], "best_epoch": summary["best_epoch"],
                      "best_val_f1_macro": best["f1_macro"], "best_val_accuracy": best["accuracy"],
                      "degradation_pp": summary["degradation_pp"], "first_epoch_seconds": history[0]["epoch_seconds"],
                      "mean_epoch_seconds": elapsed, "mean_val_seconds": mean(row["val_seconds"] for row in steady),
                      "mean_train_images_per_second": mean(row["train_images_per_second"] for row in steady),
                      "peak_vram_bytes": max(peaks, default=None), "gpu_hours_epochs": summary["gpu_hours_epochs"],
                      "estimated_gpu_hours_50_epochs": elapsed * 50 / 3600 if measured_on_full_benchmark else None})
        for row in history:
            curves.append({**common, "epoch": row["epoch"], "lr": row["lr"],
                           "optimization_loss": row["optimization_loss"],
                           "val_f1_macro": row["validation"]["f1_macro"], "train_f1_macro": row["train_clean"]["f1_macro"],
                           "val_cross_entropy": row["validation"]["cross_entropy"],
                           "train_cross_entropy": row["train_clean"]["cross_entropy"],
                           "f1_gap_pp": row["f1_gap_pp"], "loss_gap": row["loss_gap"]})
    return costs, curves


def spatial_tables(root):
    evaluations, sensitivity, recall, confusion = [], [], [], []
    for file in sorted(root.rglob("metrics.json")):
        if not file.with_name("predictions.csv.gz").is_file():
            continue
        result = read_json(file)
        common = {**run_columns(result["run"]), "evaluation": file.parent.relative_to(root).as_posix(),
                  "split": result["split"], "sample_count": result["sample_count"],
                  "perturb_seed": result["perturb_seed"], "repetitions": result["repetitions"]}
        original = result["original"]
        evaluations.append({**common, "f1_macro": original["f1_macro"], "accuracy": original["accuracy"],
                            "cross_entropy": original["cross_entropy"], "superclass_f1_macro": original["superclass"]["f1_macro"],
                            "auxiliary_f1_macro": original.get("auxiliary", {}).get("f1_macro"),
                            "evaluation_seconds": result["evaluation_seconds"]})
        for row in result["sensitivities"]:
            sensitivity.append({**common, **{key: value for key, value in row.items() if key != "recall_drop_pp"}})
            recall.extend({**common, "block_side": row["block_side"], "class": label, "recall_drop_pp": drop}
                          for label, drop in row["recall_drop_pp"].items())
        conditions = {"original": [original], **result["conditions"]}
        labels = sorted(original["per_class"])
        for condition, scores in conditions.items():
            for repetition, metrics in enumerate(scores):
                for i, true in enumerate(labels):
                    for j, predicted in enumerate(labels):
                        confusion.append({**common, "condition": condition, "repetition": repetition,
                                          "true": true, "predicted": predicted, "count": metrics["confusion"][i][j],
                                          "percent_by_true": metrics["confusion_percent_by_row"][i][j]})
    return evaluations, sensitivity, recall, confusion


def export(root, output):
    if not root.is_dir():
        raise ValueError(f"Diretório de execuções ausente: {root}")
    if output.exists():
        raise FileExistsError(f"Já existe um relatório em {output}.")
    costs, curves = training_tables(root)
    original, sensitivity, recall, confusion = spatial_tables(root)
    tables = {"training_cost": costs, "learning_curves": curves, "original_metrics": original,
              "sensitivity": sensitivity, "recall_by_class": recall, "confusion": confusion}
    if not any(tables.values()):
        raise ValueError(f"Nenhum resultado encontrado em {root}.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".report-") as temp:
        staged = Path(temp) / "completed"
        staged.mkdir()
        for name, rows in tables.items():
            write_csv(staged, name, rows)
        staged.rename(output)
    return {"output": str(output), "rows": {name: len(rows) for name, rows in tables.items() if rows}}
