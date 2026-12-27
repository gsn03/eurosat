"""Treino, seleção de checkpoints e avaliação de sensibilidade espacial."""

import csv
import gzip
import math
import random
import tempfile
from contextlib import nullcontext
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .config import REGIMES, Run
from .data import (
    CLASSES,
    SUPERCLASSES,
    ImageSource,
    read_manifest,
    stable_seed,
    write_json,
)
from .dataset import loader, sample_rows
from .metrics import GROUP_MATRIX, sensitivity, summarize
from .models import build, input_size
from .spatial import SIDES

SELECTOR_WEIGHT = 0.2
DIAGNOSTIC_SEED = 1601


def select_device(requested):
    requested = ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    device = torch.device(requested)
    if device.type not in {"cuda", "cpu"} or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Dispositivo indisponível: {device}")
    return device


def autocast(device, precision):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16) if precision == "bf16" else nullcontext()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def forward(model, x, ids, run):
    crops = None
    if model.random_crops:
        choices = [random.Random(stable_seed(run.seed, image_id, "h2-crops")).sample(range(36), 3) for image_id in ids]
        crops = torch.tensor(choices, device=x.device)
    return model(x, crops)


def train_epoch(model, batches, optimizer, run, device):
    model.train()
    total_loss = torch.zeros((), device=device)
    samples = 0
    smoothing = REGIMES[run.regime][1]
    stream = iter(batches)
    while group := list(islice(stream, run.accumulation)):
        group_count = sum(len(y) for _, y, _, _ in group)
        optimizer.zero_grad(set_to_none=True)
        for images, fine, coarse, ids in group:
            images, fine, coarse = (v.to(device, non_blocking=True) for v in (images, fine, coarse))
            with autocast(device, run.precision):
                logits, auxiliary, selector = forward(model, images, ids, run)
                loss = F.cross_entropy(logits, fine, label_smoothing=smoothing, reduction="sum")
                if auxiliary is not None:
                    loss = loss + run.auxiliary_weight * F.cross_entropy(auxiliary, coarse, reduction="sum")
                if selector is not None:
                    loss = loss + SELECTOR_WEIGHT * F.cross_entropy(selector, fine, reduction="sum")
            (loss / group_count).backward()
            total_loss += loss.detach()
        optimizer.step()
        samples += group_count
    return float(total_loss / samples), samples


@torch.inference_mode()
def infer(model, batches, run, device, writer=None, condition=("original", 0, 0)):
    model.eval()
    labels, probability, coarse_probability = [], [], []
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    for images, fine, coarse, ids in batches:
        with autocast(device, run.precision):
            logits, auxiliary, _ = forward(model, images.to(device, non_blocking=True), ids, run)
        logits = logits.float()
        total_loss += F.cross_entropy(logits, fine.to(device, non_blocking=True), reduction="sum")
        probs = logits.softmax(1).cpu().numpy()
        aux = auxiliary.float().softmax(1).cpu().numpy() if auxiliary is not None else None
        labels.append(fine.numpy())
        probability.append(probs)
        if aux is not None:
            coarse_probability.append(aux)
        if writer is not None:
            group_preds = (probs @ GROUP_MATRIX).argmax(axis=1)
            aux_preds = aux.argmax(axis=1) if aux is not None else None
            for i, image_id in enumerate(ids):
                writer.writerow([run.run_id, run.seed, *condition, image_id, CLASSES[fine[i]], CLASSES[probs[i].argmax()],
                                 SUPERCLASSES[coarse[i]], SUPERCLASSES[group_preds[i]],
                                 SUPERCLASSES[aux_preds[i]] if aux_preds is not None else "",
                                 *probs[i], *(aux[i] if aux is not None else [""] * len(SUPERCLASSES))])
    labels = np.concatenate(labels)
    return summarize(labels, np.concatenate(probability), float(total_loss / len(labels)),
                     np.concatenate(coarse_probability) if coarse_probability else None)


def optimizer_for(model, run):
    normalizations = (torch.nn.modules.batchnorm._BatchNorm, torch.nn.LayerNorm, torch.nn.GroupNorm,
                      torch.nn.modules.instancenorm._InstanceNorm)
    decay, no_decay = [], []
    for module in model.modules():
        for name, parameter in module.named_parameters(recurse=False):
            if parameter.requires_grad:
                group = no_decay if name.endswith("bias") or isinstance(module, normalizations) else decay
                group.append(parameter)
    return torch.optim.AdamW([{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
                             lr=run.lr, weight_decay=run.weight_decay)


def save_checkpoint(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def best_checkpoint(path, state):
    keys = ("model", "run", "manifest_sha256", "epoch", "best_f1")
    save_checkpoint(path, {key: state[key] for key in keys})


def train(data, manifest, output, run, *, device, workers, resume=False, train_limit=None, val_limit=None):
    if run.stage in {"benchmark", "official"} and (train_limit is not None or val_limit is not None):
        raise ValueError("O benchmark e o protocolo oficial requerem as partições completas.")
    rows, manifest_sha = read_manifest(manifest)
    train_rows = sample_rows([r for r in rows if r["split"] == "train"], train_limit, DIAGNOSTIC_SEED)
    val_rows = sample_rows([r for r in rows if r["split"] == "val"], val_limit, DIAGNOSTIC_SEED)
    clean_rows = sample_rows(train_rows, run.clean_samples, DIAGNOSTIC_SEED)
    path = Path(output) / run.run_id
    if resume and not (path / "last.pt").is_file():
        raise ValueError(f"Checkpoint de retomada ausente: {path / 'last.pt'}")
    if not resume:
        path.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(run.seed)
    model = build(run).to(device)
    optimizer = optimizer_for(model, run)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=run.epochs)
    input_px = input_size(run.model)
    limits = {"train": train_limit, "val": val_limit}
    best_f1, best_epoch, epoch, history = -1.0, 0, 1, []
    config = {"run": asdict(run), "manifest_sha256": manifest_sha, "data": str(Path(data).resolve()),
              "limits": limits, "class_order": CLASSES, "superclass_order": SUPERCLASSES, "input_px": input_px,
              "optimizer": "AdamW", "scheduler": "CosineAnnealingLR", "normalization": "ImageNet",
              "initialization": "scratch", "augmentation": "rot90 + horizontal flip",
              "selector_weight": SELECTOR_WEIGHT, "effective_batch_size": run.batch_size * run.accumulation,
              "training_samples": len(train_rows), "validation_samples": len(val_rows),
              "workers": workers, "device": str(device), "pytorch": str(torch.__version__),
              "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "parameters": sum(p.numel() for p in model.parameters()),
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    spatial_sides = tuple(int(side) for side in run.spatial_scales.split("+"))
    if run.spatial_augmentation != "none":
        config["spatial_augmentation"] = {"condition": run.spatial_augmentation,
                                          "block_side": spatial_sides[0] if len(spatial_sides) == 1 else None,
                                          "block_sides": spatial_sides, "probability": run.spatial_probability,
                                          "schedule": run.spatial_schedule}
    if resume:
        state = torch.load(path / "last.pt", map_location="cpu", weights_only=True)
        if (Run(**state["run"]), state["manifest_sha256"], state["limits"]) != (run, manifest_sha, limits):
            raise ValueError("Configuração, amostragem ou manifesto divergente do checkpoint.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best_f1, best_epoch, history = state["best_f1"], state["best_epoch"], state["history"]
        epoch = state["epoch"] + 1
        if state["epoch"] == best_epoch:
            best_checkpoint(path / "best.pt", state)
        del state
    else:
        write_json(path / "config.json", config)
        write_json(path / "train-clean-ids.json", [row["image_id"] for row in clean_rows])
    with ImageSource(data) as source:
        common = (input_px, run.batch_size, workers, device)
        validation = loader(source, val_rows, *common)
        clean = loader(source, clean_rows, *common)
        while epoch <= run.epochs and epoch - 1 - best_epoch < run.patience:
            torch.manual_seed(stable_seed(run.seed, epoch, "model"))
            spatial_probability = run.spatial_probability_at_epoch(epoch)
            batches = loader(source, train_rows, *common, training_seed=run.seed, epoch=epoch,
                             spatial_augmentation=run.spatial_augmentation,
                             spatial_probability=spatial_probability, spatial_sides=spatial_sides)
            lr = optimizer.param_groups[0]["lr"]
            sync(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            loss, samples = train_epoch(model, batches, optimizer, run, device)
            sync(device)
            train_seconds = perf_counter() - start
            start = perf_counter()
            val = infer(model, validation, run, device)
            val_seconds = perf_counter() - start
            if not all(map(math.isfinite, (loss, val["cross_entropy"], val["f1_macro"]))):
                raise FloatingPointError(f"Perda ou F1 inválido na época {epoch}.")
            clean_metrics = infer(model, clean, run, device)
            f1 = val["f1_macro"]
            improved = f1 > best_f1
            if improved:
                best_epoch, best_f1 = epoch, f1
            history.append({"epoch": epoch, "lr": lr, "optimization_loss": loss, "validation": val,
                            "training_spatial_probability": spatial_probability,
                            "train_clean": clean_metrics, "f1_gap_pp": 100 * (clean_metrics["f1_macro"] - f1),
                            "loss_gap": val["cross_entropy"] - clean_metrics["cross_entropy"],
                            "train_seconds": train_seconds, "val_seconds": val_seconds,
                            "epoch_seconds": train_seconds + perf_counter() - start,
                            "train_images_per_second": samples / train_seconds,
                            "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None})
            scheduler.step()
            state = {"run": asdict(run), "model": model.state_dict(), "manifest_sha256": manifest_sha,
                     "limits": limits, "epoch": epoch, "best_epoch": best_epoch, "best_f1": best_f1, "history": history,
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}
            save_checkpoint(path / "last.pt", state)
            if improved:
                best_checkpoint(path / "best.pt", state)
            write_json(path / "history.json", history)
            print(f"{run.run_id} | época {epoch}/{run.epochs} | F1 macro val {f1:.4f} | perda {loss:.4f}", flush=True)
            epoch += 1
    seconds = sum(row["epoch_seconds"] for row in history)
    result = {"best_epoch": best_epoch, "best_f1_macro": best_f1, "last_epoch": history[-1]["epoch"],
              "degradation_pp": 100 * (best_f1 - history[-1]["validation"]["f1_macro"]),
              "epoch_seconds_total": seconds, "gpu_hours_epochs": seconds / 3600 if device.type == "cuda" else None,
              "reason": "early_stopping" if epoch <= run.epochs else "max_epochs"}
    write_json(path / "history.json", history)
    write_json(path / "summary.json", result)
    return result


def evaluate(data, manifest, checkpoint, output, *, split, repetitions, perturb_seed, device, workers,
             batch_size=None, limit=None):
    rows, manifest_sha = read_manifest(manifest)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if manifest_sha != state["manifest_sha256"]:
        raise ValueError("Manifesto divergente do checkpoint.")
    run = Run(**state["run"])
    rows = sample_rows([row for row in rows if row["split"] == split], limit, DIAGNOSTIC_SEED)
    model = build(run).to(device)
    model.load_state_dict(state["model"])
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Já existe uma avaliação em {output}.")
    output.parent.mkdir(parents=True, exist_ok=True)
    header = ["run_id", "train_seed", "condition", "block_side", "repetition", "image_id", "true", "predicted",
              "true_superclass", "predicted_superclass", "auxiliary_superclass",
              *(f"p_{c}" for c in CLASSES), *(f"aux_p_{c}" for c in SUPERCLASSES)]
    start = perf_counter()
    common = (input_size(run.model), batch_size or run.batch_size, workers, device)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".evaluation-") as work, ImageSource(data) as source:
        staged = Path(work) / "completed"
        staged.mkdir()
        with gzip.open(staged / "predictions.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            original = infer(model, loader(source, rows, *common), run, device, writer)
            conditions = {}
            for side in SIDES:
                for name in ("shuffle", "shift"):
                    metrics = []
                    for rep in range(repetitions):
                        batches = loader(source, rows, *common, condition=name, side=side, repetition=rep, perturb_seed=perturb_seed)
                        metrics.append(infer(model, batches, run, device, writer, (name, side, rep)))
                    conditions[name, side] = metrics
        result = {"run": asdict(run), "manifest_sha256": manifest_sha, "checkpoint_epoch": state["epoch"],
                  "split": split, "sample_count": len(rows), "perturb_seed": perturb_seed, "repetitions": repetitions,
                  "evaluation_seconds": perf_counter() - start, "original": original,
                  "sensitivities": sensitivity(original, conditions),
                  "conditions": {f"{name}-{side}": scores for (name, side), scores in conditions.items()}}
        write_json(staged / "metrics.json", result)
        staged.rename(output)
    return result
