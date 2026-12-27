"""Receitas de treino e matriz do benchmark."""

import csv
import math
from dataclasses import dataclass, fields
from pathlib import Path

REGIMES = {
    "G0": (0.0, 0.0), "G1": (0.25, 0.05), "G2": (0.25, 0.0), "G3": (0.0, 0.05),
    "G4": (0.45, 0.10), "G5": (0.45, 0.0), "G6": (0.0, 0.10),
}
SPATIAL_AUGMENTATIONS = ("none", "shift", "shuffle", "shift-shuffle")
SPATIAL_TRAIN_SCALES = ("4", "8", "4+8+16")
SPATIAL_SCHEDULES = ("constant", "linear-up", "linear-down")
BENCHMARK = ("resnet18", "resnet18-hrm64", "convnext-tiny", "vit-tiny", "metaformer-hrm64")


@dataclass(frozen=True)
class Run:
    run_id: str
    model: str = "resnet18"
    seed: int = 42
    supervision: str = "fine"
    regime: str = "G0"
    auxiliary_weight: float = 0.3
    epochs: int = 50
    patience: int = 15
    batch_size: int = 32
    accumulation: int = 1
    lr: float = 0.001
    weight_decay: float = 0.0001
    clean_samples: int = 1024
    precision: str = "fp32"
    stage: str = "development"
    spatial_augmentation: str = "none"
    spatial_probability: float = 0.5
    spatial_scales: str = "8"
    spatial_schedule: str = "constant"

    def __post_init__(self):
        if self.regime not in REGIMES or self.supervision not in {"fine", "hierarchical"}:
            raise ValueError("Regime de regularização ou supervisão inválida.")
        if self.spatial_augmentation not in SPATIAL_AUGMENTATIONS:
            raise ValueError("Aumento espacial de treino inválido.")
        if not 0 <= self.spatial_probability <= 1 or self.spatial_scales not in SPATIAL_TRAIN_SCALES:
            raise ValueError("Probabilidade ou escalas de aumento espacial inválidas.")
        if self.spatial_schedule not in SPATIAL_SCHEDULES:
            raise ValueError("Cronograma de aumento espacial inválido.")
        if self.precision not in {"fp32", "bf16"} or self.stage not in {"development", "benchmark", "official"}:
            raise ValueError("Precisão ou etapa inválida.")
        if self.stage == "official" and (self.epochs, self.patience) != (50, 15):
            raise ValueError("Treinos oficiais usam 50 épocas e paciência 15.")
        if self.stage == "benchmark" and self.epochs != 3:
            raise ValueError("O benchmark usa três épocas.")
        if min(self.epochs, self.patience, self.accumulation, self.clean_samples) < 1 or self.batch_size < 2:
            raise ValueError("Épocas, paciência, acumulação e amostra devem ser positivas. Use lote ≥ 2.")
        rates = (self.lr, self.weight_decay, self.auxiliary_weight)
        if not all(map(math.isfinite, rates)) or self.lr <= 0 or min(rates) < 0 or self.seed < 0:
            raise ValueError("Confira taxa de aprendizado, decaimento, peso auxiliar e semente.")
        if not self.run_id or self.run_id in {".", ".."} or not all(c.isalnum() or c in "-_." for c in self.run_id):
            raise ValueError("Identificador de execução inválido.")

    def spatial_probability_at_epoch(self, epoch):
        if self.spatial_augmentation == "none":
            return 0.0
        if self.spatial_schedule == "constant":
            return self.spatial_probability
        progress = 0.5 if self.epochs == 1 else (epoch - 1) / (self.epochs - 1)
        if self.spatial_schedule == "linear-down":
            progress = 1 - progress
        return self.spatial_probability * progress


def write_benchmark(path, *, batch_size=32, seed=42):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[field.name for field in fields(Run)])
        writer.writeheader()
        for model in BENCHMARK:
            run = Run(f"benchmark-{model}-s{seed}", model, seed, epochs=3, batch_size=batch_size, stage="benchmark")
            writer.writerow(vars(run))


def read_matrix(path, index):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)) or set(columns) - Run.__dataclass_fields__.keys():
            raise ValueError("A matriz contém colunas desconhecidas ou repetidas.")
        rows = list(reader)
    if any(None in row for row in rows):
        raise ValueError("Há linhas com mais valores do que colunas na matriz.")
    ids = [row.get("run_id") for row in rows]
    if len(set(ids)) != len(ids) or not all(ids):
        raise ValueError("A matriz requer um run_id único por linha.")
    if not 0 <= index < len(rows):
        raise ValueError(f"A linha {index} não existe na matriz de {len(rows)} linhas. Comece em 0.")
    defaults = Run("defaults")
    config = {name: type(getattr(defaults, name))(value) for name, value in rows[index].items() if value}
    return Run(**config)
