"""Carregamento, augmentation geométrica e seleção de amostras fixas."""

import random
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .data import CLASS_TO_ID, TO_SUPERCLASS, _allocate, stable_seed
from .spatial import transform

MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


def sample_rows(rows, limit, seed):
    if limit is None or limit >= len(rows):
        return rows
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["class"]].append(row)
    allocation = _allocate({name: len(items) for name, items in buckets.items()}, limit)
    if min(allocation.values()) < 1:
        raise ValueError("A amostra precisa incluir pelo menos um exemplo de cada classe.")
    selected = []
    for name, items in buckets.items():
        selected.extend(random.Random(stable_seed(seed, name)).sample(items, allocation[name]))
    return sorted(selected, key=lambda row: row["image_id"])


class EuroSAT(Dataset):
    def __init__(self, source, rows, input_size, *, training_seed=None, epoch=0,
                 condition="original", side=0, repetition=0, perturb_seed=0,
                 spatial_augmentation="none", spatial_probability=0.5, spatial_sides=(8,)):
        self.source = source
        self.rows = rows
        self.input_size = input_size
        self.training_seed = training_seed
        self.epoch = epoch
        self.condition = condition, side, repetition, perturb_seed
        self.spatial_augmentation = spatial_augmentation
        self.spatial_probability = spatial_probability
        self.spatial_sides = spatial_sides

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_id = row["image_id"]
        rgb = self.source.read_rgb(row["path"])
        if self.training_seed is not None:
            rng = random.Random(stable_seed(self.training_seed, self.epoch, image_id, "augmentation"))
            rgb = np.rot90(rgb, rng.randrange(4))
            if rng.getrandbits(1):
                rgb = rgb[:, ::-1]
            if self.spatial_augmentation != "none":
                rng = random.Random(stable_seed(self.training_seed, self.epoch, image_id, "spatial-augmentation"))
                if rng.random() < self.spatial_probability:
                    seed = stable_seed(self.training_seed, "train-spatial-permutation")
                    side = rng.choice(self.spatial_sides)
                    condition = self.spatial_augmentation
                    if condition == "shift-shuffle":
                        condition = rng.choice(("shift", "shuffle"))
                    rgb = transform(rgb, image_id, condition, side, self.epoch, seed)
        else:
            rgb = transform(rgb, image_id, *self.condition)
        if self.input_size != 64:
            image = Image.fromarray(rgb).resize((self.input_size, self.input_size), Image.Resampling.BILINEAR)
            rgb = np.array(image, dtype=np.uint8)
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div_(255)
        fine = CLASS_TO_ID[row["class"]]
        return (tensor - MEAN) / STD, fine, TO_SUPERCLASS[fine], image_id


def loader(source, rows, input_size, batch_size, workers, device, **settings):
    seed = settings.get("training_seed")
    generator = torch.Generator().manual_seed(stable_seed(seed, settings.get("epoch", 0), "loader"))
    dataset = EuroSAT(source, rows, input_size, **settings)
    return DataLoader(dataset, batch_size=batch_size, shuffle=seed is not None, generator=generator,
                      num_workers=workers, pin_memory=device.type == "cuda")
