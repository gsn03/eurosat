"""Dataset RGB, auditoria e manifesto compartilhado pelos experimentos."""

import csv
import hashlib
import io
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image

GROUPS = {
    "Agrícola": ("AnnualCrop", "PermanentCrop", "Pasture"),
    "Vegetação natural": ("Forest", "HerbaceousVegetation"),
    "Infraestrutura urbana": ("Industrial", "Residential", "Highway"),
    "Água": ("River", "SeaLake"),
}
CLASSES = tuple(sorted(name for names in GROUPS.values() for name in names))
SUPERCLASSES = tuple(GROUPS)
CLASS_TO_ID = {name: index for index, name in enumerate(CLASSES)}
TO_SUPERCLASS = tuple(next(i for i, names in enumerate(GROUPS.values()) if c in names) for c in CLASSES)
SPLITS = ("train", "val", "test")
FIELDS = ("image_id", "path", "class", "superclass", "split", "sha256")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
MULTISPECTRAL_FOLDERS = {"eurosatallbands", "eurosatms"}


def stable_seed(*values):
    key = json.dumps(values, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")


class ImageSource:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.archive = self.path.is_file() and self.path.suffix.lower() == ".zip"
        if not self.archive and not self.path.is_dir():
            raise ValueError(f"Forneça o ZIP do EuroSAT RGB ou sua pasta extraída: {self.path}")
        self._zip = None
        self._pid = None

    def __getstate__(self):
        return {**vars(self), "_zip": None, "_pid": None}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self._zip is not None:
            self._zip.close()
            self._zip = None

    def names(self):
        if self.archive:
            with ZipFile(self.path) as archive:
                return sorted(item.filename for item in archive.infolist() if not item.is_dir())
        return sorted(p.relative_to(self.path).as_posix() for p in self.path.rglob("*") if p.is_file())

    def read_rgb(self, name):
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
            raise ValueError(f"Caminho inválido no dataset: {name}")
        if self.archive:
            if self._zip is None or self._pid != os.getpid():
                self.__exit__()
                self._zip, self._pid = ZipFile(self.path), os.getpid()
            source = io.BytesIO(self._zip.read(name))
        else:
            source = self.path.joinpath(*relative.parts)
        with Image.open(source) as image:
            if image.mode != "RGB" or image.size != (64, 64):
                raise ValueError(f"{name}: esperado RGB 64×64, recebido {image.mode} {image.size}")
            return np.array(image, dtype=np.uint8)


def _allocate(counts, target):
    total = sum(counts.values())
    portions = {name: count * target // total for name, count in counts.items()}
    remainders = sorted(counts, key=lambda name: (-(counts[name] * target % total), name))
    for name in remainders[:target - sum(portions.values())]:
        portions[name] += 1
    return portions


def stratify(rows, seed):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["class"]].append(row)
    counts = {name: len(items) for name, items in buckets.items()}
    train = _allocate(counts, round(len(rows) * 0.70))
    val = _allocate({name: n - train[name] for name, n in counts.items()}, round(len(rows) * 0.15))
    for name, items in buckets.items():
        items.sort(key=lambda item: item["image_id"])
        random.Random(stable_seed(seed, name)).shuffle(items)
        cut = train[name]
        for split, selected in zip(SPLITS, (items[:cut], items[cut:cut + val[name]], items[cut + val[name]:])):
            for row in selected:
                row["split"] = split


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_manifest(rows):
    seen_ids, seen_paths, seen_hashes = set(), set(), set()
    counts = {split: Counter() for split in SPLITS}
    for row in rows:
        label, split = row["class"], row["split"]
        if label not in CLASS_TO_ID or split not in counts:
            raise ValueError(f"Classe ou partição inválida no manifesto: {row}")
        if row["superclass"] != SUPERCLASSES[TO_SUPERCLASS[CLASS_TO_ID[label]]]:
            raise ValueError(f"Superclasse incorreta: {row['image_id']}")
        for field, seen in (("image_id", seen_ids), ("path", seen_paths), ("sha256", seen_hashes)):
            value = row[field]
            if not value or value in seen:
                raise ValueError(f"Manifesto tem {field} vazio ou repetido: {value}")
            seen.add(value)
        counts[split][label] += 1
    for split, labels in counts.items():
        missing = sorted(set(CLASSES) - labels.keys())
        if missing:
            raise ValueError(f"Partição {split} sem exemplos destas classes: {', '.join(missing)}")
    return {split: dict(sorted(labels.items())) for split, labels in counts.items()}


def read_manifest(path):
    contents = Path(path).read_bytes()
    reader = csv.DictReader(io.StringIO(contents.decode("utf-8-sig")))
    if not set(FIELDS).issubset(reader.fieldnames or []):
        raise ValueError(f"Colunas esperadas do manifesto: {', '.join(FIELDS)}")
    rows = list(reader)
    validate_manifest(rows)
    return rows, hashlib.sha256(contents).hexdigest()


def prepare(data, manifest, seed, *, allow_subset=False, previous_manifest=None):
    manifest = Path(manifest)
    if manifest.exists():
        raise FileExistsError(f"Já existe um manifesto em {manifest}. Escolha outra saída para refazê-lo.")
    rows, invalid, duplicates = [], [], []
    skipped_multispectral = 0
    by_hash, ids = {}, set()
    with ImageSource(data) as source:
        for name in source.names():
            path = PurePosixPath(name)
            if path.suffix.lower() not in EXTENSIONS or path.name.startswith(".") or "__MACOSX" in path.parts:
                continue
            folders = {"".join(char for char in part.casefold() if char.isalnum()) for part in path.parts[:-1]}
            if folders & MULTISPECTRAL_FOLDERS:
                skipped_multispectral += 1
                continue
            labels = [part for part in path.parts[:-1] if part in CLASS_TO_ID]
            if len(labels) != 1:
                invalid.append({"path": name, "error": "classe EuroSAT não reconhecida ou ambígua"})
                continue
            label = labels[0]
            image_id = f"{label}/{path.name}"
            try:
                digest = hashlib.sha256(source.read_rgb(name).tobytes()).hexdigest()
            except (OSError, KeyError, ValueError) as exc:
                invalid.append({"path": name, "error": str(exc)})
                continue
            first = by_hash.get(digest)
            if first and first["class"] == label:
                duplicates.append({"removed": name, "kept": first["path"], "sha256": digest})
                continue
            if first or image_id in ids:
                invalid.append({"path": name, "error": "conflito de rótulo ou identificador duplicado"})
                continue
            row = dict(zip(FIELDS, (image_id, name, label, SUPERCLASSES[TO_SUPERCLASS[CLASS_TO_ID[label]]], "", digest)))
            by_hash[digest] = row
            ids.add(image_id)
            rows.append(row)
    rows.sort(key=lambda row: row["image_id"])
    manifest.parent.mkdir(parents=True, exist_ok=True)
    audit_path = manifest.with_suffix(".audit.json")
    seen_count = len(rows) + len(duplicates)
    audit = {"valid_rgb_files": seen_count, "unique_images": len(rows), "duplicates": duplicates,
             "invalid": invalid, "skipped_multispectral": skipped_multispectral,
             "split_seed": seed if previous_manifest is None else None,
             "previous_manifest": str(previous_manifest) if previous_manifest else None, "classes": CLASSES}
    write_json(audit_path, audit)
    if invalid or not rows or (seen_count != 27000 and not allow_subset):
        raise ValueError(f"Auditoria encontrou {seen_count} imagens RGB e {len(invalid)} problemas. Consulte {audit_path}.")
    if previous_manifest is None:
        stratify(rows, seed)
    else:
        with Path(previous_manifest).open(encoding="utf-8-sig", newline="") as file:
            previous = list(csv.DictReader(file))
        splits = {row["image_id"]: row["split"] for row in previous}
        if len(splits) != len(previous) or splits.keys() != ids:
            raise ValueError("O manifesto anterior deve conter os mesmos IDs, cada um exatamente uma vez.")
        for row in rows:
            row["split"] = splits[row["image_id"]]
    audit["split_counts"] = validate_manifest(rows)
    with manifest.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_json(audit_path, audit)
    return audit
