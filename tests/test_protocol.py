import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from eurosat.config import BENCHMARK, Run, read_matrix, write_benchmark
from eurosat.data import CLASSES, prepare, read_manifest
from eurosat.metrics import classification
from eurosat.spatial import SIDES, permute_blocks, transform


class ProtocolTests(unittest.TestCase):
    def test_block_permutation_preserves_rgb_triplets_and_can_be_inverted(self):
        rng = np.random.default_rng(27)
        rgb = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        pixels = np.unique(rgb.reshape(-1, 3), axis=0, return_counts=True)
        for side in SIDES:
            with self.subTest(side=side):
                order = rng.permutation((64 // side) ** 2)
                np.testing.assert_array_equal(permute_blocks(rgb, side, np.arange(len(order))), rgb)
                reordered = permute_blocks(rgb, side, order)
                np.testing.assert_array_equal(permute_blocks(reordered, side, np.argsort(order)), rgb)
                for condition in ("shuffle", "shift"):
                    actual = transform(rgb, "River/32.jpg", condition, side, 0, 2026)
                    repeated = transform(rgb, "River/32.jpg", condition, side, 0, 2026)
                    np.testing.assert_array_equal(actual, repeated)
                    for observed, expected in zip(np.unique(actual.reshape(-1, 3), axis=0, return_counts=True), pixels):
                        np.testing.assert_array_equal(observed, expected)

    def test_prepare_ignores_multispectral_branch_of_mixed_archive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "image.png"
            dataset = root / "dataset.zip"
            with ZipFile(dataset, "w") as zip_file:
                for c, label in enumerate(CLASSES):
                    for i in range(10):
                        Image.new("RGB", (64, 64), (c, i, 0)).save(image)
                        zip_file.write(image, f"EuroSAT/{label}/{i}.png")
                zip_file.write(image, f"EuroSAT/{CLASSES[-1]}/duplicate.png")
                zip_file.writestr("EuroSATallBands/Forest/unreadable.tif", "multispectral file")
            manifest = root / "manifest.csv"
            audit = prepare(dataset, manifest, 42, allow_subset=True)
            self.assertEqual(audit["skipped_multispectral"], 1)
            self.assertEqual(len(audit["duplicates"]), 1)
            self.assertEqual([sum(counts.values()) for counts in audit["split_counts"].values()], [70, 15, 15])
            rows, checksum = read_manifest(manifest)
            self.assertEqual(len({row["sha256"] for row in rows}), 100)
            self.assertEqual(len(checksum), 64)

    def test_benchmark_matrix_and_official_stopping_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            matrix = Path(temporary) / "benchmark.csv"
            write_benchmark(matrix)
            rows = [read_matrix(matrix, i) for i in range(len(BENCHMARK))]
            self.assertEqual(tuple(row.model for row in rows), BENCHMARK)
            self.assertEqual({row.epochs for row in rows}, {3})
        official = Run("official", stage="official")
        self.assertEqual((official.epochs, official.patience), (50, 15))
        with self.assertRaises(ValueError):
            Run("wrong", stage="official", patience=10)

    def test_metrics_keep_classes_without_predictions(self):
        result = classification(np.array([0, 0, 1]), np.array([0, 0, 0]), ("River", "SeaLake"))
        self.assertEqual(result["confusion"], [[2, 0], [1, 0]])
        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertAlmostEqual(result["f1_macro"], 0.4)
        self.assertEqual(result["per_class"]["SeaLake"]["precision"], 0.0)


if __name__ == "__main__":
    unittest.main()
