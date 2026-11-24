"""Tests for the MCC5 multi-label (compound fault) route."""

from __future__ import annotations

import csv
import json
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from app.datasets.adapters import build_normalized_dataset
from app.ml import multilabel as ml
from app.ml.compound_features import FEATURE_ORDER, layout, names
from app.ml.dataset_spec import ChannelSpec, DatasetSpec
from app.ml.feature_registry import feature_options, resolve_selection
from app.ml.training import train_ml


WINDOW = 128
SAMPLE_RATE = 12800.0


def make_spec(channels: int = 2) -> DatasetSpec:
    specs = tuple(
        ChannelSpec(index=index, name=f"gearbox_{index}", role="vibration", source_column=f"gearbox_{index}")
        for index in range(channels)
    )
    return DatasetSpec(
        sample_rate_hz=SAMPLE_RATE,
        channels=specs,
        window=WINDOW,
        band_limit_hz=SAMPLE_RATE / 2,
    )


def write_signal(path: Path, rows: int, kind: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    time = np.arange(rows) / SAMPLE_RATE
    base = np.sin(2 * np.pi * (180 if "break" in kind else 70) * time)
    if "inner" in kind:
        base = base + 0.8 * np.sin(2 * np.pi * 640 * time)
    matrix = np.column_stack(
        [base + rng.normal(scale=0.2, size=rows), rng.normal(scale=1.0, size=rows)]
    )
    np.save(path, matrix.astype(np.float32))


def write_dataset(root: Path, files_per_combination: int = 2, windows: int = 24) -> dict:
    """Write a normalized package with MCC5-style compound labels."""
    (root / "signals").mkdir(parents=True, exist_ok=True)
    combinations = {
        "health": (),
        "bearing_inner": ("bearing_inner",),
        "teeth_break": ("teeth_break",),
        "break_inner": ("teeth_break", "bearing_inner"),
    }
    records: list[dict[str, object]] = []
    file_names: list[str] = []
    for kind, tokens in combinations.items():
        for repeat in range(files_per_combination):
            name = f"{kind}_{repeat}.npy"
            file_names.append(name)
            write_signal(root / "signals" / name, windows * WINDOW, kind, repeat + hash(kind) % 100)
            for window in range(windows):
                records.append(
                    {
                        "file": name,
                        "cls": ml.combination_text(tokens),
                        "cls_cn": ml.combination_display(tokens),
                        "labels": ml.encode_labels(tokens),
                        "start": window * WINDOW,
                        "length": WINDOW,
                        "group_id": name,
                        "sample_rate_hz": SAMPLE_RATE,
                    }
                )
    with (root / "segments.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    channels = [
        {"id": f"ch_{index}", "name": f"gearbox_{index}", "source_column": f"gearbox_{index}", "role": "vibration", "unit": "g"}
        for index in range(2)
    ]
    overview = {
        "task_type": "multilabel",
        "segment_count": len(records),
        "file_count": len(file_names),
        "files": file_names,
        "window": WINDOW,
        "hop_length": WINDOW,
        "sample_rate_hz": SAMPLE_RATE,
        "sampling_rate": SAMPLE_RATE,
        "channels": channels,
        "channel_count": 2,
        "channel_details": channels,
        "classes": [{"id": ml.combination_text(tokens), "name": ml.combination_display(tokens), "segments": 0} for tokens in combinations.values()],
        "validation": {"status": "validated", "errors": []},
    }
    return {
        "dataset_id": "compound-test",
        "version": "v1",
        "name": "复合故障测试集",
        "format": "gearsense_normalized_v2",
        "source_uri": root.as_uri(),
        "overview": overview,
        "files": [],
        "validation": {"status": "validated", "errors": []},
    }


class LabelParsingTest(unittest.TestCase):
    def test_separators_and_normal(self) -> None:
        self.assertEqual(
            ml.parse_labels("teeth_break＋bearing_inner"), ("bearing_inner", "teeth_break")
        )
        self.assertEqual(
            ml.parse_labels("teeth_break,bearing_outer"), ("bearing_outer", "teeth_break")
        )
        self.assertEqual(ml.parse_labels('["a","b"]'), ("a", "b"))
        self.assertEqual(ml.parse_labels("正常"), ())
        self.assertEqual(ml.parse_labels(""), ())
        self.assertEqual(ml.combination_text(()), "正常")
        self.assertEqual(ml.combination_display(("bearing_inner", "teeth_break")), "轴承内圈故障＋齿轮断齿")

    def test_normal_cannot_mix_with_fault(self) -> None:
        with self.assertRaises(ml.LabelFormatError):
            ml.parse_labels("正常＋bearing_inner")

    def test_indicator_matrix(self) -> None:
        rows = [
            {"labels": "[]"},
            {"labels": '["bearing_inner"]'},
            {"labels": '["bearing_inner","teeth_break"]'},
        ]
        universe = ml.label_universe(rows)
        matrix = ml.indicator_matrix(rows, universe)
        self.assertEqual(universe, ("bearing_inner", "teeth_break"))
        self.assertEqual(matrix.tolist(), [[0, 0], [1, 0], [1, 1]])

    def test_split_keeps_files_disjoint(self) -> None:
        rows = []
        for kind, tokens in (("a", ()), ("b", ("bearing_inner",)), ("c", ("teeth_break",))):
            for repeat in range(3):
                for window in range(10):
                    rows.append(
                        {
                            "file": f"{kind}_{repeat}.npy",
                            "group_id": f"{kind}_{repeat}.npy",
                            "cls": ml.combination_text(tokens),
                            "labels": ml.encode_labels(tokens),
                            "start": window * WINDOW,
                        }
                    )
        split, info = ml.split_rows(rows, "file_disjoint", seed=0)
        self.assertEqual(info["mode"], "file_disjoint")
        for combination in {tuple(ml.labels_for_row(row)) for row in split}:
            train_files = {row["file"] for row in split if row["split"] == "train" and tuple(ml.labels_for_row(row)) == combination}
            test_files = {row["file"] for row in split if row["split"] == "test" and tuple(ml.labels_for_row(row)) == combination}
            validation_files = {row["file"] for row in split if row["split"] == "validation" and tuple(ml.labels_for_row(row)) == combination}
            self.assertFalse(train_files & test_files)
            self.assertFalse(train_files & validation_files)
            self.assertFalse(test_files & validation_files)


class CompoundFeatureTest(unittest.TestCase):
    def test_dimensions_and_group_order(self) -> None:
        spec = make_spec(2)
        self.assertEqual(len(FEATURE_ORDER), 52)
        self.assertEqual(len(layout(spec)), 104)
        self.assertEqual(len(set(names(spec))), 104)
        options = {option["id"]: option for option in feature_options(spec)}
        self.assertTrue(options["compound"]["available"])
        self.assertEqual(options["compound"]["dimension"], 104)

    def test_extract_is_finite_and_group_sliced(self) -> None:
        spec = make_spec(2)
        rng = np.random.default_rng(0)
        segment = rng.normal(size=(WINDOW, 2))
        selection = resolve_selection("compound", spec, ["spectrum"], [0])
        values = selection.extract(segment)
        self.assertEqual(values.shape[0], 22)
        self.assertTrue(np.isfinite(values).all())
        full = resolve_selection("compound", spec)
        self.assertTrue(np.isfinite(full.extract(segment)).all())


class MultilabelImportTest(unittest.TestCase):
    def test_import_mcc5_style_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            combinations = {
                "health": (),
                "teeth_break": ("teeth_break",),
                "teeth_break_and_bearing_inner": ("teeth_break", "bearing_inner"),
            }
            for kind in combinations:
                csv_path = source / f"{kind}_M_torque_circulation_1000rpm_20Nm.csv"
                rng = np.random.default_rng(2)
                matrix = rng.normal(size=(WINDOW * 6, 2))
                with csv_path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["gearbox_x", "gearbox_y"])
                    writer.writerows(matrix)
            overview = build_normalized_dataset(
                source,
                root / "normalized",
                {
                    "files": [f"{kind}_M_torque_circulation_1000rpm_20Nm.csv" for kind in combinations],
                    "channel_columns": ["gearbox_x", "gearbox_y"],
                    "sample_rate_hz": SAMPLE_RATE,
                    "window_length": WINDOW,
                    "hop_length": WINDOW,
                    "task_type": "multilabel",
                },
            )
            self.assertEqual(overview["task_type"], "multilabel")
            self.assertEqual(overview["segment_count"], 18)
            self.assertIn("bearing_inner＋teeth_break", {item["id"] for item in overview["classes"]})
            self.assertEqual({item["id"] for item in overview["atomic_labels"]}, {"teeth_break", "bearing_inner"})
            with (root / "normalized" / "segments.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertIn("labels", rows[0])
            self.assertEqual(json.loads(rows[0]["labels"]), [])


class MultilabelTrainingTest(unittest.TestCase):
    def test_train_and_predict_windows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = write_dataset(root / "dataset", files_per_combination=2, windows=24)
            config = {
                "task_type": "multilabel",
                "dataset_id": "compound-test",
                "dataset_version_id": "compound-test-v1",
                "dataset_path": (root / "dataset").as_uri(),
                "dataset_name": manifest["name"],
                "dataset_manifest": manifest,
                "feature_mode": "compound",
                "feature_groups": [],
                "channels": [],
                "split_strategy": "file_temporal",
                "multi_model": "random_forest",
                "tune_thresholds": True,
                "seed": 0,
                "preprocessing": "dataset_default",
            }
            result = train_ml(config, root / "artifact", lambda *_: None, threading.Event())
            self.assertEqual(result["task_type"], "multilabel")
            self.assertEqual(result["labels"], ["bearing_inner", "teeth_break"])
            metrics = result["metrics"]
            for key in ("exact_match", "macro_f1", "hamming_loss", "validation_macro_f1"):
                self.assertIn(key, metrics)
            self.assertEqual(len(metrics["per_label"]), 2)
            self.assertEqual(len(result["thresholds"]), 2)
            self.assertGreater(metrics["n_train"] + metrics["n_validation"] + metrics["n_test"], 0)
            artifact = Path(result["artifact_uri"])
            self.assertTrue(artifact.exists())

            import joblib

            payload = joblib.load(artifact)
            from app.api.v1.predictions import _predict_multilabel

            values = np.random.default_rng(3).normal(size=(WINDOW * 5, 2))
            prediction = _predict_multilabel(payload, values, "dataset_default", 0.5)
            self.assertEqual(prediction["task_type"], "multilabel")
            self.assertEqual(prediction["windows"], 5)
            self.assertEqual(len(prediction["scores"]), 2)
            self.assertEqual(len(prediction["detected"]), 2)
            self.assertIsInstance(prediction["prediction"], list)

    def test_auto_route_selects_on_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = write_dataset(root / "dataset", files_per_combination=2, windows=20)
            config = {
                "task_type": "multilabel",
                "dataset_id": "compound-test",
                "dataset_version_id": "compound-test-v1",
                "dataset_path": (root / "dataset").as_uri(),
                "dataset_name": manifest["name"],
                "dataset_manifest": manifest,
                "feature_mode": "compound",
                "split_strategy": "file_temporal",
                "multi_model": "auto",
                "tune_thresholds": True,
                "seed": 0,
                "preprocessing": "dataset_default",
            }
            result = train_ml(config, root / "artifact", lambda *_: None, threading.Event())
            self.assertEqual(result["model_id"], "auto")
            self.assertGreaterEqual(len(result["candidate_models"]), 2)
            self.assertIn("channel_set", result)
            self.assertIn("自动优化", result["model"])
            metrics = result["metrics"]
            self.assertEqual(len(metrics["per_label"]), 2)
            self.assertTrue(0.0 <= metrics["macro_f1"] <= 1.0)

    def test_complex_labels_require_both_states(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = write_dataset(root / "dataset", files_per_combination=2, windows=24)
            # Keep only compound positives: every window has bearing_inner.
            segments = root / "dataset" / "segments.csv"
            with segments.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            for row in rows:
                row["cls"] = "teeth_break＋bearing_inner"
                row["labels"] = '["bearing_inner","teeth_break"]'
            with segments.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            config = {
                "task_type": "multilabel",
                "dataset_id": "compound-test",
                "dataset_version_id": "compound-test-v1",
                "dataset_path": (root / "dataset").as_uri(),
                "dataset_name": manifest["name"],
                "dataset_manifest": manifest,
                "feature_mode": "compound",
                "split_strategy": "file_temporal",
                "multi_model": "random_forest",
                "tune_thresholds": True,
                "seed": 0,
            }
            with self.assertRaises(ValueError):
                train_ml(config, root / "artifact", lambda *_: None, threading.Event())


class SingleLabelRegressionTest(unittest.TestCase):
    def test_single_route_still_trains(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dataset" / "signals").mkdir(parents=True)
            rows = []
            for index, label in enumerate(("healthy", "wear", "broken")):
                name = f"{label}.npy"
                write_signal(root / "dataset" / "signals" / name, 20 * WINDOW, label, index)
                for window in range(20):
                    rows.append(
                        {
                            "file": name,
                            "cls": label,
                            "cls_cn": label,
                            "start": window * WINDOW,
                            "length": WINDOW,
                            "group_id": name,
                            "sample_rate_hz": SAMPLE_RATE,
                        }
                    )
            with (root / "dataset" / "segments.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            channels = [
                {"id": "ch_0", "name": "gearbox_0", "source_column": "gearbox_0", "role": "vibration", "unit": "g"},
                {"id": "ch_1", "name": "gearbox_1", "source_column": "gearbox_1", "role": "vibration", "unit": "g"},
            ]
            manifest = {
                "dataset_id": "single",
                "version": "v1",
                "name": "单故障测试集",
                "format": "gearsense_normalized_v2",
                "source_uri": (root / "dataset").as_uri(),
                "overview": {
                    "task_type": "single",
                    "segment_count": len(rows),
                    "file_count": 3,
                    "window": WINDOW,
                    "sample_rate_hz": SAMPLE_RATE,
                    "channels": channels,
                    "channel_count": 2,
                    "channel_details": channels,
                    "classes": [{"id": label, "name": label} for label in ("healthy", "wear", "broken")],
                },
            }
            config = {
                "dataset_id": "single",
                "dataset_version_id": "single-v1",
                "dataset_path": (root / "dataset").as_uri(),
                "dataset_name": "单故障测试集",
                "dataset_manifest": manifest,
                "model_id": "random_forest",
                "feature_mode": "rich",
                "feature_groups": [],
                "channels": [],
                "split_strategy": "file_temporal",
                "preprocessing": "dataset_default",
            }
            result = train_ml(config, root / "artifact", lambda *_: None, threading.Event())
            self.assertEqual(result["route"], "传统机器学习")
            self.assertNotIn("task_type", result)
            self.assertIn("confusion_matrix", result["metrics"])


if __name__ == "__main__":
    unittest.main()
