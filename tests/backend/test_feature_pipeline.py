"""Regression tests for dataset-driven feature specs and import integrity."""

from __future__ import annotations

import csv
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException

from app.services.imports import package_root, segment_preview
from app.services.jobs import validate_feature_request
from app.datasets.adapters import build_normalized_dataset
from app.ml.dataset_spec import (
    A6_SPEC,
    ChannelRole,
    ChannelSpec,
    DatasetSpec,
    DatasetSpecError,
    dataset_spec_from_manifest,
)
from app.ml.feature_registry import (
    FeatureSelectionError,
    feature_options,
    resolve_selection,
    selection_from_metadata,
)
from app.ml.training import train_ml


def make_spec(channel_count: int, sample_rate_hz: float = 12800.0) -> DatasetSpec:
    channels = tuple(
        ChannelSpec(index=index, name=f"通道 {index + 1}", source_column=f"ch{index}")
        for index in range(channel_count)
    )
    return DatasetSpec(
        sample_rate_hz=sample_rate_hz,
        channels=channels,
        window=256,
        band_limit_hz=sample_rate_hz / 2.0,
    )


def write_dataset(root: Path, channel_count: int = 8, files: int = 6, windows: int = 10) -> dict:
    """Write a normalized package with a per-window sample rate column."""
    (root / "signals").mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    classes = ["healthy", "wear", "broken"]
    rng = np.random.default_rng(0)
    for file_index in range(files):
        label = classes[file_index % len(classes)]
        signal = rng.normal(loc=0.0, scale=1.0 + file_index, size=(windows * 128 + 128, channel_count))
        name = f"{file_index:03d}_{label}.npy"
        np.save(root / "signals" / name, signal.astype(np.float32))
        for window_index in range(windows):
            rows.append(
                {
                    "file": name,
                    "cls": label,
                    "cls_cn": label,
                    "start": window_index * 128,
                    "length": 128,
                    "group_id": name,
                    "sample_rate_hz": 12800,
                }
            )
    with (root / "segments.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    channels = [
        {"id": f"ch_{index}", "name": f"motor_{index}", "source_column": f"motor_{index}", "role": "signal", "unit": "g"}
        for index in range(channel_count)
    ]
    return {
        "format": "gearsense_normalized_v2",
        "overview": {
            "sample_rate_hz": 12800,
            "window": 128,
            "channel_count": channel_count,
            "channels": channels,
            "segment_count": len(rows),
            "classes": [{"id": label, "name": label} for label in classes],
        },
    }


class FeatureSpecTests(unittest.TestCase):
    def test_a6_preset_keeps_historical_feature_sets(self) -> None:
        compact = resolve_selection("compact", A6_SPEC)
        rich = resolve_selection("rich", A6_SPEC)
        self.assertEqual(compact.dimension, 17)
        self.assertEqual(compact.names[:3], ("std_Ch1电机", "std_Ch2行星x", "std_Ch3行星y"))
        self.assertEqual(rich.dimension, 202)
        self.assertEqual(rich.names[0], "mean_Ch1电机")
        self.assertEqual(rich.names[-1], "env_entropy_Ch8减速z")
        bands = [name for name in rich.names if name.startswith("band_")]
        self.assertEqual(len(bands), 35)
        self.assertEqual(bands[0], "band_0_200_Ch1电机")
        self.assertEqual(bands[-1], "band_1500_2000_Ch8减速z")

    def test_names_match_extracted_values_for_several_channel_counts(self) -> None:
        rng = np.random.default_rng(1)
        for channel_count in (3, 8, 12):
            spec = make_spec(channel_count)
            selection = resolve_selection("rich", spec)
            segment = rng.normal(size=(128, channel_count))
            values = selection.extract(segment)
            self.assertEqual(values.shape[0], selection.dimension)
            self.assertEqual(selection.dimension, 27 * channel_count)
            self.assertFalse(np.isnan(values).any())

    def test_analysis_channels_exclude_process_quantities(self) -> None:
        roles = [
            ChannelRole.SPEED,
            ChannelRole.TORQUE,
            ChannelRole.VIBRATION,
            ChannelRole.VIBRATION,
            ChannelRole.VIBRATION,
            ChannelRole.VIBRATION,
            ChannelRole.VIBRATION,
            ChannelRole.VIBRATION,
        ]
        channels = tuple(
            ChannelSpec(index=index, name=f"c{index}", role=role)
            for index, role in enumerate(roles)
        )
        spec = DatasetSpec(sample_rate_hz=12800, channels=channels, band_limit_hz=6400)
        selection = resolve_selection("rich", spec)
        self.assertEqual(selection.dimension, 13 * 8 + 9 * 6 + 5 * 6)
        self.assertEqual(
            [channel.index for channel in spec.analysis_channels], [2, 3, 4, 5, 6, 7]
        )

    def test_compact_requires_a6_layout(self) -> None:
        spec = make_spec(8)
        with self.assertRaises(FeatureSelectionError) as context:
            resolve_selection("compact", spec)
        self.assertIn("A6", str(context.exception))
        options = {option["id"]: option for option in feature_options(spec)}
        self.assertFalse(options["compact"]["available"])
        self.assertIn("A6", options["compact"]["reason"])
        self.assertTrue(options["rich"]["available"])
        self.assertEqual(options["rich"]["dimension"], 216)

    def test_unknown_group_and_channel_are_rejected(self) -> None:
        spec = make_spec(4)
        with self.assertRaises(FeatureSelectionError):
            resolve_selection("rich", spec, ["time", "banana"])
        with self.assertRaises(FeatureSelectionError):
            resolve_selection("rich", spec, ["time"], [0, 9])
        with self.assertRaises(FeatureSelectionError):
            resolve_selection("missing-mode", spec)

    def test_selection_metadata_round_trips(self) -> None:
        spec = make_spec(12, sample_rate_hz=5120)
        selection = resolve_selection("rich", spec, ["time", "envelope"], [0, 2, 5])
        metadata = selection.to_metadata()
        restored = selection_from_metadata(metadata)
        self.assertEqual(restored.names, selection.names)
        self.assertEqual(restored.dimension, selection.dimension)
        segment = np.random.default_rng(2).normal(size=(64, 12))
        np.testing.assert_allclose(restored.extract(segment), selection.extract(segment))

        tampered = {**metadata, "feature_count": selection.dimension + 1}
        with self.assertRaises(ValueError):
            selection_from_metadata(tampered)

    def test_manifest_without_sample_rate_is_rejected(self) -> None:
        with self.assertRaises(DatasetSpecError):
            dataset_spec_from_manifest({"overview": {"channels": ["a", "b"]}})

    def test_manifest_channel_count_mismatch_is_rejected(self) -> None:
        manifest = {
            "overview": {
                "sample_rate_hz": 5120,
                "channels": [{"name": "a"}, {"name": "b"}],
            }
        }
        with self.assertRaises(DatasetSpecError):
            dataset_spec_from_manifest(manifest, channel_count=3)

    def test_job_creation_rejects_unsupported_feature_mode(self) -> None:
        manifest = make_spec(8).to_metadata()
        config = {
            "dataset_version_id": "test-version",
            "feature_mode": "compact",
            "feature_groups": [],
            "channels": [],
            "model_id": "random_forest",
            "dataset_manifest": {"format": "gearsense_normalized_v2", "overview": manifest},
        }
        with self.assertRaises(HTTPException) as context:
            validate_feature_request(config)
        self.assertEqual(context.exception.status_code, 422)

        config["feature_mode"] = "rich"
        validate_feature_request(config)


class ImportIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        for name, columns in (("first.csv", ["speed", "torque"]), ("second.csv", ["speed", "torque"])):
            with (self.source / name).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(columns)
                for value in range(16):
                    writer.writerow([value, value + 0.5])

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def mapping(self, **extra: object) -> dict:
        return {
            "files": ["first.csv", "second.csv"],
            "channel_columns": ["speed", "torque"],
            "window_length": 4,
            "hop_length": 4,
            "sample_rate_hz": 12800,
            **extra,
        }

    def test_segments_csv_covers_union_of_metadata_columns(self) -> None:
        output = self.root / "normalized"
        overview = build_normalized_dataset(
            self.source,
            output,
            self.mapping(
                file_metadata={
                    "first.csv": {"severity": "low"},
                    "second.csv": {"site": "testbed"},
                }
            ),
        )
        self.assertEqual(overview["sample_rate_hz"], 12800)
        with (output / "segments.csv").open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        self.assertIn("meta_severity", reader.fieldnames or [])
        self.assertIn("meta_site", reader.fieldnames or [])
        self.assertEqual(rows[0]["meta_severity"], "low")
        self.assertEqual(rows[0]["meta_site"], "")
        self.assertTrue(all(float(row["sample_rate_hz"]) == 12800.0 for row in rows))

    def test_missing_or_invalid_sample_rate_is_rejected(self) -> None:
        for value in (None, 0, "", "abc", -5):
            mapping = self.mapping()
            mapping["sample_rate_hz"] = value
            with self.assertRaises(ValueError):
                build_normalized_dataset(self.source, self.root / f"out-{value}", mapping)

    def test_mixed_channel_counts_are_rejected(self) -> None:
        with (self.source / "second.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["speed", "torque", "extra"])
            for value in range(16):
                writer.writerow([value, value, value])
        mapping = self.mapping()
        mapping.pop("channel_columns")
        with self.assertRaises(ValueError) as context:
            build_normalized_dataset(self.source, self.root / "normalized", mapping)
        self.assertIn("second.csv", str(context.exception))

    def test_unknown_channel_column_is_rejected(self) -> None:
        mapping = self.mapping(channel_columns=["speed", "missing"])
        with self.assertRaises(ValueError) as context:
            build_normalized_dataset(self.source, self.root / "normalized", mapping)
        self.assertIn("missing", str(context.exception))

    def test_unknown_label_column_is_rejected(self) -> None:
        mapping = self.mapping(label_column="fault")
        with self.assertRaises(ValueError) as context:
            build_normalized_dataset(self.source, self.root / "normalized", mapping)
        self.assertIn("fault", str(context.exception))

    def test_package_root_prefers_directory_with_segments(self) -> None:
        nested = self.root / "extract" / "package"
        (nested / "signals").mkdir(parents=True)
        (nested / "segments.csv").write_text("file,cls,start,length\n", encoding="utf-8")
        self.assertEqual(package_root(self.root / "extract"), nested)

        flat = self.root / "flat"
        (flat / "signals").mkdir(parents=True)
        (flat / "segments.csv").write_text("file,cls,start,length\n", encoding="utf-8")
        self.assertEqual(package_root(flat), flat)

    def test_package_preview_uses_package_channel_details(self) -> None:
        package = self.root / "package"
        data = write_dataset(package)
        preview = segment_preview(package, data["overview"])
        self.assertTrue(preview["head"])
        self.assertEqual(len(preview["signal_stats"]), 8)
        self.assertEqual(preview["signal_stats"][0]["role"], "signal")

    def test_package_root_rejects_ambiguous_packages(self) -> None:
        ambiguous = self.root / "ambiguous"
        for name in ("a", "b"):
            (ambiguous / name / "signals").mkdir(parents=True)
            (ambiguous / name / "segments.csv").write_text("file,cls,start,length\n", encoding="utf-8")
        with self.assertRaises(HTTPException) as context:
            package_root(ambiguous)
        self.assertEqual(context.exception.status_code, 400)


class ZipImportTests(unittest.TestCase):
    def test_zip_members_are_not_left_inside_the_package(self) -> None:
        import zipfile

        root = Path(tempfile.mkdtemp())
        source = root / "upload.zip"
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("a.csv", "t,a,b,label\n0,1,2,inner\n1,2,3,outer\n" * 600)
            archive.writestr("b.csv", "t,a,b,label\n0,1,2,inner\n1,2,3,outer\n" * 600)
        output = root / "normalized"
        build_normalized_dataset(
            source,
            output,
            {"sample_rate_hz": 5120, "window_length": 256, "hop_length": 256, "channel_columns": ["a", "b"], "label_column": "label"},
        )
        self.assertTrue((output / "segments.csv").exists())
        leftovers = [item.name for item in output.iterdir() if item.name.startswith(("tmp", ".import-"))]
        self.assertEqual(leftovers, [])
        self.assertEqual(sorted(item.name for item in output.parent.glob(".import-*")), [])


class TrainingPipelineTests(unittest.TestCase):
    def test_imported_dataset_trains_rich_features_and_predicts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            manifest = write_dataset(dataset)
            config = {
                "dataset_id": "mcc5",
                "dataset_path": dataset.as_uri(),
                "dataset_name": "MCC5",
                "dataset_manifest": manifest,
                "dataset_version_id": "mcc5-v1",
                "feature_mode": "rich",
                "feature_groups": [],
                "channels": [],
                "model_id": "random_forest",
                "split_strategy": "file_temporal",
                "preprocessing": "dataset_default",
                "seed": 0,
            }
            with patch("app.ml.pipeline.settings", SimpleNamespace(data_root=root / "data")):
                result = train_ml(config, root / "artifacts", lambda progress, stage: None, threading.Event())

                self.assertEqual(result["feature_mode"], "rich")
                self.assertEqual(result["feature_count"], 216)
                self.assertEqual(len(result["feature_names"]), 216)
                self.assertEqual(result["feature_spec"]["channel_count"], 8)
                self.assertEqual(result["feature_spec"]["sample_rate_hz"], 12800)

                import joblib

                trained = joblib.load(result["artifact_uri"])
                self.assertIn("feature_spec", trained)
                selection = selection_from_metadata(trained["feature_spec"])
                segment = np.load(dataset / "signals" / sorted(path.name for path in (dataset / "signals").iterdir())[0])
                features = selection.extract(segment[:128]).reshape(1, -1)
                self.assertEqual(features.shape[1], selection.dimension)
                self.assertEqual(len(trained["model"].predict(features)), 1)


class DatasetSpecMetadataTests(unittest.TestCase):
    def test_spec_metadata_round_trips(self) -> None:
        spec = make_spec(5)
        restored = DatasetSpec.from_metadata(spec.to_metadata())
        self.assertEqual(restored.channel_count, 5)
        self.assertEqual(restored.sample_rate_hz, spec.sample_rate_hz)
        self.assertEqual(restored.band_limit_hz, spec.band_limit_hz)
        self.assertEqual(restored.feature_labels(), spec.feature_labels())

    def test_duplicate_channel_labels_are_disambiguated(self) -> None:
        channels = (
            ChannelSpec(index=0, name="vibration"),
            ChannelSpec(index=1, name="vibration"),
        )
        spec = DatasetSpec(sample_rate_hz=5120, channels=channels, band_limit_hz=2560)
        self.assertEqual(spec.feature_labels(), ("vibration", "vibration_1"))


if __name__ == "__main__":
    unittest.main()
