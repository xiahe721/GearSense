"""Tests for the deterministic dataset and run insights."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import DatasetVersion, Job, User
from app.db.session import Base
from app.errors import DomainError
from app.insights import dataset_card, run_card
from app.services.datasets import dataset_insights
from app.services.jobs import run_insights
from app.storage.filesystem import manifest

WINDOW = 512
SAMPLE_RATE = 5120
SEGMENT_FIELDS = ["file", "cls", "cls_cn", "start", "length", "group_id", "sample_rate_hz"]


def write_package(root: Path, *, files: int = 2, classes=("normal", "fault"), windows: int = 40) -> dict:
    (root / "signals").mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for index in range(files):
        name = f"file{index}.npy"
        np.save(root / "signals" / name, np.random.default_rng(index).normal(size=(windows * WINDOW, 2)).astype(np.float32))
        for window in range(windows):
            label = classes[(index + window) % len(classes)]
            records.append(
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
    with (root / "segments.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SEGMENT_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    return manifest(root, "demo", "v1", "Demo")


def codes(card: dict) -> list[str]:
    return [issue["code"] for issue in card["quality"]["issues"]]


class DatasetCardTests(unittest.TestCase):
    def test_healthy_dataset_has_no_issues(self) -> None:
        data = write_package(Path(tempfile.mkdtemp()), files=3, windows=40)
        card = dataset_card(data)
        self.assertEqual(card["quality"]["status"], "ok", card["quality"])
        self.assertEqual(card["shape"]["files"], 3)
        self.assertEqual(card["shape"]["window"], WINDOW)
        self.assertEqual(card["labels"]["classes"][0]["share"] > 0, True)

    def test_single_source_file_is_flagged(self) -> None:
        card = dataset_card(write_package(Path(tempfile.mkdtemp()), files=1))
        self.assertIn("SINGLE_SOURCE_FILE", codes(card))
        self.assertEqual(card["quality"]["status"], "warning")

    def test_class_imbalance_is_flagged(self) -> None:
        root = Path(tempfile.mkdtemp())
        (root / "signals").mkdir(parents=True)
        np.save(root / "signals" / "a.npy", np.zeros((4000, 2), dtype=np.float32))
        records = [{"file": "a.npy", "cls": "major", "cls_cn": "major", "start": i * WINDOW, "length": WINDOW, "group_id": "a", "sample_rate_hz": SAMPLE_RATE} for i in range(100)]
        records += [{"file": "a.npy", "cls": "minor", "cls_cn": "minor", "start": 100 * WINDOW + i * WINDOW, "length": WINDOW, "group_id": "a", "sample_rate_hz": SAMPLE_RATE} for i in range(5)]
        with (root / "segments.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=SEGMENT_FIELDS)
            writer.writeheader()
            writer.writerows(records)
        np.save(root / "signals" / "a.npy", np.zeros((105 * WINDOW, 2), dtype=np.float32))
        card = dataset_card(manifest(root, "demo", "v1", "Demo"))
        self.assertIn("CLASS_IMBALANCE", codes(card))
        self.assertIn("SMALL_CLASS", codes(card))

    def test_missing_sample_rate_is_an_error(self) -> None:
        card = dataset_card({"overview": {"segment_count": 3, "window": 64, "classes": [{"id": "a", "name": "a", "segments": 3}]}})
        self.assertIn("SAMPLE_RATE_MISSING", codes(card))
        self.assertEqual(card["quality"]["status"], "error")

    def test_split_without_test_samples_is_an_error(self) -> None:
        card = dataset_card(
            {
                "overview": {
                    "sample_rate_hz": SAMPLE_RATE,
                    "window": WINDOW,
                    "segment_count": 2,
                    "file_count": 2,
                    "channels": ["a", "b"],
                    "classes": [{"id": "x", "name": "x", "segments": 2}],
                    "split": {"train": 2, "gap": 0, "test": 0},
                }
            }
        )
        self.assertIn("NO_TEST_SPLIT", codes(card))
        self.assertEqual(card["quality"]["status"], "error")


def single_job(**overrides) -> SimpleNamespace:
    job = {
        "id": "job-1",
        "status": "completed",
        "config": {"name": "run", "dataset_version_id": "v1", "task_type": "single", "preprocessing": "dataset_default"},
        "result": {
            "route": "传统机器学习",
            "model": "随机森林",
            "dataset": "Demo",
            "feature_mode": "rich",
            "feature_count": 40,
            "channels": [0, 1],
            "class_ids": ["normal", "fault"],
            "classes": ["正常", "故障"],
            "metrics": {
                "accuracy": 0.8,
                "macro_f1": 0.62,
                "weighted_f1": 0.8,
                "cv_macro_f1": 0.95,
                "recall": [1.0, 0.0],
                "confusion_matrix": [[10, 0], [4, 0]],
                "n_train": 30,
                "n_test": 14,
            },
        },
        "error": None,
    }
    job.update(overrides)
    return SimpleNamespace(**job)


class RunCardTests(unittest.TestCase):
    def test_headline_and_per_class_come_from_the_stored_result(self) -> None:
        card = run_card(single_job())
        self.assertEqual(card["task_type"], "single")
        self.assertAlmostEqual(card["headline"]["value"], 0.62)
        self.assertEqual([item["name"] for item in card["per_class"]], ["正常", "故障"])

    def test_diagnostics_point_at_actionable_problems(self) -> None:
        card = run_card(single_job())
        found = [issue["code"] for issue in card["diagnostics"]]
        self.assertIn("CLASS_NOT_RECALLED", found)
        self.assertIn("CV_TEST_GAP", found)
        self.assertIn("TOP_CONFUSION", found)
        self.assertIn("SMALL_TEST_SET", found)
        self.assertEqual(card["quality"]["status"], "warning")

    def test_confusions_are_ranked_by_count(self) -> None:
        card = run_card(single_job())
        self.assertEqual(card["confusions"][0], {"expected": "故障", "predicted": "正常", "count": 4})

    def test_multilabel_result_is_normalized(self) -> None:
        job = SimpleNamespace(
            id="job-2",
            status="completed",
            config={"dataset_version_id": "v1", "task_type": "multilabel"},
            result={
                "task_type": "multilabel",
                "route": "复合故障多标签",
                "classes": ["齿轮点蚀", "齿根裂纹"],
                "metrics": {
                    "macro_f1": 0.71,
                    "exact_match": 0.6,
                    "validation": {"macro_f1": 0.93},
                    "per_label": [
                        {"label": "gear_pitting", "name": "齿轮点蚀", "recall": 0.8, "precision": 0.7, "f1": 0.75, "support": 10},
                        {"label": "teeth_crack", "name": "齿根裂纹", "recall": 0.0, "precision": 0.0, "f1": 0.0, "support": 4},
                    ],
                    "n_test": 14,
                },
            },
            error=None,
        )
        card = run_card(job)
        self.assertEqual(card["task_type"], "multilabel")
        self.assertEqual(len(card["per_class"]), 2)
        found = [issue["code"] for issue in card["diagnostics"]]
        self.assertIn("CLASS_NOT_RECALLED", found)
        self.assertIn("VALIDATION_TEST_GAP", found)

    def test_failed_run_reports_the_error(self) -> None:
        job = single_job(id="job-3", status="failed", result=None, error="切分后缺少训练集或测试集")
        card = run_card(job)
        self.assertEqual(card["diagnostics"][0]["code"], "RUN_FAILED")
        self.assertEqual(card["quality"]["status"], "error")
        self.assertIsNone(card["headline"]["value"])

    def test_comparison_uses_the_baseline_metric(self) -> None:
        baseline = single_job(id="job-0")
        baseline.result = {**baseline.result, "metrics": {**baseline.result["metrics"], "macro_f1": 0.5}}
        card = run_card(single_job(), baseline)
        self.assertEqual(card["headline"]["baseline"], 0.5)
        self.assertAlmostEqual(card["headline"]["delta"], 0.12)
        self.assertEqual(card["headline"]["label"], "Macro F1")


class InsightServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.db = sessionmaker(bind=self.engine)()
        self.user = User(id="user-1", username="u", password_hash="x", role="researcher")
        self.db.add(self.user)
        self.db.commit()

    def tearDown(self) -> None:
        self.db.close()
        self.engine.dispose()

    def add_version(self, data: dict, root: Path) -> None:
        self.db.add(
            DatasetVersion(
                id="version-1",
                dataset_id="demo",
                version="v1",
                name="Demo",
                source_uri=root.as_uri(),
                source_type="browser_upload",
                manifest=data,
                status="validated",
                owner_id=self.user.id,
            )
        )
        self.db.commit()

    def add_job(self, job_id: str, created_at, result: dict) -> None:
        self.db.add(
            Job(
                id=job_id,
                status="completed",
                config={"dataset_version_id": "version-1", "task_type": "single", "name": job_id},
                result=result,
                owner_id=self.user.id,
                created_at=created_at,
            )
        )
        self.db.commit()

    def test_card_accepts_the_segment_summary_shapes(self) -> None:
        from app.insights.dataset import dataset_card

        manifest = {
            "name": "Demo",
            "overview": {"sample_rate_hz": 12800, "window": 2048, "file_count": 2, "class_count": 2},
        }
        modern = dataset_card(
            manifest,
            summary={
                "classes": [{"id": "normal", "name": "正常", "segments": 5}, {"id": "fault", "name": "故障", "segments": 3}],
                "splits": [{"name": "train", "count": 6}, {"name": "test", "count": 2}],
                "total": 8,
            },
        )
        self.assertEqual(modern["shape"]["segments"], 8)
        self.assertEqual({item["id"] for item in modern["labels"]["classes"]}, {"normal", "fault"})

        legacy = dataset_card(
            manifest,
            summary={
                "classes": [{"name": "normal", "count": 5}, {"name": "fault", "count": 3}],
                "splits": [{"name": "train", "count": 6}, {"name": "test", "count": 2}],
                "total": 8,
            },
        )
        self.assertEqual(legacy["shape"]["segments"], 8)

    def test_dataset_insights_include_the_version_id(self) -> None:
        root = Path(tempfile.mkdtemp())
        self.add_version(write_package(root), root)
        card = dataset_insights(self.db, "version-1")
        self.assertEqual(card["dataset_version_id"], "version-1")
        self.assertIn("quality", card)
        # Split totals come from the segment table, not the manifest.
        self.assertGreater(card["splits"]["train"], 0)
        self.assertGreater(card["splits"]["test"], 0)
        self.assertNotIn("NO_TEST_SPLIT", codes(card))

    def test_unknown_dataset_is_a_domain_error(self) -> None:
        with self.assertRaises(DomainError) as context:
            dataset_insights(self.db, "missing")
        self.assertEqual(context.exception.code, "DATASET_NOT_FOUND")

    def test_run_insights_compare_against_the_previous_run(self) -> None:
        from datetime import datetime, timedelta, timezone

        now = datetime.now(timezone.utc)
        newer = single_job().result
        older = {**newer, "metrics": {**newer["metrics"], "macro_f1": 0.4}}
        self.add_job("older", now - timedelta(hours=1), older)
        self.add_job("newer", now, newer)
        card = run_insights(self.db, "newer", self.user)
        self.assertEqual(card["headline"]["baseline"], 0.4)
        self.assertAlmostEqual(card["headline"]["delta"], 0.22)
        self.assertEqual(card["job_id"], "newer")


if __name__ == "__main__":
    unittest.main()