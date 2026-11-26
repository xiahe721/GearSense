"""Tests for the training plan contract and per-dataset capabilities."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import capabilities
from app.contracts import TrainingPlan, TrainingPlanError, require_consistent, route_of
from app.db.models import DatasetVersion, User
from app.db.session import Base
from app.errors import DomainError, message_for_validation
from app.ml.dataset_spec import dataset_spec_from_manifest
from app.schemas.api import JobRequest
from app.services.datasets import capabilities_for
from app.services.jobs import validate_feature_request
from app.storage.filesystem import manifest

WINDOW = 256
SAMPLE_RATE = 12800
SEGMENT_FIELDS = ["file", "cls", "cls_cn", "start", "length", "group_id", "sample_rate_hz"]


def write_package(root: Path, *, files: int = 2, labels=("normal", "teeth_break"), windows: int = 10, a6: bool = False) -> dict:
    """Write a normalized package and return its manifest."""
    (root / "signals").mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for index in range(files):
        name = f"file{index}.npy"
        rng = np.random.default_rng(index)
        np.save(root / "signals" / name, rng.normal(size=(windows * WINDOW, 8)).astype(np.float32))
        for window in range(windows):
            label = labels[(index + window) % len(labels)]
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
    if a6:
        header = ["segment"] + [f"raw_{kind}_Ch{channel}" for channel in range(1, 9) for kind in ("mean", "std")]
        with (root / "metadata.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=header)
            writer.writeheader()
            writer.writerow({name: 0 for name in header})
    return manifest(root, "demo", "v1", "Demo")


def describe(root: Path, **kwargs) -> tuple[dict, dict]:
    data = write_package(root, **kwargs)
    spec = dataset_spec_from_manifest(data)
    return spec, capabilities.build(spec, data)


def find(items: list[dict], item_id: str) -> dict:
    return next(item for item in items if item["id"] == item_id)


class TrainingPlanTests(unittest.TestCase):
    def test_route_is_derived_from_task_and_model(self) -> None:
        self.assertEqual(route_of(task_type="multilabel", model_id="random_forest"), "multilabel")
        self.assertEqual(route_of(task_type="single", model_id="cnn_wavelet"), "cnn")
        self.assertEqual(route_of(task_type="single", model_id="random_forest"), "single_label")
        plan = TrainingPlan(dataset_version_id="v1", model_id="cnn_wavelet")
        self.assertEqual(plan.route, "cnn")

    def test_unknown_literals_are_rejected_before_queueing(self) -> None:
        for field, value in (
            ("task_type", "clustering"),
            ("preprocessing", "magic"),
            ("split_strategy", "leave_one_out"),
        ):
            with self.subTest(field=field), self.assertRaises(ValidationError):
                TrainingPlan(dataset_version_id="v1", **{field: value})

    def test_split_strategy_must_match_the_task(self) -> None:
        multilabel = TrainingPlan(dataset_version_id="v1", task_type="multilabel", split_strategy="random_grouped")
        with self.assertRaises(TrainingPlanError):
            require_consistent(multilabel)
        single = TrainingPlan(dataset_version_id="v1", split_strategy="file_disjoint")
        with self.assertRaises(TrainingPlanError):
            require_consistent(single)
        require_consistent(TrainingPlan(dataset_version_id="v1", task_type="multilabel", split_strategy="file_disjoint"))

    def test_job_request_keeps_the_stored_config_keys(self) -> None:
        keys = set(JobRequest(dataset_version_id="v1").model_dump())
        self.assertLessEqual(
            {
                "dataset_version_id",
                "class_filter",
                "group_filter",
                "metadata_filter",
                "model_id",
                "feature_mode",
                "feature_groups",
                "channels",
                "epochs",
                "sample_limit",
                "batch_size",
                "seed",
                "preprocessing",
                "split_strategy",
                "task_type",
                "multi_model",
                "tune_thresholds",
                "parameters",
                "name",
                "workflow_id",
            },
            keys,
        )
        self.assertEqual(JobRequest(dataset_version_id="v1").schema_version, 1)

    def test_validation_reports_the_offending_field(self) -> None:
        data = write_package(Path(tempfile.mkdtemp()))
        with self.assertRaises(DomainError) as context:
            validate_feature_request(
                {
                    "dataset_version_id": "v1",
                    "dataset_manifest": data,
                    "split_strategy": "leave_one_out",
                }
            )
        self.assertEqual(context.exception.status_code, 422)
        self.assertEqual(context.exception.code, "PLAN_INVALID")
        self.assertEqual(context.exception.field, "split_strategy")

    def test_validation_rejects_cnn_for_multilabel(self) -> None:
        data = write_package(Path(tempfile.mkdtemp()))
        with self.assertRaises(DomainError) as context:
            validate_feature_request(
                {
                    "dataset_version_id": "v1",
                    "dataset_manifest": data,
                    "task_type": "multilabel",
                    "model_id": "cnn_wavelet",
                    "feature_mode": "compound",
                }
            )
        self.assertEqual(context.exception.code, "PLAN_INCONSISTENT")


class CapabilityTests(unittest.TestCase):
    def test_grouped_split_needs_two_source_files(self) -> None:
        _, single = describe(Path(tempfile.mkdtemp()), files=1)
        self.assertFalse(find(single["split_strategies"], "random_grouped")["available"])
        self.assertIn("两个", find(single["split_strategies"], "random_grouped")["reason"])

        _, multiple = describe(Path(tempfile.mkdtemp()), files=2)
        self.assertTrue(find(multiple["split_strategies"], "random_grouped")["available"])

    def test_multilabel_needs_a_fault_label(self) -> None:
        _, healthy = describe(Path(tempfile.mkdtemp()), labels=("normal",))
        self.assertFalse(find(healthy["task_types"], "multilabel")["available"])
        self.assertFalse(find(healthy["trainers"], "multilabel")["available"])
        self.assertIn("故障标签", find(healthy["task_types"], "multilabel")["reason"])

        _, faulty = describe(Path(tempfile.mkdtemp()), labels=("normal", "teeth_break"))
        self.assertTrue(find(faulty["task_types"], "multilabel")["available"])

    def test_defaults_skip_unavailable_feature_modes(self) -> None:
        _, generic = describe(Path(tempfile.mkdtemp()))
        self.assertNotIn("compact", {item["id"] for item in generic["feature_modes"]})
        self.assertEqual(generic["defaults"]["single"]["feature_mode"], "rich")
        self.assertEqual(generic["defaults"]["multilabel"]["feature_mode"], "compound")

        _, a6 = describe(Path(tempfile.mkdtemp()), a6=True)
        self.assertNotIn("compact", {item["id"] for item in a6["feature_modes"]})
        self.assertEqual(a6["defaults"]["single"]["feature_mode"], "rich")

    def test_models_report_their_training_route(self) -> None:
        _, data = describe(Path(tempfile.mkdtemp()))
        self.assertEqual(find(data["models"], "cnn_wavelet")["trainer"], "cnn")
        self.assertEqual(find(data["models"], "random_forest")["trainer"], "single_label")
        self.assertEqual([model["id"] for model in data["multilabel_models"]], ["random_forest", "extra_trees", "svm", "auto"])

    def test_spec_and_summary_describe_the_dataset(self) -> None:
        _, data = describe(Path(tempfile.mkdtemp()), files=2)
        self.assertEqual(data["spec"]["channel_count"], 8)
        self.assertEqual(data["spec"]["window"], WINDOW)
        self.assertEqual(data["summary"]["file_count"], 2)
        self.assertEqual(data["summary"]["group_count"], 2)
        self.assertEqual(sorted(data["summary"]["classes"]), ["normal", "teeth_break"])


class CapabilityServiceTests(unittest.TestCase):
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

    def add_version(self, data: dict, source: Path) -> DatasetVersion:
        version = DatasetVersion(
            id="version-1",
            dataset_id="demo",
            version="v1",
            name="Demo",
            source_uri=source.as_uri(),
            source_type="browser_upload",
            manifest=data,
            status="validated",
            owner_id=self.user.id,
        )
        self.db.add(version)
        self.db.commit()
        return version

    def test_capabilities_include_the_version_id(self) -> None:
        root = Path(tempfile.mkdtemp())
        data = write_package(root)
        self.add_version(data, root)
        result = capabilities_for(self.db, "version-1")
        self.assertEqual(result["dataset_version_id"], "version-1")
        self.assertEqual(result["spec"]["sample_rate_hz"], SAMPLE_RATE)

    def test_unknown_version_is_a_domain_error(self) -> None:
        with self.assertRaises(DomainError) as context:
            capabilities_for(self.db, "missing")
        self.assertEqual(context.exception.status_code, 404)
        self.assertEqual(context.exception.code, "DATASET_NOT_FOUND")

    def test_dataset_without_sample_rate_is_rejected_with_a_code(self) -> None:
        root = Path(tempfile.mkdtemp())
        data = write_package(root)
        data["overview"].pop("sampling_rate")
        self.add_version(data, root)
        with self.assertRaises(DomainError) as context:
            capabilities_for(self.db, "version-1")
        self.assertEqual(context.exception.code, "DATASET_SPEC_INCOMPLETE")


class RequestValidationMessageTests(unittest.TestCase):
    def test_literal_error_names_the_field_in_chinese(self) -> None:
        error = RequestValidationError(
            [{"type": "literal_error", "loc": ("body", "split_strategy"), "msg": "Input should be ...", "input": "x"}]
        )
        message, field = message_for_validation(error)
        self.assertEqual(field, "split_strategy")
        self.assertIn("切分策略", message)

    def test_missing_field_says_it_is_required(self) -> None:
        error = RequestValidationError(
            [{"type": "missing", "loc": ("body", "epochs"), "msg": "Field required", "input": {}}]
        )
        message, field = message_for_validation(error)
        self.assertEqual(field, "epochs")
        self.assertIn("必填", message)

    def test_known_field_prefers_its_message(self) -> None:
        error = RequestValidationError(
            [{"type": "missing", "loc": ("body", "dataset_version_id"), "msg": "Field required", "input": {}}]
        )
        self.assertEqual(message_for_validation(error)[0], "请选择数据集版本")


if __name__ == "__main__":
    unittest.main()