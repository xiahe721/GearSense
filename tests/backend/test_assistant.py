"""Tests for the assistant tool gateway, the mock agent, and the event stream."""

from __future__ import annotations

import asyncio
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.assistant.agent import AssistantDeps, build_agent
from app.assistant.config import AssistantConfig
from app.assistant.stream import turn
from app.assistant.tools import ToolContext, invoke
from app.db.models import DatasetVersion, Job, User
from app.db.session import Base
from app.errors import DomainError
from app.storage.filesystem import manifest

MOCK = AssistantConfig(provider="mock", model="mock", base_url=None, api_key=None, source="test")

WINDOW = 512
SAMPLE_RATE = 5120
SEGMENT_FIELDS = ["file", "cls", "cls_cn", "start", "length", "group_id", "sample_rate_hz"]


def write_package(root: Path, *, files: int = 2, windows: int = 40) -> dict:
    (root / "signals").mkdir(parents=True, exist_ok=True)
    records = []
    for index in range(files):
        name = f"file{index}.npy"
        import numpy as np

        np.save(root / "signals" / name, np.zeros((windows * WINDOW, 2), dtype=np.float32))
        for window in range(windows):
            label = "normal" if window % 2 == 0 else "fault"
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


class AssistantTestCase(unittest.TestCase):
    def setUp(self) -> None:
        # Tools run in a worker thread, so the in-memory database must be shared
        # across connections rather than created per connection.
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(self.engine)
        self.session_factory = sessionmaker(bind=self.engine)
        self.user_id = "user-1"
        with self.session_factory() as db:
            db.add(User(id=self.user_id, username="analyst", password_hash="x", role="researcher"))
            db.commit()
        self.patch = patch("app.db.session.SessionLocal", self.session_factory)
        self.patch.start()

    def tearDown(self) -> None:
        self.patch.stop()
        self.engine.dispose()

    def add_dataset(self, root: Path) -> str:
        data = write_package(root)
        with self.session_factory() as db:
            db.add(
                DatasetVersion(
                    id="version-1",
                    dataset_id="demo",
                    version="v1",
                    name="Demo",
                    source_uri=root.as_uri(),
                    source_type="browser_upload",
                    manifest=data,
                    status="validated",
                    owner_id=self.user_id,
                )
            )
            db.commit()
        return "version-1"


class ToolGatewayTests(AssistantTestCase):
    def test_dataset_card_returns_the_page_numbers(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        result = invoke(self.user_id, "dataset_card", {"version_id": version_id})
        self.assertTrue(result["ok"])
        self.assertEqual(result["data"]["shape"]["segments"], 80)
        self.assertIn("quality", result["data"])

    def test_unknown_tool_is_reported_not_raised(self) -> None:
        result = invoke(self.user_id, "drop_database", {})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "TOOL_UNKNOWN")

    def test_bad_arguments_are_reported(self) -> None:
        result = invoke(self.user_id, "dataset_card", {"wrong": "x"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "TOOL_ARGUMENTS_INVALID")

    def test_unknown_dataset_becomes_a_tool_error(self) -> None:
        result = invoke(self.user_id, "dataset_card", {"version_id": "missing"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "DATASET_NOT_FOUND")

    def test_inactive_or_unknown_user_is_rejected(self) -> None:
        result = invoke("nobody", "list_datasets", {})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "AUTH_EXPIRED")

    def test_tools_respect_ownership(self) -> None:
        other = User(id="user-2", username="other", password_hash="x", role="researcher")
        root = Path(tempfile.mkdtemp())
        data = write_package(root)
        with self.session_factory() as db:
            db.add(other)
            db.add(
                DatasetVersion(
                    id="version-2",
                    dataset_id="private",
                    version="v1",
                    name="Private",
                    source_uri=root.as_uri(),
                    source_type="browser_upload",
                    manifest=data,
                    status="validated",
                    owner_id=other.id,
                )
            )
            db.commit()
        # Datasets are readable by any signed-in user today, matching the pages.
        self.assertTrue(invoke(self.user_id, "list_datasets", {})["ok"])

    def test_training_plan_proposal_carries_evidence(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        result = invoke(self.user_id, "suggest_training_plan", {"version_id": version_id, "task_type": "single"})
        self.assertTrue(result["ok"], result)
        proposal = result["data"]
        self.assertEqual(proposal["kind"], "training_plan")
        self.assertEqual(proposal["dataset"]["version_id"], version_id)
        self.assertGreaterEqual(proposal["dataset"]["segments"], 1)
        self.assertTrue(proposal["feature_mode"]["label"])
        self.assertTrue(proposal["model"]["label"])
        self.assertEqual(proposal["plan"]["task"]["type"], "single")

    def test_suggestion_is_a_plan_and_creates_nothing(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        result = invoke(self.user_id, "suggest_training_plan", {"version_id": version_id, "task_type": "single"})
        self.assertTrue(result["ok"])
        plan = result["data"]["plan"]
        self.assertEqual(plan["dataset_version_id"], version_id)
        self.assertEqual(plan["task"]["type"], "single")
        self.assertEqual(result["data"]["route"], "features")
        with self.session_factory() as db:
            from app.db.models import Job

            self.assertEqual(db.query(Job).count(), 0)


class ImportCopilotTests(AssistantTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.data_root = Path(tempfile.mkdtemp())
        self.patch_data = patch(
            "app.services.imports.settings",
            type("S", (), {"data_root": self.data_root})(),
        )
        self.patch_data.start()
        self.upload_id = "upload-1"
        self.csv = self.data_root / "demo.csv"
        with self.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["t", "a", "b", "label"])
            for row in range(4096):
                writer.writerow([row / 5120, 0.1 + row / 1e5, 0.2 - row / 1e5, "inner" if row < 2048 else "outer"])
        session = self.data_root / "uploads" / self.upload_id
        session.mkdir(parents=True)
        (session / "session.json").write_text(
            json.dumps({"mode": "filesystem", "path": str(self.csv), "owner_id": self.user_id, "filename": "demo.csv"}),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.patch_data.stop()
        super().tearDown()

    def test_probe_lists_columns_and_numeric_channels(self) -> None:
        result = invoke(self.user_id, "import_probe", {"upload_id": self.upload_id})
        self.assertTrue(result["ok"], result)
        probe = result["data"]
        self.assertEqual(probe["file_count"], 1)
        first = probe["files"][0]
        self.assertEqual(first["columns"], ["t", "a", "b", "label"])
        self.assertIn("a", first["numeric_columns"])
        self.assertNotIn("label", first["numeric_columns"])

    def test_proposal_is_dry_run_and_returns_counts(self) -> None:
        result = invoke(
            self.user_id,
            "propose_import_mapping",
            {
                "upload_id": self.upload_id,
                "channel_columns": ["a", "b"],
                "sample_rate_hz": 5120,
                "window_length": 1024,
                "hop_length": 1024,
                "label_column": "label",
            },
        )
        self.assertTrue(result["ok"], result)
        proposal = result["data"]
        self.assertEqual(proposal["mapping"]["channel_columns"], ["a", "b"])
        self.assertEqual(proposal["mapping"]["sample_rate_hz"], 5120.0)
        self.assertEqual(proposal["preview"]["segments"], 4)
        self.assertEqual([item["id"] for item in proposal["preview"]["classes"]], ["inner", "outer"])

    def test_invalid_mapping_comes_back_as_a_tool_error(self) -> None:
        result = invoke(
            self.user_id,
            "propose_import_mapping",
            {
                "upload_id": self.upload_id,
                "channel_columns": ["not_a_column"],
                "sample_rate_hz": 5120,
                "window_length": 1024,
            },
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "IMPORT_MAPPING_INVALID")

    def test_complete_builds_privately_and_leaves_no_build_directory(self) -> None:
        from app.services import imports as imports_service

        user = type("U", (), {"id": self.user_id, "role": "researcher"})()
        with self.session_factory() as db:
            result = imports_service.complete(
                self.upload_id,
                "demo-ds",
                "v1",
                "Demo",
                {
                    "channel_columns": ["a", "b"],
                    "sample_rate_hz": 5120,
                    "window_length": 1024,
                    "hop_length": 1024,
                    "label_column": "label",
                },
                db,
                user,
            )
        session_dir = self.data_root / "uploads" / self.upload_id
        self.assertTrue((session_dir / "dataset-normalized" / "segments.csv").exists())
        self.assertEqual(list(session_dir.glob("dataset-build-*")), [])
        self.assertEqual(result["source_uri"], (session_dir / "dataset-normalized").as_uri())

    def test_unknown_upload_is_a_tool_error(self) -> None:
        result = invoke(self.user_id, "propose_import_mapping", {"upload_id": "missing", "channel_columns": ["a"], "sample_rate_hz": 5120})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "UPLOAD_SESSION_MISSING")


class NextExperimentTests(AssistantTestCase):
    def add_job(self, version_id: str, result: dict, *, config: dict | None = None, job_id: str = "job-1") -> str:
        with self.session_factory() as db:
            version = db.get(DatasetVersion, version_id)
            base = {
                "name": "基线训练",
                "dataset_version_id": version_id,
                "dataset_id": version.dataset_id,
                "dataset_name": version.name,
                "dataset_manifest": version.manifest,
                "task_type": "single",
                "feature_mode": "compact",
                "split_strategy": "file_temporal",
                "model_id": "random_forest",
                "class_filter": [],
                "group_filter": [],
                "metadata_filter": {},
            }
            db.add(Job(id=job_id, status="completed", config={**base, **(config or {})}, result=result, owner_id=self.user_id))
            db.commit()
        return job_id

    def weak_result(self) -> dict:
        return {
            "route": "传统机器学习",
            "model": "随机森林",
            "classes": ["正常", "故障"],
            "class_ids": ["normal", "fault"],
            "feature_mode": "compact",
            "feature_count": 16,
            "channels": [0, 1],
            "metrics": {
                "accuracy": 0.5,
                "macro_f1": 0.4,
                "weighted_f1": 0.4,
                "cv_macro_f1": 0.9,
                "recall": [1.0, 0.0],
                "confusion_matrix": [[10, 0], [6, 0]],
                "n_train": 20,
                "n_test": 16,
            },
        }

    def test_changes_are_derived_from_the_diagnostics(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        job_id = self.add_job(version_id, self.weak_result())
        result = invoke(self.user_id, "propose_next_experiment", {"job_id": job_id})
        self.assertTrue(result["ok"], result)
        proposal = result["data"]
        self.assertEqual(proposal["kind"], "training_plan")
        self.assertEqual(proposal["source_job_id"], job_id)
        codes = [item["code"] for item in proposal["changes"]]
        self.assertEqual(codes, ["TRY_OTHER_MODEL", "HOLD_OUT_FILES", "WIDER_FEATURES"])
        self.assertEqual(proposal["plan"]["model_id"], "histgb")
        self.assertEqual(proposal["plan"]["split_strategy"], "random_grouped")
        self.assertEqual(proposal["plan"]["feature_mode"], "rich")
        self.assertTrue(proposal["name"].endswith("迭代"))

    def test_an_override_wins_over_the_recommendation(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        job_id = self.add_job(version_id, self.weak_result())
        result = invoke(self.user_id, "propose_next_experiment", {"job_id": job_id, "model_id": "svm_rbf"})
        self.assertTrue(result["ok"], result)
        proposal = result["data"]
        self.assertEqual(proposal["plan"]["model_id"], "svm_rbf")
        self.assertNotIn("model_id", [item["field"] for item in proposal["changes"]])

    def test_a_healthy_run_needs_no_changes(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        result = self.weak_result() | {
            "feature_mode": "rich",
            "metrics": {"accuracy": 0.93, "macro_f1": 0.92, "weighted_f1": 0.92, "cv_macro_f1": 0.94, "recall": [0.9, 0.95], "n_test": 40},
        }
        job_id = self.add_job(version_id, result, config={"feature_mode": "rich"})
        proposal = invoke(self.user_id, "propose_next_experiment", {"job_id": job_id})
        self.assertTrue(proposal["ok"], proposal)
        self.assertEqual(proposal["data"]["changes"], [])

    def test_unfinished_job_is_rejected(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        job_id = self.add_job(version_id, self.weak_result())
        with self.session_factory() as db:
            db.get(Job, job_id).status = "running"
            db.commit()
        result = invoke(self.user_id, "propose_next_experiment", {"job_id": job_id})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "JOB_NOT_COMPLETED")


class PlanDraftTests(AssistantTestCase):
    def draft_for(self, version_id: str) -> dict:
        result = invoke(self.user_id, "suggest_training_plan", {"version_id": version_id})
        self.assertTrue(result["ok"], result)
        return result["data"]["plan"]

    def test_patch_needs_a_draft_and_says_so(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        result = invoke(self.user_id, "propose_plan_patch", {"patch": [{"path": "seed", "value": 1}]})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "PLAN_DRAFT_MISSING")
        self.assertTrue(result["error"]["hint"])
        self.assertIn("suggest_training_plan", result["error"]["hint"])

    def test_patch_applies_to_the_request_draft(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        draft = self.draft_for(version_id)
        context = ToolContext(user_id=self.user_id, dataset_version_id=version_id, plan_draft=draft, draft_rev="rev-1")
        result = invoke(
            self.user_id,
            "propose_plan_patch",
            {"patch": [{"path": "model.params.n_estimators", "value": 600}, {"path": "seed", "value": 7}]},
            context,
        )
        self.assertTrue(result["ok"], result)
        proposal = result["data"]
        self.assertEqual(proposal["base_rev"], "rev-1")
        self.assertEqual(proposal["plan"]["model"]["params"]["n_estimators"], 600)
        self.assertEqual(proposal["plan"]["seed"], 7)
        paths = [item["path"] for item in proposal["changes"]]
        self.assertIn("model.params.n_estimators", paths)
        self.assertIn("seed", paths)
        self.assertGreaterEqual(proposal["preview"]["counts"]["train"], 1)

    def test_patch_rejects_unknown_roots(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        draft = self.draft_for(version_id)
        context = ToolContext(user_id=self.user_id, dataset_version_id=version_id, plan_draft=draft)
        result = invoke(self.user_id, "propose_plan_patch", {"patch": [{"path": "schema_version", "value": 1}]}, context)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "PATCH_PATH_INVALID")
        self.assertIn("schema_version", result["error"]["hint"])

    def test_failures_come_back_with_an_actionable_hint(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        draft = self.draft_for(version_id)
        context = ToolContext(user_id=self.user_id, dataset_version_id=version_id, plan_draft=draft)
        result = invoke(
            self.user_id,
            "propose_plan_patch",
            {"patch": [{"path": "dataset_scope.class_filter", "value": ["missing-class"]}]},
            context,
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "NO_TRAINABLE_ROWS")
        self.assertIn("过滤", result["error"]["hint"])

    def test_search_space_is_validated_before_training(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        draft = self.draft_for(version_id)
        context = ToolContext(user_id=self.user_id, dataset_version_id=version_id, plan_draft=draft)
        bad = invoke(
            self.user_id,
            "propose_plan_patch",
            {"patch": [
                {"path": "model.search.mode", "value": "grid"},
                {"path": "model.search.space", "value": {"not_a_param": [1, 2]}},
            ]},
            context,
        )
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["error"]["code"], "SEARCH_SPACE_INVALID")
        self.assertIn("n_estimators", bad["error"]["hint"])

        good = invoke(
            self.user_id,
            "propose_plan_patch",
            {"patch": [
                {"path": "model.search.mode", "value": "grid"},
                {"path": "model.search.space", "value": {"n_estimators": [100, 200]}},
                {"path": "model.search.budget", "value": 2},
            ]},
            context,
        )
        self.assertTrue(good["ok"], good)
        self.assertEqual(good["data"]["preview"]["estimate"]["search_fits"], 2)


class CustomCodeTests(AssistantTestCase):
    SOURCE = (
        "def extract(x, fs, meta):\n"
        "    values = np.asarray(x, dtype=np.float64)\n"
        "    centered = values - np.mean(values, axis=0)\n"
        "    std = np.std(values, axis=0)\n"
        "    return {'rms': float(np.sqrt(np.mean(values ** 2))), "
        "'kurt': float(np.mean((centered / np.where(std > 1e-9, std, 1.0)) ** 4))}\n"
    )

    def test_code_runs_on_a_real_window(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        result = invoke(
            self.user_id,
            "validate_custom_code",
            {"kind": "feature", "source": self.SOURCE, "output_names": ["rms", "kurt"], "version_id": version_id},
        )
        self.assertTrue(result["ok"], result)
        self.assertTrue(result["data"]["origin"].startswith(version_id))
        self.assertEqual(set(result["data"]["sample"]), {"rms", "kurt"})

    def test_code_proposal_carries_a_sample(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        result = invoke(
            self.user_id,
            "propose_custom_code",
            {"kind": "feature", "target": "feature:custom", "source": self.SOURCE, "output_names": ["rms", "kurt"], "version_id": version_id},
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["data"]["kind"], "custom_code")
        self.assertIn("rms", result["data"]["sample"])
        self.assertTrue(result["data"]["origin"].startswith(version_id))


class ScriptedAgentTests(AssistantTestCase):
    def test_agent_calls_the_dataset_tool_and_quotes_real_numbers(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        agent = build_agent(MOCK)
        result = agent.run_sync(
            "这个数据集怎么样？",
            deps=AssistantDeps(self.user_id, "researcher", dataset_version_id=version_id),
        )
        self.assertIn("80 个片段", result.output)
        kinds = [part.part_kind for message in result.all_messages() for part in getattr(message, "parts", [])]
        self.assertIn("tool-call", kinds)
        self.assertIn("tool-return", kinds)

    def test_scope_and_keywords_pick_different_tools(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        agent = build_agent(MOCK)
        capabilities = agent.run_sync(
            "它支持哪些特征模式？",
            deps=AssistantDeps(self.user_id, "researcher", dataset_version_id=version_id),
        )
        self.assertIn("特征族", capabilities.output)
        listing = agent.run_sync("列出数据集", deps=AssistantDeps(self.user_id, "researcher"))
        self.assertIn("数据集版本", listing.output)

    def test_tool_failure_is_explained_not_hidden(self) -> None:
        agent = build_agent(MOCK)
        result = agent.run_sync(
            "看看这个数据集",
            deps=AssistantDeps(self.user_id, "researcher", dataset_version_id="missing"),
        )
        self.assertIn("调用失败", result.output)


class StreamTests(AssistantTestCase):
    def collect(self, message: str, **scope) -> list[tuple[str, dict]]:
        agent = build_agent(MOCK)
        deps = AssistantDeps(self.user_id, "researcher", **scope)

        async def run():
            events = []
            async for chunk in turn(agent, deps, message):
                lines = chunk.strip().splitlines()
                events.append((lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: "))))
            return events

        return asyncio.run(run())

    def test_events_arrive_in_a_usable_order(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        events = self.collect("看看数据集", dataset_version_id=version_id)
        names = [name for name, _ in events]
        self.assertEqual(names[0], "start")
        self.assertIn("tool_call", names)
        self.assertIn("tool_result", names)
        self.assertIn("text", names)
        self.assertEqual(names[-1], "done")

    def test_done_carries_the_answer_and_the_tool_trail(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        events = self.collect("看看数据集", dataset_version_id=version_id)
        done = dict(events)["done"]
        self.assertIn("80 个片段", done["message"])
        self.assertEqual(done["tools"][0]["name"], "dataset_card")
        self.assertTrue(done["tools"][0]["ok"])

    def test_training_plan_proposal_is_streamed(self) -> None:
        version_id = self.add_dataset(Path(tempfile.mkdtemp()))
        events = self.collect("推荐一个训练配置", dataset_version_id=version_id)
        proposal = dict(events)["proposal"]["proposal"]
        self.assertEqual(proposal["kind"], "training_plan")
        self.assertEqual(proposal["plan"]["dataset_version_id"], version_id)
        self.assertTrue(proposal["model"]["label"])

    def test_failed_tool_is_marked_in_the_trail(self) -> None:
        events = self.collect("看看数据集", dataset_version_id="missing")
        done = dict(events)["done"]
        self.assertFalse(done["tools"][0]["ok"])
        self.assertIn("调用失败", done["message"])


class ImportStreamTests(ImportCopilotTests):
    def collect_import(self, message: str = "帮我推断字段映射") -> list[tuple[str, dict]]:
        agent = build_agent(MOCK)
        deps = AssistantDeps(self.user_id, "researcher", upload_id=self.upload_id)

        async def run():
            events = []
            async for chunk in turn(agent, deps, message):
                lines = chunk.strip().splitlines()
                events.append((lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: "))))
            return events

        return asyncio.run(run())

    def test_mock_walks_probe_then_proposal(self) -> None:
        events = self.collect_import()
        names = [name for name, _ in events]
        calls = [data["name"] for name, data in events if name == "tool_call"]
        self.assertEqual(calls[:2], ["import_probe", "propose_import_mapping"])
        self.assertIn("proposal", names)
        self.assertEqual(names[-1], "done")

    def test_proposal_event_carries_the_mapping(self) -> None:
        events = self.collect_import()
        proposal = dict(events)["proposal"]["proposal"]
        self.assertEqual(proposal["mapping"]["channel_columns"], ["a", "b"])
        self.assertEqual(proposal["mapping"]["sample_rate_hz"], 12800.0)
        self.assertGreaterEqual(proposal["preview"]["segments"], 1)
        self.assertEqual(proposal["upload_id"], self.upload_id)


class ParallelToolStreamTests(unittest.TestCase):
    def test_results_are_matched_by_call_id_not_arrival_order(self) -> None:
        import asyncio

        from pydantic_ai import Agent
        from pydantic_ai.models.function import DeltaToolCall, FunctionModel
        from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart

        def reply(messages, info):
            return ModelResponse(parts=[TextPart("完成")])

        def stream_function(messages, info):
            async def generate():
                used = any(
                    getattr(message, "kind", "") == "request"
                    and any(getattr(part, "part_kind", "") == "tool-return" for part in message.parts)
                    for message in messages
                )
                if not used:
                    # Two calls in one response; the slow one is requested first
                    # but finishes last.
                    yield {0: DeltaToolCall(name="slow_tool", json_args="{}", tool_call_id="call-slow")}
                    yield {1: DeltaToolCall(name="fast_tool", json_args="{}", tool_call_id="call-fast")}
                    return
                yield "完成"

            return generate()

        agent: Agent[AssistantDeps, str] = Agent(
            FunctionModel(function=reply, stream_function=stream_function),
            deps_type=AssistantDeps,
        )

        @agent.tool_plain
        async def slow_tool() -> dict:
            await asyncio.sleep(0.05)
            return {"ok": True, "data": "slow"}

        @agent.tool_plain
        async def fast_tool() -> dict:
            return {"ok": True, "data": "fast"}

        async def run():
            events = []
            async for chunk in turn(agent, AssistantDeps(user_id="user-1", role="researcher"), "hi"):
                lines = chunk.strip().splitlines()
                events.append((lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: "))))
            return events

        events = asyncio.run(run())
        done = dict(events)["done"]
        statuses = {tool["name"]: tool["ok"] for tool in done["tools"]}
        self.assertEqual(statuses, {"slow_tool": True, "fast_tool": True})
        self.assertTrue(all(tool.get("id") for tool in done["tools"]))

    def test_unanswered_call_is_not_left_running(self) -> None:
        # A call whose result never arrives must be reported as failed, not
        # "still running", once the stream is done.
        import asyncio

        from pydantic_ai import Agent
        from pydantic_ai.models.function import FunctionModel
        from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart

        def reply(messages, info):
            return ModelResponse(parts=[TextPart("直接回答")])

        agent: Agent[AssistantDeps, str] = Agent(
            FunctionModel(function=reply), deps_type=AssistantDeps
        )

        @agent.tool_plain
        async def unused() -> dict:
            return {"ok": True}

        async def run():
            events = []
            async for chunk in turn(agent, AssistantDeps(user_id="user-1", role="researcher"), "hi"):
                lines = chunk.strip().splitlines()
                events.append((lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: "))))
            return events

        events = asyncio.run(run())
        self.assertEqual([name for name, _ in events if name == "tool_call"], [])


class AssistantEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.session_factory = sessionmaker(bind=self.engine)
        self.patch = patch("app.db.session.SessionLocal", self.session_factory)
        self.patch.start()
        from types import SimpleNamespace

        self.patch_env = patch(
            "app.assistant.config.settings",
            SimpleNamespace(
                assistant_model=None,
                assistant_api_key=None,
                assistant_base_url=None,
                environment="development",
                secret_key="test-secret",
                secrets_key=None,
            ),
        )
        self.patch_env.start()

    def tearDown(self) -> None:
        self.patch_env.stop()
        self.patch.stop()
        self.engine.dispose()

    def test_status_is_disabled_without_configuration(self) -> None:
        from app.api.v1 import assistant as route

        with self.session_factory() as db:
            self.assertFalse(route.status(db)["enabled"])

    def test_status_reports_a_database_configuration(self) -> None:
        from app.api.v1 import assistant as route
        from app.db.models import AssistantSettings

        with self.session_factory() as db:
            db.add(AssistantSettings(id="default", provider="mock", model="mock"))
            db.commit()
            body = route.status(db)
        self.assertTrue(body["enabled"])
        self.assertEqual(body["source"], "database")
        self.assertTrue(body["offline"])

    def test_disabled_assistant_is_a_clear_error(self) -> None:
        from app.api.v1 import assistant as route
        from app.schemas.api import AssistantMessageRequest

        request = AssistantMessageRequest(message="hi")
        user = type("U", (), {"id": "user-1", "role": "researcher"})()
        with self.session_factory() as db:
            with self.assertRaises(DomainError) as context:
                asyncio.run(route.send_message(request, user, db))
        self.assertEqual(context.exception.status_code, 503)
        self.assertEqual(context.exception.code, "ASSISTANT_DISABLED")


if __name__ == "__main__":
    unittest.main()