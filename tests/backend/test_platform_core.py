import csv
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.services.jobs import recover_stale_jobs
from app.db.models import Job, User
from app.db.session import Base
from app.ml.training import dataset_for_config, preprocess_segment, split_rows
from app.security import hash_password, verify_password
from app.storage.filesystem import manifest
from app.storage.uri import path_from_uri


class PlatformCoreTests(unittest.TestCase):
    def make_dataset(self) -> Path:
        root = Path(tempfile.mkdtemp())
        (root / "signals").mkdir()
        np.save(root / "signals" / "sample.npy", np.zeros((4096, 8), dtype=np.float32))
        with (root / "segments.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["file", "subset", "cls", "cls_cn", "cond", "start", "length"])
            writer.writeheader()
            writer.writerow({"file": "sample", "subset": "custom", "cls": "ok", "cls_cn": "正常", "cond": "custom", "start": 0, "length": 2048})
        return root

    def test_manifest_contains_custom_dataset_overview(self):
        root = self.make_dataset()
        data = manifest(root, "custom", "v1", "Custom")
        self.assertEqual(data["validation"]["status"], "scanned")
        self.assertEqual(data["overview"]["segment_count"], 1)
        self.assertEqual(data["overview"]["classes"][0]["name"], "正常")
        self.assertIn("train", data["overview"]["classes"][0])
        self.assertIn("test", data["overview"]["classes"][0])

    @unittest.skipIf(sys.platform == "win32", "symlinks need extra privileges on Windows")
    def test_manifest_skips_files_that_vanish_during_the_walk(self):
        root = self.make_dataset()
        (root / "tmp_dead.csv").symlink_to(root / "does-not-exist.csv")
        data = manifest(root, "custom", "v1", "Custom")
        self.assertEqual(data["validation"]["status"], "scanned")
        self.assertNotIn("tmp_dead.csv", [item["relative_path"] for item in data["files"]])

    def test_training_resolves_custom_source_uri(self):
        root = self.make_dataset()
        definition, rows, signal_root = dataset_for_config({"dataset_id": "custom", "dataset_name": "Custom", "dataset_path": root.as_uri()})
        self.assertEqual(definition["name"], "Custom")
        self.assertEqual(len(rows), 1)
        self.assertEqual(signal_root, root)

    def test_windows_file_uri_keeps_the_drive_letter(self):
        # file:///C:/Users/xxx/dataset must not become "\\C:\\Users\\xxx\\dataset"
        resolved = path_from_uri("file:///C:/Users/xxx/dataset", windows=True)
        self.assertEqual(resolved.as_posix(), "C:/Users/xxx/dataset")
        self.assertFalse(str(resolved).startswith("\\"))
        self.assertFalse(str(resolved).startswith("/"))

    def test_windows_file_uri_decodes_escapes_and_accepts_localhost(self):
        self.assertEqual(path_from_uri("file:///C:/Users/xxx/my%20data", windows=True).as_posix(), "C:/Users/xxx/my data")
        self.assertEqual(path_from_uri("file://localhost/C:/Users/xxx/data", windows=True).as_posix(), "C:/Users/xxx/data")
        self.assertEqual(path_from_uri("file://C:/Users/xxx/data", windows=True).as_posix(), "C:/Users/xxx/data")

    def test_windows_unc_file_uri_keeps_the_server(self):
        self.assertEqual(path_from_uri("file://server/share/data", windows=True).as_posix(), "//server/share/data")

    def test_posix_file_uri_is_unchanged(self):
        self.assertEqual(path_from_uri("file:///home/ryan/my%20data", windows=False), Path("/home/ryan/my data"))
        self.assertEqual(path_from_uri("/home/ryan/data", windows=False), Path("/home/ryan/data"))

    def test_plain_paths_pass_through(self):
        self.assertEqual(str(path_from_uri("C:\\Users\\xxx\\dataset")), "C:\\Users\\xxx\\dataset")
        self.assertEqual(path_from_uri(Path("/srv/data")), Path("/srv/data"))

    def test_password_hash_round_trip(self):
        encoded = hash_password("correct horse battery staple")
        self.assertTrue(verify_password("correct horse battery staple", encoded))
        self.assertFalse(verify_password("wrong", encoded))

    def test_random_grouped_split_is_deterministic_and_file_disjoint(self):
        rows = [
            {"file": f"file-{group}", "start": str(index), "length": "8", "cls": "ok"}
            for group in range(4)
            for index in range(2)
        ]
        first = split_rows(rows, "random_grouped", seed=7)
        second = split_rows(rows, "random_grouped", seed=7)
        self.assertEqual(first, second)
        train_files = {row["file"] for row in first if row["split"] == "train"}
        test_files = {row["file"] for row in first if row["split"] == "test"}
        self.assertTrue(train_files)
        self.assertTrue(test_files)
        self.assertTrue(train_files.isdisjoint(test_files))

    def test_preprocessing_applies_channelwise_zscore(self):
        values = np.arange(32, dtype=np.float32).reshape(8, 4)
        normalized = preprocess_segment(values, "zscore")
        self.assertTrue(np.allclose(normalized.mean(axis=0), 0.0, atol=1e-6))
        self.assertTrue(np.allclose(normalized.std(axis=0), 1.0, atol=1e-6))

    def test_stale_jobs_are_requeued(self):
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        Session = sessionmaker(bind=engine)
        with Session() as db:
            user = User(id="stale-owner", username="stale-owner", password_hash="x", role="researcher")
            job = Job(id="stale-job", config={"name": "stale"}, status="running", stage="训练", owner_id=user.id)
            job.updated_at = datetime.now(timezone.utc) - timedelta(minutes=30)
            db.add_all([user, job])
            db.commit()
            with patch("app.services.jobs.enqueue") as enqueue:
                self.assertEqual(recover_stale_jobs(db), 1)
                enqueue.assert_called_once_with("stale-job")
            self.assertEqual(db.get(Job, "stale-job").status, "queued")


if __name__ == "__main__":
    unittest.main()
