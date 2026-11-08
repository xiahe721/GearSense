#!/usr/bin/env python3
"""Run the MCC5 compound-fault route on a normalized real dataset.

The dataset directory must contain ``manifest.json`` and the normalized
``segments.csv`` + ``signals/`` layout produced for the 240-file MCC5-THU
benchmark.  The script only orchestrates shared application code; it does not
download data and it is never imported by the web application.

Example::

    A6_DATA_ROOT=/path/to/data PYTHONPATH=platform/backend \
        python experiments/mcc5_real_evaluation.py \
        --normalized /path/to/normalized --mode auto \
        --output .../mcc5-real-auto-result.json
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "platform" / "backend"))

from app.ml.training import train_ml  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalized", type=Path, required=True, help="normalized dataset directory with manifest.json")
    parser.add_argument("--mode", choices=("auto", "random_forest", "extra_trees", "svm"), default="auto")
    parser.add_argument("--feature-mode", default="compound")
    parser.add_argument("--split", choices=("file_disjoint", "file_temporal"), default="file_disjoint")
    parser.add_argument("--window", type=int, default=None, help="override the window declared by the manifest")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--artifact", type=Path, default=None)
    args = parser.parse_args()

    manifest = json.loads((args.normalized / "manifest.json").read_text(encoding="utf-8"))
    if args.window:
        manifest["overview"]["window"] = args.window
    version = manifest.get("version", "v1")
    config = {
        "task_type": "multilabel",
        "dataset_id": manifest.get("dataset_id", "mcc5-real"),
        "dataset_version_id": f"{manifest.get('dataset_id', 'mcc5-real')}-{version}",
        "dataset_path": args.normalized.resolve().as_uri(),
        "dataset_name": manifest.get("name", args.normalized.name),
        "dataset_manifest": manifest,
        "feature_mode": args.feature_mode,
        "feature_groups": [],
        "channels": [],
        "split_strategy": args.split,
        "multi_model": args.mode,
        "tune_thresholds": True,
        "seed": args.seed,
        "preprocessing": "dataset_default",
    }
    output = args.output or (args.normalized / f"mcc5-real-{args.mode}-result.json")
    artifact = args.artifact or (args.normalized / f"mcc5-real-{args.mode}-artifact")
    started = time.time()

    def progress(value: int, stage: str) -> None:
        print(f"[{time.time() - started:6.1f}s] {value:3d}% {stage}", flush=True)

    result = train_ml(config, artifact, progress, threading.Event())
    output.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    metrics = result["metrics"]
    print(f"model={result['model']} channel_set={result['channel_set']} split={result['split']}")
    print(
        f"exact={metrics['exact_match']:.4f} macro_f1={metrics['macro_f1']:.4f} "
        f"micro_f1={metrics['micro_f1']:.4f} hamming={metrics['hamming_loss']:.4f} "
        f"validation_macro_f1={metrics['validation_macro_f1']:.4f}"
    )
    for item in metrics["per_label"]:
        print(
            f"  {item['name']}: F1={item['f1']:.3f} P={item['precision']:.3f} "
            f"R={item['recall']:.3f} threshold={item['threshold']} support={item['support']}"
        )
    print(f"artifact={result['artifact_uri']}\nresult={output}")


if __name__ == "__main__":
    main()
