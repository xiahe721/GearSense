#!/usr/bin/env python3
"""Reproduce the mcc5 project's "新增复合故障" report.

The report trains six fixed-condition models on 49 real measured files:
  * HUST 200 W bearing data, five bearing types, one vibration channel;
  * a 1200 rpm / 20 Nm mixed gear/bearing dataset, three vibration channels.

Key detail reproduced here: the report's ``raw`` / ``normalized`` features are
the 52-per-channel compound features computed on the raw or per-channel
z-scored window, not raw signal samples.  Training/validation/test windows are
separated blocks of the same source files.

Example::

    python experiments/new_compound_reproduction.py \
        --data-root /path/to/new_compound/raw --download
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "platform" / "backend"))
from app.ml.compound_features import extract as compound_extract  # noqa: E402
from app.ml.dataset_spec import ChannelSpec, DatasetSpec  # noqa: E402

REPORT = ROOT / "experiments" / "new_compound" / "reference_report.json"
SAMPLE_RATE = {"HUST": 51200.0, "Mixed": 16000.0}


def source_path(data_root: Path, profile_name: str, filename: str) -> Path:
    if profile_name.startswith("HUST"):
        return data_root / "HUST" / "200W" / filename
    folder, name = filename.split("/", 1)
    return data_root / "Mixed" / folder / name


def item_path(data_root: Path, item: dict) -> Path:
    if item["dataset"] == "HUST":
        return data_root / "HUST" / "200W" / item["filename"]
    return data_root / "Mixed" / item["source_folder"] / item["filename"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def verify_or_download(data_root: Path, report: dict, download: bool) -> None:
    items = report["downloads"]
    missing = [
        item for item in items
        if not item_path(data_root, item).exists()
        or item_path(data_root, item).stat().st_size != item["size"]
        or sha256(item_path(data_root, item)) != item["verified_sha256"]
    ]
    if not missing:
        print(f"verified {len(items)} source files", flush=True)
        return
    if not download:
        raise SystemExit(f"{len(missing)} source files are missing or corrupt; rerun with --download")
    print(f"downloading {len(missing)} of {len(items)} files", flush=True)
    url_by_name = {item["filename"]: item["content_details"]["download_url"] for item in items}

    def fetch(item: dict) -> tuple[str, str]:
        path = item_path(data_root, item)
        path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(4):
            subprocess.run(
                ["curl", "-sL", "--fail", "--retry", "2", "--max-time", "240",
                 url_by_name[item["filename"]], "-o", str(path)],
                check=False,
            )
            if path.exists() and path.stat().st_size == item["size"] and sha256(path) == item["verified_sha256"]:
                return item["filename"], "ok"
        return item["filename"], "FAILED"

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(fetch, missing))
    failed = [name for name, status in results if status == "FAILED"]
    if failed:
        raise SystemExit(f"failed to download: {failed}")
    print("download complete", flush=True)


def load_source(data_root: Path, profile_name: str, item: dict) -> np.ndarray:
    if profile_name.startswith("HUST"):
        return np.asarray(loadmat(source_path(data_root, profile_name, item["filename"]))["data"], dtype=np.float64).reshape(-1, 1)
    path = source_path(data_root, profile_name, item["filename"])
    matrix = np.loadtxt(path, delimiter=";", skiprows=1, usecols=(1, 2, 3), dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != 3:
        raise ValueError(f"{filename}: expected 3 vibration columns, got {matrix.shape}")
    return matrix


def state_index(labels, label_order, combinations) -> int:
    bits = [1 if label in labels else 0 for label in label_order]
    try:
        return combinations.index(bits)
    except ValueError as exc:
        raise ValueError(f"label set {labels} -> {bits} is not a known state") from exc


def split_bounds(profile: dict, samples: int) -> dict[str, tuple[int, int]]:
    blocks = profile["split_blocks"]
    if blocks["unit"] == "seconds":
        rate = SAMPLE_RATE["Mixed"]
        return {key: (int(blocks[key][0] * rate), int(blocks[key][1] * rate)) for key in ("train", "validation", "test")}
    return {key: (int(blocks[key][0] * samples), int(blocks[key][1] * samples)) for key in ("train", "validation", "test")}


def windows_for(data_root: Path, profile: dict, window: int, features: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    label_order = profile["labels"]
    combinations = [list(item) for item in profile["known_combinations"]]
    output: dict[str, list[np.ndarray]] = {"train": [], "validation": [], "test": []}
    states: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
    rate = SAMPLE_RATE["HUST"] if profile["profile"].startswith("HUST") else SAMPLE_RATE["Mixed"]
    for item in profile["source_files"]:
        signal = load_source(data_root, profile["profile"], item)
        spec = DatasetSpec(
            sample_rate_hz=rate,
            channels=tuple(ChannelSpec(index=index, name=f"ch{index}", role="vibration") for index in range(signal.shape[1])),
            window=window,
            band_limit_hz=rate / 2,
        )
        state = state_index(item["labels"], label_order, combinations)
        for split_name, (start, end) in split_bounds(profile, len(signal)).items():
            usable = ((end - start) // window) * window
            for offset in range(0, usable, window):
                segment = signal[start + offset : start + offset + window]
                if features == "normalized":
                    mean = segment.mean(axis=0, keepdims=True)
                    std = segment.std(axis=0, keepdims=True)
                    segment = (segment - mean) / np.where(std > 1e-12, std, 1.0)
                output[split_name].append(compound_extract(segment, spec))
                states[split_name].append(state)
    return {
        key: (np.asarray(output[key], dtype=np.float32), np.asarray(states[key], dtype=int))
        for key in output
    }


def make_joint(kind: str, trees: int):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=trees, max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=-1)
    if kind == "extra":
        return ExtraTreesClassifier(n_estimators=trees, max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=-1)
    if kind == "svm":
        return make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True, class_weight="balanced", random_state=42))
    raise ValueError(f"unknown joint model: {kind}")


def aligned_probabilities(model, features: np.ndarray, states: int) -> np.ndarray:
    probabilities = model.predict_proba(features)
    aligned = np.zeros((len(features), states))
    for column, label in enumerate(model.classes_):
        aligned[:, int(label)] = probabilities[:, column]
    return aligned


def evaluate(profile: dict, truth: np.ndarray, prediction_bits: np.ndarray) -> dict:
    combinations = np.asarray(profile["known_combinations"], dtype=int)
    true_bits = combinations[truth]
    equal = np.all(true_bits == prediction_bits, axis=1)
    compound = true_bits.sum(axis=1) >= 2
    state_exact = []
    for state in range(len(combinations)):
        mask = truth == state
        state_exact.append(float(equal[mask].mean()) if mask.any() else None)
    return {
        "windows": int(len(truth)),
        "compound_windows": int(compound.sum()),
        "exact_match": float(equal.mean()),
        "compound_exact_match": float(equal[compound].mean()) if compound.any() else None,
        "macro_f1": float(f1_score(true_bits, prediction_bits, average="macro", zero_division=0)),
        "state_exact": state_exact,
    }


def reproduce_profile(data_root: Path, profile: dict, trees: int) -> dict:
    selection = profile["selection"]
    window = int(selection["window"])
    features = selection["features"]
    kind = selection["model"]
    started = time.time()
    print(f"\n=== {profile['profile']}: {window} / {features} / {kind} ===", flush=True)
    data = windows_for(data_root, profile, window, features)
    X_train, y_train = data["train"]
    X_validation, y_validation = data["validation"]
    X_test, y_test = data["test"]
    state_count = len(profile["known_combinations"])
    print("windows", {key: len(value[0]) for key, value in data.items()}, flush=True)

    kinds = ["rf", "extra", "svm"] if kind == "fusion" else [kind]
    models = [make_joint(name, trees) for name in kinds]
    for model in models:
        model.fit(X_train, y_train)
    validation_probabilities = np.mean(
        [aligned_probabilities(model, X_validation, state_count) for model in models], axis=0
    )
    validation_prediction = validation_probabilities.argmax(axis=1)
    validation_balanced = float(np.mean([
        np.mean(validation_prediction[y_validation == state] == state)
        for state in range(state_count) if np.any(y_validation == state)
    ]))
    test_probabilities = np.mean(
        [aligned_probabilities(model, X_test, state_count) for model in models], axis=0
    )
    test_states = test_probabilities.argmax(axis=1)
    test_bits = np.asarray([profile["known_combinations"][state] for state in test_states], dtype=int)
    optimized = evaluate(profile, y_test, test_bits)

    train_bits = np.asarray([profile["known_combinations"][state] for state in y_train], dtype=int)
    baseline = MultiOutputClassifier(
        RandomForestClassifier(n_estimators=trees, max_features="sqrt", class_weight="balanced_subsample", random_state=42, n_jobs=-1)
    )
    baseline.fit(X_train, train_bits)
    baseline_probabilities = np.column_stack([
        probability[:, list(estimator.classes_).index(1)] if 1 in estimator.classes_ else np.zeros(len(X_test))
        for probability, estimator in zip(baseline.predict_proba(X_test), baseline.estimators_)
    ])
    baseline_bits = (baseline_probabilities >= 0.5).astype(int)
    baseline_metrics = evaluate(profile, y_test, baseline_bits)

    reported = profile
    print(
        f"validation balanced exact {validation_balanced:.4f}; "
        f"optimized exact {optimized['exact_match']:.4f} macro {optimized['macro_f1']:.4f}; "
        f"baseline exact {baseline_metrics['exact_match']:.4f} macro {baseline_metrics['macro_f1']:.4f}",
        flush=True,
    )
    return {
        "profile": profile["profile"],
        "config": {"window": window, "features": features, "model": kind},
        "windows": {key: int(len(value[0])) for key, value in data.items()},
        "trees": trees,
        "validation_balanced_exact": validation_balanced,
        "optimized": optimized,
        "baseline": baseline_metrics,
        "reported": {
            "selection": selection,
            "optimized": {key: reported["optimized"].get(key) for key in ("exact_match", "compound_exact_match", "macro_f1", "windows", "compound_windows")},
            "baseline": {key: reported["baseline"].get(key) for key in ("exact_match", "compound_exact_match", "macro_f1")},
        },
        "elapsed_s": round(time.time() - started, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="raw/HUST/200W and raw/Mixed/<folder>/ layout")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--profile", action="append", default=None, help="limit to one or more profile ids")
    parser.add_argument("--trees", type=int, default=200)
    parser.add_argument("--download", action="store_true", help="download missing files from the report URLs and verify SHA-256")
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    verify_or_download(args.data_root, report, args.download)
    profiles = report["reports"]
    if args.profile:
        wanted = set(args.profile)
        profiles = [profile for profile in profiles if profile["profile"] in wanted]
        if not profiles:
            raise SystemExit("no matching profiles")
    results = [reproduce_profile(args.data_root, profile, args.trees) for profile in profiles]
    output = args.output or (ROOT / "experiments" / "new_compound" / "reproduction_result.json")
    output.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nSUMMARY")
    for item in results:
        reported = item["reported"]["optimized"]
        print(
            f"{item['profile']:20s} reported exact={reported['exact_match']:.4f} macro={reported['macro_f1']:.4f} | "
            f"reproduced exact={item['optimized']['exact_match']:.4f} macro={item['optimized']['macro_f1']:.4f}"
        )
    print(f"\nsaved {output}")


if __name__ == "__main__":
    main()
