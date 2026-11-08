# MCC5 Real-Data Evaluation

This note records a real-data run of the compound-fault route on the public
MCC5-THU gearbox benchmark. The data is not bundled with the repository.

## Data

- Source: [MCC5-THU Gearbox Benchmark Datasets](https://github.com/liuzy0708/MCC5-THU-Gearbox-Benchmark-Datasets), file `MCC5-THU gearbox fault diagnosis datasets.zip` from [Mendeley Data](https://data.mendeley.com/datasets/p92gj2732w/2).
- Verified inner ZIP SHA-256: `dcf7ba4b2d375c951ea57baf9bf90db4b3196982b324a13d85b187f286116b86` (matches the publisher's checksum).
- 240 CSV files, 12,800 Hz, 8 channels: `speed`, `torque`, `motor_vibration_x/y/z`, `gearbox_vibration_x/y/z`.
- 8 label combinations / 7 atomic labels: `teeth_break＋bearing_inner` (36), `teeth_break＋bearing_outer` (36), `teeth_break` (36), `teeth_crack` (36), `gear_pitting` (36), `gear_wear` (36), `miss_teeth` (12), normal (12).
- Each file was read for its first **65,536 rows** (5.12 s at 12.8 kHz), matching the earlier MCC5 experiment; the full 60 s records were not used.
- Features: `compound` (52 per channel, 416 dimensions on 8 channels); window 4096, hop 4096; 3,840 windows total.

## Protocol

- For every label combination, complete source files are held out: 148 train, 46 validation, 46 test files (2,368 / 736 / 736 windows). Training, validation, and test files never overlap.
- One binary classifier per fault; per-fault thresholds are selected on validation only. The automatic route compares all/vibration/gearbox/motor channel sets with random forest, extra trees, SVC, and their probability fusion.
- Results below are single runs with seed 0. Different random seeds, severities, speeds, and loads will move the numbers.

## Results (real 240 files)

| Route | Exact match | Macro F1 | Hamming loss |
| --- | ---: | ---: | ---: |
| MCC5 report baseline: RF 300, 2048 window, all 8 channels | 35.66% | 50.53% | 11.11% |
| MCC5 report selected: 4096 window, all 8 channels, 3-model fusion | 60.05% | 73.70% | 8.13% |
| **GearSense automatic: 4096, gearbox 3 channels, SVC** | **64.95%** | **79.26%** | **6.93%** |
| GearSense fixed RF: 4096, all 8 channels | 42.26% | 66.35% | 12.42% |

Per-fault test results for the automatic model:

| Fault | Precision | Recall | F1 | Threshold | Test positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bearing inner | 83.3% | 80.4% | 81.8% | 0.50 | 112 |
| Bearing outer | 85.7% | 85.7% | 85.7% | 0.35 | 112 |
| Gear pitting | 91.7% | 88.4% | 90.0% | 0.65 | 112 |
| Gear wear | 71.1% | 72.3% | 71.7% | 0.45 | 112 |
| Missing teeth | 87.5% | 65.6% | 75.0% | 0.45 | 32 |
| Teeth break | 82.3% | 85.7% | 84.0% | 0.45 | 336 |
| Root crack | 66.4% | 67.0% | 66.7% | 0.20 | 112 |

The same experiment was replayed on the **exact file split from the MCC5 report**
(100-tree candidates, our feature and scoring code):

| Channel set | Exact match | Macro F1 | Hamming loss |
| --- | ---: | ---: | ---: |
| All 8 | 63.32% | 76.06% | 6.99% |
| 6 vibration | 63.72% | 78.19% | 6.85% |
| Gearbox 3 | 66.85% | 81.23% | 6.17% |
| Motor 3 | 23.91% | 49.64% | 17.10% |

Using the report's own thresholds with all 8 channels gave 64.67% exact match and
76.07% macro F1. The gearbox-only model is the strongest option on this dataset,
which is consistent with the physical setup (the accelerometers are mounted at
the gearbox intermediate-shaft bearing seat).

## Browser UI run

- A 12-file subset (health, teeth break, break＋inner, break＋outer; three
  different speed/load conditions each, severity M) was uploaded through the
  browser wizard, imported as `multilabel`, and trained in the UI. With only one
  training file per combination (64 training windows), the RF model reached
  20.3% exact match / 64.4% macro F1; automatic optimization reached 37.5% /
  66.0%. This demonstrates the full UI path on real measured signals but is far
  too little data; use the 240-file result for quality claims.
- The complete 240-file normalized dataset was registered as a mounted dataset
  version (the browser upload limits of 512 MiB per batch and 1,000,000 rows
  cannot ingest 240 × 65,536 rows at once) and trained through the same UI job
  runner with automatic optimization. It reproduced the offline result exactly:
  64.95% exact match, 79.26% macro F1, 6.93% Hamming loss.
- A single-label control on the same 240-file dataset (rich 188-d features,
  file-temporal 60/10/30 split, RF) reached 60.5% accuracy / 59.3% macro F1 over
  the 8 exact state classes. This is the unchanged legacy multiclass route; it
  treats each label combination as one class and is not a multi-label score.
- Real diagnosis with that model:
  - `teeth_break_and_bearing_inner_M_speed_circulation_10Nm-1000rpm.csv`
    window: bearing inner 97.2%, teeth break 92.5%, bearing outer 3.0% → detected
    inner + break, not outer.
  - `teeth_break_and_bearing_outer_M_...`: bearing outer 53.1%, teeth break
    84.0%, inner 46.6% → detected outer + break, not inner.
  - `health_speed_circulation_10Nm-1000rpm.csv`: all faults below threshold.

## Caveats

- Only the first 5.12 s of each 60 s record was used. This does not cover the
  complete speed/load cycle and is not a full-duration accuracy claim.
- Holding out complete files avoids window leakage, but the files are not
  confirmed independent acquisition sessions, and different severities and
  operating conditions are mixed across splits. Do not present these numbers as
  unseen-device or field performance.
- The main automatic result uses a different random file split than the MCC5
  report; the report-split replay row is the directly comparable comparison.
- The dataset is CC BY 4.0; cite the data article when publishing results:
  Chen et al., *Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable
  Working Conditions*, Data in Brief, 2024, doi:10.1016/j.dib.2024.110453.

## Reproduce

After the 240 CSVs are normalized to a directory containing `manifest.json`,
`segments.csv`, and `signals/`:

```bash
A6_DATA_ROOT=/path/to/data PYTHONPATH=platform/backend \
  python experiments/mcc5_real_evaluation.py \
  --normalized /path/to/normalized --mode auto
```

The script uses the same feature extraction, file-disjoint split, threshold
selection, and scoring code as the web application; it writes the full result
JSON next to the dataset.

## Local artifacts

The verified download and derived data are kept outside the repository on the
Windows data partition:

```text
/run/media/ryan/Windows/mcc5/
├── MCC5-dataset.zip       # verified 6.9 GB original nested archive
├── trimmed/               # 240 CSVs, first 65,536 rows each (1.5 GB)
├── normalized/            # segments.csv + signals/*.npy (482 MB)
├── mcc5-real-auto-result.json
├── mcc5-real-random_forest-result.json
└── mcc5-replay-report-split-result.json
```

A 482 MB copy of the normalized dataset lives in
`<data-root>/datasets/mcc5-real-240/` for the registered UI dataset version.
The temporary outer ZIP and chunk files were deleted after checksum
verification.
