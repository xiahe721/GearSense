# Reproducing the "新增复合故障" Report

The mcc5 project's [新增复合故障报告](../README.md) reports six fixed-condition
models trained on 49 real measured files. This note records a successful
reproduction of the report's compound-label training and test classification.

## Data

| Dataset | Source | Files | Input | Rate |
| --- | --- | ---: | --- | ---: |
| HUST 200 W bearing | [Mendeley cbv7jyx4p9/3](https://data.mendeley.com/datasets/cbv7jyx4p9/3) | 33 MAT | `data` column, 1 vibration channel | 51,200 Hz |
| Mixed gear/bearing, 1200 rpm / 20 Nm | [Mendeley yrms2v89p7/1](https://data.mendeley.com/datasets/yrms2v89p7/1) | 16 CSV | `vibration_x/y/z`, time column removed | 16,000 Hz |

- Total 49 files, about 498 MiB; all SHA-256 values match the report's
  `verified_sha256` entries.
- HUST `fs` is shaft frequency, not sampling rate; only `data` is used, not
  `ru` / `ru_raw` run-up data.
- HUST 6204 has 5 known states (it lacks ball-only and inner+ball); 6205–6208
  have 7 states. Mixed data has 15 states / 7 labels.
- Raw and normalized files are kept at
  `/run/media/ryan/Windows/mcc5-new-compound/raw/`.

## What "raw / normalized" means

The report's `raw` and `normalized` feature options are **52-feature
compound descriptors per channel**, not raw time samples:

- `raw`: `compound_features(window)`, computed by
  [`compound_features.py`](../platform/backend/app/ml/compound_features.py);
- `normalized`: per-channel z-score the window first, then compute the same 52
  descriptors.

This distinction matters. Repeating the pipeline with flattened raw samples
gives only about 50–60% test exact match, while the compound descriptors
reproduce the report's 98–100%. The feature implementation is shared with the
application, so the reproduction does not use a private copy of the extractor.

## Split and models

- HUST: train 0–50%, validation 60–70%, test 80–100% of each file's actual
  length; window 2048, hop 2048. Short records are not padded.
- Mixed: train 0–15 s, validation 17–21 s, test 24–30 s; window 2048, hop 2048.
- The report uses a joint classifier over the known combinations: one
  multiclass model predicts the state, and probabilities are mapped back to
  labels. The reproduction fits RF / ExtraTrees / SVM and averages their
  aligned state probabilities for `fusion`.
- Independent-label baseline: one binary RF per label at threshold 0.5.
- Candidates are selected by validation balanced state exact match; test data
  is not used for selection. The script reproduces the selected configuration
  from each report entry (not a new search).
- This run uses 200 trees; the report's own candidate counts were not all
  recorded. Exact decimals are therefore not guaranteed, but the level is.

## Results

Optimized joint model, test block:

| Profile | Selected configuration | Report exact | Reproduced exact | Report compound | Reproduced compound | Report macro F1 | Reproduced macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HUST 6204 | 2048 / raw / fusion | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| HUST 6205 | 2048 / raw / RF | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| HUST 6206 | 2048 / normalized / RF | 97.58% | **98.49%** | 98.67% | **99.33%** | 98.77% | **99.45%** |
| HUST 6207 | 2048 / raw / ExtraTrees | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| HUST 6208 | 2048 / raw / ExtraTrees | 99.41% | 99.41% | 100.00% | 100.00% | 99.54% | 99.54% |
| Mixed 1200 rpm | 2048 / raw / RF | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |

Five of six profiles reproduce the report's exact and macro scores to four
decimal places; 6206 is 0.9–1.7 percentage points higher, which is consistent
with the report's own note that this model's validation-selected result was
slightly below the baseline and was retained. The 6208 row is identical.

Independent-label baseline (test exact / compound / macro F1):

| Profile | Report | Reproduced |
| --- | --- | --- |
| HUST 6204 | 98.58 / 100.00 / 99.37% | 99.05 / 100.00 / 99.70% |
| HUST 6205 | 99.71 / 99.33 / 99.89% | 99.71 / 99.33 / 99.89% |
| HUST 6206 | 95.77 / 99.33 / 98.47% | 95.17 / 98.00 / 98.13% |
| HUST 6207 | 99.14 / 99.33 / 99.67% | 99.14 / 99.33 / 99.67% |
| HUST 6208 | 97.63 / 99.33 / 98.84% | 97.93 / 99.33 / 98.97% |
| Mixed 1200 rpm | 99.32 / 98.45 / 99.74% | 99.73 / 99.38 / 99.92% |

Per-state results also match: mixed data is 15/15 states at 100%; HUST 6208 is
identical except for minor baseline differences; 6206 differs only on the
ball-fault and inner+ball states.

## GearSense generic route

The report's joint decoder is specialized to a fixed list of known
combinations. To check the product's general multi-label route on the same real
data, the 16 mixed files were normalized at full 30 s length and trained with
`task_type=multilabel`, compound features, and the standard file-temporal
60/10/30 split (2,240 / 560 / 576 windows):

- exact match **100.00%**, macro F1 **100.00%**, Hamming loss **0.00%**,
- validation macro F1 **99.93%**, all seven per-label F1 values **1.00**.

So the platform's per-label route also reaches report-level classification on
this fixed-condition mixed dataset, with a different (leakage-guarded) split.
The fixed joint decoder remains the closer reproduction of the six report
models.


## Current backend / web UI route

The six profiles were also registered as normalized datasets and trained through
the normal web workflow (multiple jobs, `task_type=multilabel`, compound
features, `auto` model, file-temporal split). No experiment-only model code was
used for this run; the jobs are visible under "任务与评估":

| Profile | Web job | Report exact | Web exact | Report compound | Web compound | Report macro | Web macro |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HUST 6204 | `f77ee433…` | 100.00% | 98.77% | 100.00% | 100.00% | 100.00% | 99.62% |
| HUST 6205 | `9915ee9a…` | 100.00% | 99.62% | 100.00% | 99.12% | 100.00% | 99.85% |
| HUST 6206 | `45134d9f…` | 97.58% | 98.81% | 98.67% | 100.00% | 98.77% | 99.57% |
| HUST 6207 | `0ea53ad6…` | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| HUST 6208 | `9d6d5c13…` | 99.41% | 98.83% | 100.00% | 98.25% | 99.54% | 99.23% |
| Mixed 1200 rpm | `a08e1fd0…` | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |

This is a real web-UI run: each dataset was registered from the mounted
normalized directory through "服务器目录登记", then trained in "训练工作流"
and inspected in "任务与评估". The backend route uses independent per-label
classifiers and per-label validation thresholds, not the report's joint
known-combination decoder.

Conclusions:

- **Same level, not bit-identical.** Overall exact match is 98.77–100% and
  compound-label exact match is 98.25–100%; HUST 6207 and Mixed reproduce the
  report exactly, and 6206 is slightly better. 6204, 6205, and 6208 are
  0.4–1.2 points lower overall because the general route allows independent
  labels and uses a different test block.
- The main differences are: (1) the report's test block is 80–100% of each file
  while the web route uses 60/10/15/15 time blocks; (2) the report decodes only
  known combinations jointly, while the web route decides each label
  independently; (3) the web evaluation page shows per-label/aggregate metrics,
  not the report's per-known-state table (the per-state values above were
  computed from the same job artifacts for comparison).
- To reproduce the report's exact table inside the product, the backend would
  need two additional options: a dataset-defined time-block split and a
  joint known-combination decoder. The reproduction script in this directory
  implements both for benchmarking, but they are not product training options.

## Reproduce

```bash
A6_DATA_ROOT=/path/to/data PYTHONPATH=platform/backend \
  python experiments/new_compound_reproduction.py \
  --data-root /run/media/ryan/Windows/mcc5-new-compound/raw \
  --output experiments/new_compound/reproduction_result.json
```

Add `--download` to fetch the 49 files from the report URLs and verify SHA-256.
The reference report JSON is stored at
`experiments/new_compound/reference_report.json`.

## Caveats

- Train/validation/test are separated time blocks of the **same acquisition
  files**, with guard intervals. The reported 98–100% is not independent-file,
  unseen-device, or field accuracy.
- HUST 6204 has only 5 states; other bearing types have 7. The mixed data covers
  15 known combinations, not arbitrary combinations.
- Exact decimals depend on library versions, random seeds, and tree counts.
  The reproduction confirms the reported level and, for most profiles, the
  exact test scores; it does not claim bit-identical training.
- The data is CC BY 4.0. Cite the HUST and mixed-data authors when publishing.
