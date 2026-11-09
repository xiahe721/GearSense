# Compound Fault (Multi-label) Route

The MCC5-THU work on this platform treats one vibration window as a **set of faults** instead of one mutually exclusive class. A gear tooth break and a bearing inner-race fault can be present in the same window, so "gear break + inner race" is two labels, not a third class. This route is additive: the existing single-label pages, training code, metrics, and predictions keep their previous behaviour.

## Dataset Import

Choose **标签识别方式 → 多标签复合故障** in the import wizard. The server then:

- parses each file label into atomic faults (`＋`, `+`, `,`, `;`, `|`, `、` are separators) and writes a `labels` JSON column into `segments.csv`;
- writes `cls` as the canonical combination (`bearing_inner＋teeth_break`) and `cls_cn` as the Chinese display form;
- adds `task_type: multilabel`, `label_sets`, and `atomic_labels` to the dataset manifest;
- suggests atomic labels from MCC5 filenames such as `teeth_break_and_bearing_inner_M_torque_circulation_1000rpm_20Nm.csv`.

A label cell of `正常`, `健康`, `normal`, or `[]` means no annotated fault. Normal and fault tokens cannot be mixed in one cell. The label source can be a label column (most common value per window wins, as in the single-label import) or the per-file label in the mapping. Unknown filenames fall back to the file stem as a label; review the labels before registration rather than trusting the suggestion.

The single-label mode never writes the `labels` column and keeps the previous import and training behaviour.

## Training

Select **训练任务类型 → 复合故障多标签（MCC5 路线）** in the workflow. Recommended defaults are the compound feature set (`compound`, 52 features per channel) and a 2048–4096 sample window.

**Feature set.** `app/ml/compound_features.py` ports the MCC5 v2 extractor: 12 time/dimensionless descriptors, a Hann-windowed power spectrum (centroid, bandwidth, entropy, peak ratio, 16 fixed relative bands), and a Hilbert-envelope spectrum with the same 20 descriptors. Fixed bands are label-independent.

**Models.** One binary classifier is fitted per fault (`MultiOutputClassifier` over random forest, extra trees, or an RBF SVM with probability output). The **自动优化** option compares channel sets (all, vibration, gearbox, motor), those three models, and their probability-average fusion on the validation split, then picks the best validation macro F1. The test set never participates in that choice.

**Split.** For each label combination, complete source files are held out when at least three distinct files exist (roughly 60/20/20 train/validation/test). Combinations with fewer files fall back to a per-file temporal split with a gap: 60% train, 10% gap, 15% validation, 15% test. Training fails with a clear message if a fault has only one state in the training split or a file has too few windows.

**Thresholds.** By default, each fault's threshold is chosen on validation from 0.20–0.80 to maximise its F1. If validation has only one class for a fault, that fault keeps 0.50. Unchecking the option uses 0.50 for every fault. Windows are still counted with the model's threshold; the file-level detection ratio is a separate control.

**Metrics.** Test results include exact match (all labels correct), macro and micro F1, Hamming loss, per-fault precision/recall/F1, support, predicted positives, and the 2×2 counts per fault. Validation macro F1 is shown separately so a high test score can be compared with the selection criterion.

## Prediction

A registered multi-label model stores its labels, per-fault thresholds, feature contract, and selected feature positions. The prediction request must contain at least one complete window of continuous signal (`window` rows). Longer input is cut into non-overlapping windows. The response reports each fault's mean score, threshold, window detection ratio, and file-level detection (`ratio >= window_ratio`, default 0.50), plus the labels of up to the first 200 windows. A file with several detected faults does not prove they occurred simultaneously; use the per-window list.

See [MCC5 real-data evaluation](mcc5-real-evaluation.md) for a 240-file run on the public benchmark, including report-split replay and real diagnosis examples, and [new compound report reproduction](new-compound-reproduction.md) for the six fixed-condition HUST/mixed models.

## Compatibility and Limits

- Datasets and models trained before this route remain single-label. Re-import MCC5 data in multi-label mode to obtain compound labels; existing `cls` cells that already contain separators can still be parsed.
- The evaluation is file-disjoint only when enough files exist per combination. Different files may still come from the same acquisition campaign, and the MCC5 compound states are imbalanced, so do not present these numbers as independent field accuracy.
- The fixed 1000 rpm / 20 N·m four-state joint classifier from the MCC5 package is not ported. It hard-codes one bench and one load plateau, so the general per-fault route above replaces it for uploaded data.
- The route is CPU-oriented and bounded for the web app. SVM fit samples whole label combinations when the training split is very large; forests keep all training windows.
- The small end-to-end fixtures used in development verify the pipeline, not model quality on the original 240-file MCC5 release.
