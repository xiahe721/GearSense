# Dataset Format

Registered dataset versions point to a directory containing source signal files and, for normalized datasets, a manifest plus segment index. A dataset version records its source URI, supported-file inventory, sizes and checksums, channel definitions, class and split summaries, and validation results. Treat a registered version as a reproducible input to workflows; register a new version when its content or interpretation changes.

## Normalized Package

The browser accepts a ZIP containing this normalized layout directly:

```text
custom-dataset.zip
├── segments.csv
└── signals/
    ├── sample_a.npy
    └── sample_b.npy
```

`segments.csv` must include `file`, `cls`, `start`, and `length`. The `file` value identifies a NumPy file under `signals/`; it may omit the `.npy` suffix. Each row identifies a window within that file. Additional columns can carry display labels, group IDs, sampling rate, and metadata. Common columns include `cls_cn`, `group_id`, `sample_rate_hz`, and metadata fields with the `meta_` prefix. Legacy datasets may use `subset` and `cond` for grouping.

Each signal file is a two-dimensional NumPy matrix with rows as samples and columns as channels. This format does not require exactly eight channels. Existing A6 gear and bearing data uses eight channels; mapped imports can contain the selected numeric channels. Signal files should be readable by NumPy and all segment start/length ranges must fit within the referenced array.

`sample_rate_hz` is the authoritative sampling rate when the package declares it in `segments.csv`; the uploader may supply a rate only when the package does not. Registration fails if neither source provides a positive rate. A normalized package keeps its own segmentation, so mapping settings for window length, hop length, channel columns, and label column do not apply to it; the browser preview reads the package's own segment index. Channel definitions come from the package manifest (or `metadata.csv` for A6 exports); without channel metadata the manifest describes generic channels and the dataset trains with the `rich` feature family only.

The importer validates that the archive contains the segment index and signal directory, computes a manifest, and records class and file summaries. Temporal train/gap/test labels are calculated per file in sample order using a 60% train region, a 10% gap, and the remainder for testing. The gap helps reduce leakage between overlapping windows. Training can instead use the workflow's deterministic file-grouped random strategy when the dataset has enough distinct groups.

The same directory structure can be registered from a mounted path by an administrator. Mounted registration does not transform files: when the directory contains `segments.csv`, it must declare `sample_rate_hz` in the file or in the registration form. Mounted imports are restricted to `A6_ALLOWED_IMPORT_ROOTS`; configure the allowlist narrowly for the deployment.

## Raw-File Mapping Import

For other source layouts, upload a ZIP of files and use the probe, mapping, and preview steps. Supported mapping inputs are CSV, whitespace-delimited TXT, Parquet, MATLAB `.m` numeric matrix literals, NPY, NPZ, and MAT arrays. JSON is available to the source-file viewer where indexed, but it is not a raw mapping-import format.

The probe reports supported files, detected columns or array shapes, numeric channel candidates, sample rows, and format hints. The mapping step selects files, numeric signal columns, an optional label column, sample rate, window length, hop length, and default label/group metadata. The preview summarizes selected input shapes, generated windows, classes, sample rate, and channel information before registration.

Example mapping:

```json
{
  "files": ["run_01.csv"],
  "channel_columns": ["acc_x", "acc_y", "acc_z"],
  "label_column": "fault",
  "sample_rate_hz": 25600,
  "window_length": 2048,
  "hop_length": 1024,
  "default_label": "normal"
}
```

The server converts mapped inputs into the normalized `segments.csv` plus `signals/*.npy` layout. Windows are generated from sample zero at each hop until a full window no longer fits. If a label column is present, each window receives its most common label; otherwise the configured or inferred per-file label is used. `sample_rate_hz` is required and must be a positive number; it is written to every window and used for time and frequency summaries. Configured `channel_columns` must exist in every selected file, and all selected files must resolve to the same channel count — a mismatch fails the import with the offending filename instead of producing a mixed dataset. `meta_*` columns are the union of the metadata keys used by the selected files; a file that does not define a key leaves that cell empty.

For arrays without a label column, the importer uses the file-specific label, `default_label`, a supported filename hint, or the source filename in that order. MATLAB `.m` text files must contain a numeric matrix literal. For matrix arrays, set orientation to `channels_by_samples` when channels occupy rows and samples occupy columns; otherwise samples are assumed to occupy rows.

Set the mapping's `task_type` to `multilabel` to import compound fault data. Each per-file or per-window label cell is parsed into atomic faults separated by `＋`, `+`, `,`, `;`, `|`, or `、`; `正常`/`normal`/`[]` means no annotated fault and cannot be mixed with fault tokens in one cell. The normalized `segments.csv` then gains a `labels` JSON column, `cls` holds the canonical combination, and the manifest records `task_type`, `label_sets`, and `atomic_labels`. Omitting `task_type` keeps the single-label layout and files unchanged.

The importer recognizes the A6 DAQ export layout with a metadata block, a `Data` line, and tab-delimited samples. The `Legend` row supplies channel names and `Total Data Rows` is included in the probe when available. Filename tokens such as `Chipped_20_0` may suggest class and operating-condition metadata; review these suggestions before registration. MCC5-THU-style CSV headers use the same mapping flow.

## Supported Formats and Dependencies

The registered source-file index supports CSV, TXT, JSON, NPY, NPZ, and Parquet files. Parquet preview and mapping require PyArrow. Raw mapping imports additionally support MATLAB `.m` numeric matrix literals and `.mat` arrays; `.mat` reads require SciPy. These libraries are declared in the backend dependency manifest; verify that the environment or built image includes them when enabling those formats.

The browser upload workflow normalizes supported source files before training and signal preview. Keep previews paginated or bounded, and do not treat a filename or format hint as validation of labels or data quality.
