# Dataset format

Dataset versions are immutable manifests recording source URI, files, sizes,
checksums, channels, classes, preprocessing, split protocol, and validation
status. Existing CSV and NPY layouts remain supported. Mounted imports index
files in place; browser uploads use an upload session.

## Custom dataset package

Browser uploads use a ZIP archive with this layout:

```text
custom-dataset.zip
├── segments.csv
└── signals/
    ├── sample_a.npy
    └── sample_b.npy
```

`segments.csv` must contain `file`, `cls`, `start`, and `length` columns. The
optional `cls_cn`, `subset`, and `cond` columns provide display labels and
grouping metadata. Signal arrays are `N x 8` NumPy matrices; `file` may include
or omit the `.npy` suffix. The importer records class counts, window length,
sampling rate, file inventory, and the file-local 60/10/30 train-gap-test
split in the dataset manifest. Training can use either this temporal split or
the deterministic file-grouped random split from the workflow builder. The same
directory can be registered directly by an administrator through the mounted-path
import flow.

## Browser mapping import

The web importer also accepts a ZIP containing CSV, whitespace-delimited TXT,
MATLAB `.m` numeric matrices, NPY, NPZ, or MAT files. After upload, the probe
step shows columns, numeric candidates, dimensions, and sample rows. The user
selects signal columns, an optional label column, sampling rate, window length,
hop length, and default labels. The server then writes the same normalized
`segments.csv` and `signals/*.npy` layout, so training and preview do not
depend on the original file format.

The mapping sent by the browser has this shape:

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

The importer also recognizes the A6 DAQ export used by `Archive.zip`: a
metadata block ending in a `Data` line followed by tab-separated samples. The
`Legend` row supplies channel names, `Total Data Rows` is shown during probe,
and filename tokens such as `Chipped_20_0` are suggested as class, condition,
speed, load, and grouping metadata. These suggestions remain editable and are
stored in the dataset manifest for reproducibility.

MCC5-THU style CSV files with a normal header are handled by the same mapping
flow. The preview step reports the selected input shape, head, channel
statistics, generated windows, class counts, sampling rate, and channel roles
before the dataset is registered.

For array files without a label column, the importer uses `default_label` or
the source filename as the class label. MATLAB `.m` files are accepted when
they contain a numeric matrix literal such as `data = [ ... ];`.
