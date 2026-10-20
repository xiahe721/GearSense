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
