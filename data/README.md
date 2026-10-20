# External data root

Large data and runtime artifacts live outside this repository. Configure
`A6_DATA_ROOT` to a directory containing `datasets/`, `uploads/`,
`artifacts/runs/`, `artifacts/models/`, `cache/`, and `logs/`. The bundled
legacy dataset belongs at `datasets/dataset_clean/` under that external root;
it must not be stored in the repository.

For this checkout, the local data root is `/home/ryan/Projects/a6-data`.
The application resolves the legacy dataset from
`/home/ryan/Projects/a6-data/datasets/dataset_clean` and registers it through
the same dataset catalog used by mounted and uploaded datasets.
