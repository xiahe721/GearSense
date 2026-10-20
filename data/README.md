# External data root

Large data and runtime artifacts live outside this repository. Configure
`A6_DATA_ROOT` to a directory containing `datasets/`, `uploads/`,
`artifacts/runs/`, `artifacts/models/`, `cache/`, and `logs/`. The bundled
legacy dataset belongs at `datasets/dataset_clean/` under that external root;
it must not be stored in the repository.
