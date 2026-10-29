# External Data Root

Datasets, upload sessions, caches, training outputs, and logs are runtime data. Keep them out of source control and configure the backend with `A6_DATA_ROOT` to point to a persistent directory.

The development default is `../a6-data`, resolved relative to the repository root. For another checkout, choose a writable location with enough capacity and set the variable before starting the API and worker. Relative values are resolved from the repository root. Keep environment-specific path configuration outside published documentation.

The application creates these directories under the configured root:

```text
<data-root>/
├── datasets/          registered and mounted dataset content
├── uploads/           temporary upload sessions and normalized uploads
├── artifacts/
│   ├── runs/           training outputs and model artifacts
│   └── models/         reserved model storage
├── cache/              derived data and downloaded model cache
└── logs/               runtime log storage
```

If the legacy dataset is available, place it at `datasets/dataset_clean/` under the data root. On startup, the API registers and normalizes it when an admin account exists. This dataset is optional and is not included in the source repository.

Back up the configured data root together with the database. When S3-compatible storage is enabled, include the configured bucket in the backup plan as well; the data root and object bucket serve different persistence roles.
