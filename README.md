# GearSense

GearSense is a rotating-machinery fault diagnosis platform. The deployed web
application lives under `platform/`. Large datasets and model artifacts are
external and configured with `A6_DATA_ROOT`.

For this local checkout, set `A6_DATA_ROOT=../a6-data`, which resolves to
`/home/ryan/Projects/a6-data`. Keep the bundled dataset at
`/home/ryan/Projects/a6-data/datasets/dataset_clean`; the repository should
contain application code, documentation, and tests only.

## Local run

```bash
uv sync
cd platform/backend
PYTHONPATH=. ../../.venv/bin/uvicorn app.main:app --reload --port 8000

# second terminal
cd platform/frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173/`. Development login defaults to `admin` /
`change-me`; change it through environment variables before deployment.

The platform now supports:

- Admin account creation, role assignment, and account activation controls.
- Mounted-path registration and browser ZIP upload for custom datasets.
- Dataset manifests with class, segment, channel, split, and signal-preview data.
- A multi-step training workflow, durable job records, cancellation requests,
  retry support, evaluation metrics, confusion matrices, and model registration.
- Workflow configurations are persisted before job submission; viewer accounts
  are read-only while researchers can train and add browser-uploaded datasets.

For a browser-uploaded custom dataset, follow the package format in
`docs/dataset-format.md`. The ZIP must contain `segments.csv` and
`signals/*.npy` files with eight-channel matrices.

The Compose deployment enables the optional MinIO adapter. Local development
uses the filesystem upload adapter unless the `A6_OBJECT_STORAGE_*` variables
are set.
