# Backend Guide

## Request Lifecycle

`platform/backend/app/main.py` builds the FastAPI application, installs CORS middleware, registers the versioned routers, and defines the health endpoint. Its startup lifecycle creates runtime directories, initializes the database, bootstraps the configured admin if that username is not already present, registers a legacy dataset when available, and recovers stale jobs.

API route modules live in `platform/backend/app/api/v1/`:

| Module | Responsibility |
| --- | --- |
| `auth.py`, `users.py` | Login, current-user lookup, account creation, and role/active-state management. |
| `datasets.py` | Dataset catalog, import and upload sessions, source-file views, segment queries, and signal previews. |
| `workflows.py` | Persist named training configurations. |
| `jobs.py` | Create, list, inspect, cancel, and retry training jobs. |
| `models.py` | Register, activate, list, and remove trained models. |
| `predictions.py` | Run inference against a registered model and retain the result. |

Use Pydantic request and response models from `app/schemas/` for public contracts. Keep route handlers focused on HTTP validation, authorization, and orchestration; place reusable file-format behavior in dataset adapters, persistence in storage/database modules, and reusable signal or model logic in `app/ml/`.

## Authentication and Roles

Login returns a bearer token signed with `A6_SECRET_KEY`; the current token format is an application-specific signed token, not a standards-based OAuth or JWT implementation. Password hashes use PBKDF2-HMAC-SHA256. A login for an unknown or disabled account still verifies against a throwaway hash and carries the same random padding as a successful one, so response time does not reveal which usernames exist. Rate limiting is not implemented; add it in front of `/auth/login` before exposing the service broadly. Authenticated routes depend on `current_user`, and role-restricted routes use `require_roles`.

Current roles are `admin`, `researcher`, and `viewer`. Keep authorization checks on the backend even when the frontend hides an action. The bootstrap account is created only when its configured username is absent; changing bootstrap environment values does not update an existing account.

## Persistence and Storage

SQLAlchemy models in `app/db/models.py` represent users, immutable dataset versions, workflows, jobs, registered models, and predictions. `app/db/session.py` owns the engine and session factory. Alembic revisions under `migrations/versions/` define production schema evolution. Development initializes missing tables directly; `A6_ENV=production` runs Alembic during API startup.

`A6_DATA_ROOT` is the shared filesystem store for datasets, upload sessions, caches, logs, and training artifacts. `app/storage/filesystem.py` builds dataset manifests and validates mounted import locations against `A6_ALLOWED_IMPORT_ROOTS`. `app/storage/object_store.py` implements the optional S3-compatible adapter used for presigned uploads and model artifacts. Keep storage URIs explicit so filesystem and object-store records can be resolved correctly.

`app/datasets/adapters/` probes and reads mapped CSV, TXT, Parquet, MATLAB, and NumPy inputs and prepares normalized datasets. Readers register themselves per suffix in `adapters/readers.py`; the probe, the import service, and the UI file filter read the same registry, so a new format is one reader module plus a registration line. Mapped imports require a positive sample rate, reject selected channel columns that do not exist, and reject files whose selected channel count differs from the first file. The generated `segments.csv` writes the union of all `meta_*` columns with empty cells where a file does not define one. The dataset source-file API separately previews JSON text. Keep previews bounded and validate paths and archive members before reading user-provided content.

## Training Jobs

The workflow and job APIs persist the configuration and job record before dispatch. `app/jobs/queue.py` sends production jobs to the Redis/RQ queue. The development environment can fall back to a one-thread in-process executor when Redis is unavailable; that fallback is not durable and must not be used for production workload. `platform/worker/worker_entrypoint.py` runs the RQ worker, and `app/jobs/runner.py` executes the selected training implementation, persists progress/results, handles cancellation, and writes artifacts.

The API and worker must use the same database, Redis queue, data root, and object-storage settings. Production must run at least one worker; scaling API containers does not execute queued work by itself.

ML code is shared under `app/ml/`, including feature extraction, preprocessing, split logic, classical model training, and CNN/wavelet paths. When changing an evaluation or feature contract, preserve the configuration and result metadata needed to reproduce and interpret a run.

### Dataset spec and feature registry

`app/ml/dataset_spec.py` describes one dataset version as a `DatasetSpec`: sampling rate, window, analysis bandwidth, and channels with explicit roles (`vibration`, `speed`, `torque`, `current`, `temperature`, `signal`). A6 remains an explicit preset (`A6_SPEC`); other datasets are described by their own manifest, so a new dataset does not inherit A6 channel indices, bands, or sample rate. Frequency and envelope features are computed for every channel except process quantities (`speed`, `torque`, `current`, `temperature`).

`GET /api/v1/datasets/{version_id}/capabilities` aggregates everything a dataset supports — task types, training routes, models, feature modes, preprocessing, split strategies — each with availability, a reason when unavailable, and per-task defaults. Rules that only training can check (a class missing from the training split) are reported as `requirements` rather than guessed here; `app/services/jobs.py` still rejects them before queueing.

`GET /api/v1/datasets/{version_id}/insights` returns the dataset card and its rule-based quality checks; `GET /api/v1/jobs/{job_id}/insights` returns a run card with per-class recall, the most frequent confusions, diagnostics, and a delta against the previous completed run on the same data. Both live in `app/insights/` and use no model: the numbers the pages show are the numbers an assistant would quote.

`app/ml/feature_registry.py` resolves a feature request against that spec. `POST /jobs` applies the same resolution before queueing and returns `422` for an unsupported mode, group, or channel instead of silently falling back. Registered modes are `compact` (the A6 experiment set, 17 dimensions, A6 layout only), `rich` (13 time, 9 frequency, and 5 envelope features per analysed channel), and `compound` (MCC5 v2: 12 time/dimensionless, 20 power-spectrum, and 20 envelope-spectrum features per channel). `GET /api/v1/datasets/{version_id}/feature-options` returns the modes, their actual dimensions, and channel roles for one dataset.

The worker stores the resolved `feature_spec` (family, groups, channels, sample rate, band limit, channel details, feature count, and the full feature-name list) plus the preprocessing choice in both the job result and the model artifact. Prediction rebuilds features from the artifact's spec only and reports the mode that actually ran. Artifacts written before `feature_spec` existed are rejected with a clear error and must be retrained.

### Compound fault route

Setting `task_type = "multilabel"` on a job switches the route selected by `app/ml/trainers/route_for`: one module per route (`single_label`, `multilabel`, `cnn`). `app/ml/multilabel.py` owns label parsing, the file-aware train/validation/test split, one binary classifier per fault, validation-only threshold tuning, and multi-label metrics. The compound feature family is registered as `compound` in the feature registry. `app/api/v1/predictions.py` cuts input into non-overlapping windows, averages per-fault scores, and reports the window detection ratio. The single-label route and its artifact format are unchanged; old models remain valid.

## Assistant

`app/assistant/` holds the analysis assistant. It is deliberately thin: one
agent, six read-only tools, and one event stream.

- Tools (`app/assistant/tools.py`) call the same services and insights the
  pages use, so the assistant cannot report a number the UI would not show.
  They return `{"ok": true, "data": ...}` or `{"ok": false, "error": {code,
  message}}`; a failed tool is data the model can react to, not a crash.
- `suggest_training_plan` computes a `TrainingPlan` proposal from
  `capabilities`; it never creates a job. Creating one stays a user action on
  the existing endpoint.
- `POST /api/v1/assistant/messages` streams `start`, `tool_call`,
  `tool_result`, `text`, `done` (and `error`) events. `GET
  /api/v1/assistant/status` tells the UI whether a model is configured.
- `A6_ASSISTANT_MODEL=mock` runs a deterministic offline model that picks the
  same tools by keyword and repeats values from the tool result. It exists for
  demos and tests, not for production.

Model configuration is managed from the admin page and stored in
`assistant_settings`. The API key is encrypted with `A6_SECRETS_KEY` and is
**write-only**: `GET /api/v1/admin/assistant` returns `api_key_set` and a label,
never the value, and `describe` deliberately does not decrypt. Database
configuration wins; the environment variables are a development fallback that
production ignores. `PUT` without `api_key` keeps the stored key, and
`POST /admin/assistant/verify` reports whether the current configuration works
with the provider message sanitized.

The import copilot uses two tools: `import_probe` returns the bounded file and
column summary of an upload session, and `propose_import_mapping` submits a
candidate mapping that is immediately dry-run through the real import pipeline
(temporary directory, nothing registered). A successful proposal is streamed as
a `proposal` event, rendered as a card, and applied to the existing import
wizard; the user still submits through the normal `complete` endpoint. A failed
dry run comes back as a tool error with its code, which the model can correct
against.

The training copilot uses `suggest_training_plan`, which turns the dataset's
capabilities into a `TrainingPlan` proposal with the evidence behind it (feature
mode and dimension, model label, split label, blocked options). The proposal is
streamed as a `proposal` event, rendered as a card, and applied to the existing
training form; submitting still goes through the normal workflow and job
endpoints. The assistant picks only from what `capabilities` reports available,
so it cannot suggest a mode the dataset does not support.

`propose_next_experiment` closes the loop: it starts from a finished job's own
config, asks `app/insights/next.py` which changes the diagnostics justify
(another model family, holding out whole files, wider features), validates the
result through the same plan check the job API uses, and returns it with a
`changes` list naming each field and the reason. Applying it opens the training
form pre-filled; nothing is queued.

This is still a spike: no sessions, no stored proposals, and no writes.

## Configuration

| Variable | Purpose | Default behavior |
| --- | --- | --- |
| `A6_ENV` | Runtime mode and schema initialization behavior. | `development`. |
| `A6_DATA_ROOT` | Persistent file and artifact root. | `../a6-data`, relative to the repository root. |
| `A6_DATABASE_URL` | SQLAlchemy database URL. | SQLite database under the data root. |
| `A6_REDIS_URL` | Redis connection used by RQ. | Local Redis on the default port. |
| `A6_ALLOWED_IMPORT_ROOTS` | Comma-separated mounted-import allowlist. | The configured data root. |
| `A6_SECRET_KEY` | Signs bearer tokens. | Development-only key; replace before deployment. |
| `A6_BOOTSTRAP_ADMIN_USERNAME` | Username created during first bootstrap. | `admin`. |
| `A6_BOOTSTRAP_ADMIN_PASSWORD` | Password used only when bootstrap creates the account. | `change-me`. |
| `A6_ASSISTANT_MODEL` | Development fallback model (`mock`, or `provider:model`). | Unset: no fallback; production ignores it. |
| `A6_ASSISTANT_API_KEY`, `A6_ASSISTANT_BASE_URL` | Fallback credentials for the development model. | Unset. |
| `A6_SECRETS_KEY` | Fernet key that encrypts the assistant API key. | Derived from `A6_SECRET_KEY` in development; required in production. |
| `A6_ASSISTANT_ALLOWED_HOSTS` | Explicit allowlist for a custom `base_url`. | Unset: any public host, but loopback and LAN addresses are rejected in production. |
| `A6_OBJECT_STORAGE_URL` | S3-compatible endpoint. | Disabled when unset. |
| `A6_OBJECT_STORAGE_BUCKET` | Bucket for uploads and model artifacts. | `gearsense`. |
| `A6_OBJECT_STORAGE_ACCESS_KEY`, `A6_OBJECT_STORAGE_SECRET_KEY` | Object-store credentials. | Object storage stays disabled until configured together with the endpoint. |

Configuration is read once when the application modules load. Set environment variables before starting the API and worker, and keep their relevant values identical across processes.

The repository has both a root `pyproject.toml`/`uv.lock` and a backend-specific `platform/backend/pyproject.toml`. The Dockerfiles install from the root manifest; both manifests declare PyArrow, which provides the Parquet reader used by the import and preview code. Keep the dependency definitions aligned when either changes.

## Database Changes

Never rewrite an Alembic revision that may have been applied. Add a new revision under `migrations/versions/`, inspect its upgrade and downgrade operations, and ensure it works with both an empty database and the supported upgrade path. Production startup applies pending revisions automatically; for controlled operations, follow the commands in [Run and deploy](deployment.md).

See [Development](development.md) for the backend verification command and [Dataset format](dataset-format.md) for import contracts.
