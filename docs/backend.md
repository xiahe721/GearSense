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

ML code is shared under `app/ml/`, including feature extraction, the ordered preprocessing chain, one file-aware split engine (`splits.py`), the plan resolver, classical/multilabel training, configurable scalograms, and windowed inference. `job.config` stores a compact `DatasetSnapshot` and the `PlanV2`, never the full manifest. `GET /jobs` returns summaries; `GET /jobs/{id}` returns the full record. When changing an evaluation or feature contract, preserve the configuration and result metadata needed to reproduce and interpret a run.

### Dataset spec and feature registry

`app/ml/dataset_spec.py` describes one dataset version as a `DatasetSpec`: sampling rate, window, analysis bandwidth, and channels with explicit roles (`vibration`, `speed`, `torque`, `current`, `temperature`, `signal`). There is no A6 layout detection or format override: every dataset is described by its own manifest, so a new dataset does not inherit A6 channel indices, bands, or sample rate. Frequency and envelope features are computed for every channel except process quantities (`speed`, `torque`, `current`, `temperature`).

`GET /api/v1/datasets/{version_id}/plan-schema` aggregates everything the wizard can render — task types, representation families, per-group parameters, preprocessing ops, models, splits, limits, and per-dataset defaults. `plan-preview` resolves a draft through the same code path as submission, so a preview cannot disagree with training. The old `capabilities` endpoint remains for assistant/legacy callers but the wizard uses `plan-schema`.

`GET /api/v1/datasets/{version_id}/insights` returns the dataset card and its rule-based quality checks; `GET /api/v1/jobs/{job_id}/insights` returns a run card with per-class recall, the most frequent confusions, diagnostics, and a delta against the previous completed run on the same data. Both live in `app/insights/` and use no model: the numbers the pages show are the numbers an assistant would quote.

`app/ml/feature_registry.py` resolves a feature request against that spec. `POST /jobs` resolves the same `PlanV2` through `app/ml/plan_resolver.py` before queueing and returns `422` for an unsupported mode, group, or channel instead of silently falling back. New training offers `manual` (selectable time/frequency/envelope features, custom band edges, envelope band) and `compound` (MCC5 v2: 52 features per channel; existing training design). `compact` is retained only as a legacy read path for old artifacts and is never offered for new training. `GET /api/v1/datasets/{version_id}/plan-schema` returns the dataset-specific controls, dimensions, defaults, and unavailable reasons.

The worker stores the resolved `feature_spec` (family, groups, channels, sample rate, band limit, channel details, feature count, and the full feature-name list) plus the preprocessing choice in both the job result and the model artifact. Prediction rebuilds features from the artifact's spec only and reports the mode that actually ran. Artifacts written before `feature_spec` existed are rejected with a clear error and must be retrained.

### Compound fault route

Setting `task_type = "multilabel"` on a job switches the route selected by `app/ml/trainers/route_for`: one module per route (`single_label`, `multilabel`, `cnn`). `app/ml/multilabel.py` owns label parsing, the file-aware train/validation/test split, one binary classifier per fault, validation-only threshold tuning, and multi-label metrics. The compound feature family is registered as `compound` in the feature registry. `app/api/v1/predictions.py` cuts input into non-overlapping windows for every route, applies the artifact's preprocessing chain, averages per-fault scores, and reports the window detection ratio. Single-label feature models and CNN models use the same window geometry; old artifacts remain readable through the legacy feature-spec path.

## Assistant

`app/assistant/` holds the analysis assistant. It is deliberately thin: one
agent, six read-only tools, and one event stream.

- Tools (`app/assistant/tools.py`) call the same services and insights the
  pages use, so the assistant cannot report a number the UI would not show.
  They return `{"ok": true, "data": ...}` or `{"ok": false, "error": {code,
  message}}`; a failed tool is data the model can react to, not a crash.
- `plan_schema` / `preview_plan` expose the same dataset controls and resolver
  the wizard uses; `validate_custom_code` / `propose_custom_code` static-check
  and sandbox-test a snippet without writing anything; `suggest_training_plan`
  computes a `PlanV2` proposal from the schema. None of them creates a job.
  Creating one stays a user action on the job endpoint.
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

The training copilot works on the wizard's own `PlanV2` draft. The browser sends
`step`, `plan_draft` (≤64 KB) and `draft_rev` with each message; the server keeps
the draft in the tool context, so `propose_plan_patch` takes only a dot-path
patch and can never rewrite fields the model did not name. The draft is compared
before and after to produce a `changes` list (`path`, `from`, `to`), and the
result is resolved before it is returned: a patch that would block training is
rejected with the blocker code, its step, and a hint.

`suggest_training_plan` remains the "whole configuration" entry: it builds a
complete plan from the dataset schema and, when a draft exists, reports the
field-level diff instead of silently overwriting. Both kinds are streamed as a
`proposal` event and applied only after the user clicks; applying a plan or a
patch rewrites the draft, and the wizard's preview then decides whether to jump
to the blocking step.

`dataset_summary` is the compact v2 capability view (tasks, families, models,
splits, limits, custom-code flag). The full per-widget metadata stays in
`plan_schema`.

Custom code: `validate_custom_code` runs the snippet in the sandbox on a real
window from the dataset (falling back to a synthetic window and saying so), and
returns the sample output plus `origin`. `propose_custom_code` wraps it as a
proposal; the wizard applies it to the custom feature family or the custom
preprocessing op. The guard allows numpy functions, `np.fft` / `np.linalg`,
array methods, and read-only shape attributes; a rejected snippet comes back with
the allowed API in its hint, so a model can fix it in one retry.

Model search: the resolver validates the search space before training — keys must
be parameters of the selected model, values must be same-typed lists, and a grid
budget cannot exceed the number of combinations (`SEARCH_SPACE_INVALID` with the
tunable parameters in the hint).

Tool errors carry `code`, `message`, `hint`, and sometimes `details`, and the API
returns `hint` on domain errors too. The system prompt describes the pipeline
order, the split/leakage rules, the custom-code API, and the known data traps
(HUST `fs` is shaft frequency at 51,200 Hz with `ru`/`ru_raw` run-up data;
MCC5 `raw`/`normalized` are compound descriptors; A6 DAQ is tab-separated with
torque on channel 5), because a fresh model has no other source for them.

This is still a spike: no sessions, no stored proposals, and no writes.

## Configuration

| Variable | Purpose | Default behavior |
| --- | --- | --- |
| `A6_ENV` | Runtime mode and schema initialization behavior. | `development`. |
| `A6_DATA_ROOT` | Persistent file and artifact root. | `../a6-data`, relative to the repository root. |
| `A6_DATABASE_URL` | SQLAlchemy database URL. | SQLite database under the data root. |
| `A6_REDIS_URL` | Redis connection used by RQ. | Local Redis on the default port. |
| `A6_ALLOWED_IMPORT_ROOTS` | Comma-separated mounted-import allowlist. | The configured data root. |
| `A6_CUSTOM_CODE_ENABLED` | Allow sandboxed custom preprocessing/feature snippets. | On outside production, off in production unless explicitly enabled. |
| `A6_SCALOGRAM_WORKERS` | Threads used by the PyWavelets fallback to generate CWT scalograms. | `min(4, CPU count)`. |
| `A6_SCALOGRAM_BATCH_ROWS` | Rows (window × channel) per ptwt batch. | `256`. |
| `A6_SCALOGRAM_DEVICE` | ptwt device: `auto`, `cpu`, or `cuda`. | `auto`. |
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
