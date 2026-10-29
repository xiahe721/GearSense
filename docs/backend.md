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

Login returns a bearer token signed with `A6_SECRET_KEY`; the current token format is an application-specific signed token, not a standards-based OAuth or JWT implementation. Password hashes use PBKDF2-HMAC-SHA256. Authenticated routes depend on `current_user`, and role-restricted routes use `require_roles`.

Current roles are `admin`, `researcher`, and `viewer`. Keep authorization checks on the backend even when the frontend hides an action. The bootstrap account is created only when its configured username is absent; changing bootstrap environment values does not update an existing account.

## Persistence and Storage

SQLAlchemy models in `app/db/models.py` represent users, immutable dataset versions, workflows, jobs, registered models, and predictions. `app/db/session.py` owns the engine and session factory. Alembic revisions under `migrations/versions/` define production schema evolution. Development initializes missing tables directly; `A6_ENV=production` runs Alembic during API startup.

`A6_DATA_ROOT` is the shared filesystem store for datasets, upload sessions, caches, logs, and training artifacts. `app/storage/filesystem.py` builds dataset manifests and validates mounted import locations against `A6_ALLOWED_IMPORT_ROOTS`. `app/storage/object_store.py` implements the optional S3-compatible adapter used for presigned uploads and model artifacts. Keep storage URIs explicit so filesystem and object-store records can be resolved correctly.

`app/datasets/adapters.py` probes and reads mapped CSV, TXT, Parquet, MATLAB, and NumPy inputs and prepares normalized datasets. The dataset source-file API separately previews JSON text. Keep previews bounded and validate paths and archive members before reading user-provided content.

## Training Jobs

The workflow and job APIs persist the configuration and job record before dispatch. `app/jobs/queue.py` sends production jobs to the Redis/RQ queue. The development environment can fall back to a one-thread in-process executor when Redis is unavailable; that fallback is not durable and must not be used for production workload. `platform/worker/worker_entrypoint.py` runs the RQ worker, and `app/jobs/runner.py` executes the selected training implementation, persists progress/results, handles cancellation, and writes artifacts.

The API and worker must use the same database, Redis queue, data root, and object-storage settings. Production must run at least one worker; scaling API containers does not execute queued work by itself.

ML code is shared under `app/ml/`, including feature extraction, preprocessing, split logic, classical model training, and CNN/wavelet paths. When changing an evaluation or feature contract, preserve the configuration and result metadata needed to reproduce and interpret a run.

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
| `A6_OBJECT_STORAGE_URL` | S3-compatible endpoint. | Disabled when unset. |
| `A6_OBJECT_STORAGE_BUCKET` | Bucket for uploads and model artifacts. | `gearsense`. |
| `A6_OBJECT_STORAGE_ACCESS_KEY`, `A6_OBJECT_STORAGE_SECRET_KEY` | Object-store credentials. | Object storage stays disabled until configured together with the endpoint. |

Configuration is read once when the application modules load. Set environment variables before starting the API and worker, and keep their relevant values identical across processes.

The repository has both a root `pyproject.toml`/`uv.lock` and a backend-specific `platform/backend/pyproject.toml`. The Dockerfiles currently install from the root manifest, while the backend manifest additionally declares PyArrow. Keep these dependency definitions aligned before publishing if Parquet support is required; otherwise a built image may not have the Parquet reader used by the import and preview code.

## Database Changes

Never rewrite an Alembic revision that may have been applied. Add a new revision under `migrations/versions/`, inspect its upgrade and downgrade operations, and ensure it works with both an empty database and the supported upgrade path. Production startup applies pending revisions automatically; for controlled operations, follow the commands in [Run and deploy](deployment.md).

See [Development](development.md) for the backend verification command and [Dataset format](dataset-format.md) for import contracts.
