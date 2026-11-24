# Architecture

GearSense is a single web application backed by a versioned FastAPI API. The frontend owns user interaction and visualization; the API validates requests, enforces access, manages metadata, and coordinates dataset and model operations. Training runs in a worker process in the reference deployment.

## Runtime Shape

```mermaid
flowchart LR
    Browser[Browser]
    Web[Frontend: React + Vite or Nginx]
    API[FastAPI API]
    DB[(SQLite in development / PostgreSQL in Compose)]
    Queue[(Redis + RQ)]
    Worker[Training worker]
    Data[(Persistent data root)]
    Objects[(S3-compatible object storage, optional)]

    Browser --> Web
    Web -->|/api/v1 and /health| API
    API --> DB
    API --> Queue
    API --> Data
    API --> Objects
    Worker --> Queue
    Worker --> DB
    Worker --> Data
    Worker --> Objects
```

The production Compose stack uses Nginx to serve the built frontend and proxy API and health requests to FastAPI. In development, Vite serves the frontend and proxies those requests to the local API. The browser API base defaults to the same origin; set `VITE_API_URL` only when the API is intentionally hosted separately.

## Source Boundaries

| Area | Responsibility |
| --- | --- |
| `platform/frontend/src/App.tsx` | Session gate, route selection, page composition, and assistant proposal hand-off. |
| `platform/frontend/src/shell/` | Application chrome: desktop and mobile navigation, top bars, theme and account menus. |
| `platform/frontend/src/app/` | Navigation table, display formatters, and the session hook. |
| `platform/frontend/src/pages/` | One directory per page; each page owns its queries, local state, and view markup. The training wizard lives under `pages/workflow/`. |
| `platform/frontend/src/components/` | Shared MDUI primitives such as panel, notice, select bridge, record actions, and insights. |
| `platform/frontend/src/features/` | Focused slices: the analysis assistant and evaluation views. |
| `platform/frontend/src/api/client.ts` | API types, bearer-token attachment, request errors, and upload helpers. |
| `platform/frontend/src/appearance.ts` | Theme and color-preset persistence and MDUI initialization. |
| `platform/frontend/src/styles.css` | Layout rules, responsive behavior, spacing tokens, and component styling. |
| `platform/backend/app/main.py` | FastAPI construction, startup lifecycle, middleware, router registration, health route, and optional built-frontend mount. |
| `platform/backend/app/api/v1/` | Versioned HTTP routes: parse the request, enforce access, delegate to one service call. |
| `platform/backend/app/services/` | Use cases shared by routes, the worker, and future assistant tools. |
| `platform/backend/app/contracts/` | `PlanV2` (the versioned training plan) and the v1 legacy shape used only for old records. |
| `platform/backend/app/ml/plan_resolver.py` | The single resolver shared by preview, submit, training, and prediction. |
| `platform/backend/app/ml/splits.py` | One file/group-aware split engine for every route. |
| `platform/backend/app/custom_code/` | AST guard and bounded sandbox for user preprocessing/feature snippets. |
| `platform/backend/app/capabilities.py` | What one dataset supports, with availability, reasons, and defaults. |
| `platform/backend/app/assistant/` | Optional analysis assistant: read-only tools, one event stream, no writes. |
| `platform/backend/app/errors.py` | `DomainError`: an HTTP error that also carries a stable `code`. |
| `platform/backend/app/schemas/` | Pydantic request and response shapes. |
| `platform/backend/app/db/` | SQLAlchemy models, sessions, and database setup. |
| `platform/backend/app/datasets/` and `app/storage/` | File-format adapters (one reader per suffix), manifests, filesystem access, and object storage. |
| `platform/backend/app/ml/` | Dataset specs, feature registry, preprocessing, feature pipeline, and one module per training route. |
| `platform/backend/app/jobs/` and `platform/worker/` | Queue integration, job execution, and worker process entry point. |
| `infra/` | Container builds, Compose services, and Nginx routing. |

Backend modules follow one dependency direction: routes → services → domain (`ml/`, `datasets/`, `storage/`) → platform (`db/`, `config.py`). Domain modules never import FastAPI, a database session, or a router, so a use case can also run from the worker, a test, or an experiment.

Three registries are the intended extension points:

- `app/datasets/adapters/readers.py` — a new source format is a reader registered for its suffixes.
- `app/ml/trainers/` — a new training route is a module exposing `(config, artifact_dir, progress, cancel)` and registered in `TRAINERS`; `app/ml/training.py` re-exports `train_ml` / `train_cnn` as the stable façade.
- `app/services/` and `app/capabilities.py` — a new workflow step or assistant tool asks what a dataset supports, then calls an existing service instead of reimplementing a rule.

Each page view lives in its own module under `platform/frontend/src/pages/`; `App.tsx` only resolves the session, chooses the page, and hands cross-page actions to it. Shared presentational primitives belong in `components/`, page-independent features in `features/`, and application chrome in `shell/`. Keep edits localized to the owning page and shared helpers; extract a component or module when it establishes a useful boundary or removes meaningful duplication. Experiments should call shared ML modules where practical and must not become runtime imports of the deployed application.

## Main Data Flows

### Dataset registration and exploration

The dataset API lists registered versions and reads their manifests. Import adapters inspect an upload or mounted directory, probe supported files, produce a preview, and normalize mapped signal data. The manifest captures the source, classes, channel definitions, segment inventory, split information, and validation results. Dataset detail and signal endpoints provide bounded information for browser charts and tables; large signal files stay in the configured data root or object storage.

### Training and evaluation

The workflow API stores the selected dataset version and training configuration. The job API persists a job record before dispatch and rejects feature requests the dataset cannot support. In development, an in-process executor is used if Redis is unavailable. In production, job dispatch requires Redis/RQ and a worker consuming the same queue. The worker loads the job and dataset, resolves the feature spec against the dataset's channel roles and sampling rate, calls shared ML code, updates progress and status, and writes run artifacts to persistent storage. Evaluation output and the resolved feature spec are stored on the job and rendered by the Jobs page.

### Model registration and prediction

Registering a completed run creates a model record linked to its job and artifact URI. The prediction API resolves the selected model artifact, loads or downloads it into the model cache, rebuilds features from the artifact's stored feature spec, validates the input channel count, runs inference, and stores the prediction result. Artifacts without a feature spec are rejected rather than guessed from the current dataset.

## Persistence

The database stores users, dataset-version metadata, workflows, jobs, registered models, and prediction records. SQLite is convenient for local development; the reference Compose deployment uses PostgreSQL. Alembic migrations define the production schema.

`A6_DATA_ROOT` holds filesystem-backed datasets, upload state, caches, and training artifacts. S3-compatible storage is an optional adapter used by browser uploads and model artifacts; the reference Compose stack leaves it unset and stores uploads and artifacts under the data root. API and worker processes must share the same database, queue, data root, and object-storage configuration.

For detailed component conventions, see [Frontend](frontend.md), [Backend](backend.md), and [Development](development.md). Runtime setup is in [Run and deploy](deployment.md).
