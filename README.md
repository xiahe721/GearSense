# GearSense

GearSense is a web platform for exploring rotating-machinery datasets, configuring diagnostic model training, reviewing evaluations, registering models, and running predictions. Application code is under `platform/`; large datasets and generated artifacts belong outside the source checkout.

## Start Locally

Prerequisites: Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), Node.js 22, and npm.

In a terminal at the repository root, install the locked Python dependencies and start the API:

```bash
uv sync
A6_DATA_ROOT=../gearsense-data uv run uvicorn app.main:app --app-dir platform/backend --reload --port 8000
```

`A6_DATA_ROOT` is resolved relative to the repository root when it is a relative path. The example keeps generated data in a sibling directory. Omit the variable to use the development default, `../a6-data`.

In a second terminal:

```bash
cd platform/frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173/`. Vite forwards API and health requests to the backend on port 8000. The first local startup creates the development admin account `admin` with password `change-me`; set `A6_BOOTSTRAP_ADMIN_PASSWORD` before the first startup to use another password. Bootstrap only creates a missing account, so changing the environment variable later does not change an existing password.

Parquet import and preview require PyArrow. It is declared in the backend-specific dependency manifest but is not currently included in the root lock used by local setup and Docker builds; align the dependency manifests before relying on Parquet support in a published image.

The equivalent PowerShell environment setup is:

```powershell
$env:A6_DATA_ROOT = "../gearsense-data"
uv run uvicorn app.main:app --app-dir platform/backend --reload --port 8000
```

## Project Guides

- [Architecture](docs/architecture.md): service boundaries and data flow.
- [Frontend guide](docs/frontend.md): UI structure, API usage, and visual tokens.
- [Backend guide](docs/backend.md): API, persistence, storage, and training jobs.
- [Development guide](docs/development.md): conventions, configuration, migrations, and verification commands.
- [Run and deploy](docs/deployment.md): local setup, Compose deployment, operations, and production requirements.
- [Dataset format](docs/dataset-format.md): import layouts and supported source formats.
- [Compound fault route](docs/multilabel.md): MCC5 multi-label import, training, evaluation, and prediction.
- [New compound report reproduction](docs/new-compound-reproduction.md): 49-file HUST/mixed compound-label reproduction.
- [External data root](data/README.md): persistent data and artifact layout.
- [Research boundary](experiments/README.md): relationship between experiments and application code.

## Main Capabilities

- Dataset registration and exploration, including class and split summaries, signal previews, source-file inspection, and segment filtering.
- Browser upload and mapping flows for common signal-file formats.
- Persistent workflow and training-job records, progress reporting, cancellation, retries, and evaluation summaries.
- Model registration and online prediction.
- Role-based access for administrators, researchers, and viewers.

## Repository Shape

```text
platform/frontend/    React, TypeScript, Vite, and MDUI web application
platform/backend/     FastAPI service, persistence, data adapters, and ML code
platform/worker/      Redis/RQ worker entry point
infra/                Dockerfiles, Compose stack, and Nginx configuration
tests/backend/        Backend unit tests
docs/                 Architecture, development, dataset, and deployment guides
```

See [Run and deploy](docs/deployment.md) before exposing the application outside a development machine. The Compose file is a reference stack and requires deployment-specific secrets, networking, persistent storage, and upload endpoint configuration.
