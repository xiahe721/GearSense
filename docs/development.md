# Development Guide

This guide describes the conventions for changing GearSense. For a first local startup, use the [repository README](../README.md); for deployment, use [Run and deploy](deployment.md).

## Change Boundaries

- Frontend behavior belongs in `platform/frontend/`. Keep API contracts in `src/api/client.ts`, appearance behavior in `src/appearance.ts`, and shared layout or visual rules in `src/styles.css`. Put a page's queries and view in `src/pages/<page>/`, reusable MDUI primitives in `src/components/`, and shell chrome in `src/shell/`; `src/App.tsx` should stay a thin composition root.
- HTTP endpoints belong in `platform/backend/app/api/v1/`. Keep public input and output shapes in `app/schemas/` and persistence definitions in `app/db/`.
- Put format parsing and normalized dataset operations in `app/datasets/` or `app/storage/`. Keep reusable signal transforms, features, training, and inference in `app/ml/`.
- Keep long-running training work in the job runner and worker path; do not perform a training run inside an API request handler.
- Experiments may use shared ML modules but application modules must not import from `experiments/`.

## Frontend Rules

Read [Frontend Guide](frontend.md) before changing shared layout or styles. In particular:

- Use the GearSense spacing variables and MDUI semantic color and shape variables. Do not add isolated palette values or a parallel token system for ordinary controls.
- Use the existing MDUI components and Recharts conventions. Keep repeated content scannable, avoid nested framed panels, and ensure state is understandable without color alone.
- Check loading, empty, error, and populated states. Keep tables and signal plots bounded, responsive, and labeled with units.
- Check desktop and mobile layouts when changing the shell, navigation, shared forms, grids, or cards. Respect reduced-motion and keyboard interaction.
- Keep new API calls typed and route them through the shared client helper. Do not duplicate bearer-token or error handling.

## Backend and Contract Rules

- Validate public input with Pydantic schemas and enforce permissions in the API, even when the UI hides a control.
- Keep the frontend TypeScript contract and backend Pydantic contract in sync. Include pagination, units, source identifiers, and failure details where the client needs them.
- Bound file previews and avoid loading unbounded user datasets into memory. Validate import roots and archive/file members before processing.
- Store durable dataset, workflow, job, model, and prediction metadata in the database. Put large signal files and model artifacts in configured storage.
- Keep training results reproducible: retain dataset version, split strategy, filters, feature and preprocessing choices, seed, model parameters, and evaluation results. Feature code is driven by `app/ml/dataset_spec.py` and registered in `app/ml/feature_registry.py`; when adding a feature family or channel role, extend `tests/backend/test_feature_pipeline.py` so feature names and extracted values stay aligned for small, A6, and wide channel layouts.
- Treat the in-process job executor as a development fallback. Production jobs require Redis/RQ and a worker sharing the API's storage and database configuration.

## Configuration and Data

Use environment variables for deployment-specific settings and secrets. Never commit real credentials, user data, uploaded datasets, model artifacts, database files, or generated caches. `A6_DATA_ROOT` defaults to `../a6-data` relative to the repository root; use a persistent location outside the source checkout for local and deployed runtime data.

Keep the root dependency lock and backend dependency manifest aligned. The Dockerfiles install from the root lock; PyArrow is declared in both so Parquet import and preview work in the built image.

The bootstrap admin is created only if the configured username does not exist. Set its password before first startup. Updating `A6_BOOTSTRAP_ADMIN_PASSWORD` after account creation does not rotate the stored password.

## Schema Migrations

Add a new Alembic revision for every production schema change; do not edit a revision that may already be deployed. Review generated operations before applying them, and consider both an empty database and an upgrade from the preceding schema.

To run migrations manually, run this from the repository root:

```bash
PYTHONPATH=platform/backend uv run alembic -c platform/backend/alembic.ini upgrade head
```

In production mode, API startup also applies pending revisions. Coordinate schema changes with API and worker releases so both processes can use the migrated schema.

## Verification Commands

Run from the repository root unless the command changes directory:

```bash
# Frontend type check and production bundle
cd platform/frontend
npm ci
npm run build

# Backend unit tests
cd ../..
PYTHONPATH=platform/backend uv run python -m unittest discover -s tests/backend -p 'test_*.py'
```

The frontend package currently defines a production build but no dedicated lint or browser-test script. Do not describe a build as having run those additional checks. For UI changes involving layout or interaction, inspect the affected pages at desktop and mobile widths in a browser.

For API changes, also verify the health endpoint, the authenticated request path affected by the change, and expected authorization failures. For data and training changes, use representative small fixtures and inspect split, metric, and artifact metadata.
