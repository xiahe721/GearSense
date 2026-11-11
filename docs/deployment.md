# Run and Deploy

This guide covers local development and the repository's Docker Compose reference stack. The Compose file is useful for integration and staging, but needs the production networking and storage settings described below before public release.

## Local Development

Prerequisites: Python 3.11 or newer, uv, Node.js 22, and npm. Start the backend from the repository root:

```bash
uv sync
A6_DATA_ROOT=../gearsense-data uv run uvicorn app.main:app --app-dir platform/backend --reload --port 8000
```

Then start the frontend in another terminal:

```bash
cd platform/frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173/`. Vite proxies API and health requests to the backend. The API health check is `http://127.0.0.1:8000/health`.

The backend can use SQLite and a local single-thread training executor in development. If Redis is available, jobs use Redis/RQ instead. Browser uploads use the filesystem adapter unless all object-storage settings are configured.

For reproducible backend test and migration commands, see [Development](development.md).

## Compose Reference Stack

The Compose stack builds:

- `frontend`: static Vite output served by Nginx on host port `8080`; Nginx proxies browser API and health requests to the API service.
- `api`: FastAPI, PostgreSQL metadata, Redis job dispatch, a shared data-root mount, and MinIO-backed object storage.
- `worker`: RQ worker using the same database, Redis queue, data root, and MinIO configuration as the API.
- `postgres`: persistent application metadata database.
- `redis`: job queue and worker coordination.
- `minio`: S3-compatible upload and model-artifact storage, with its console published on host port `9001`.

The database and MinIO data use named Docker volumes. The configured data root is a host bind mount shared by the API and worker. Keep all three storage locations persistent.

### Configure the deployment

Create an untracked `.env` file at the repository root. The data-root value below is relative to the Compose project directory and keeps runtime data outside the source checkout:

```dotenv
A6_DATA_ROOT=../../gearsense-data
POSTGRES_PASSWORD=replace-with-a-long-random-secret
MINIO_ROOT_USER=gearsense
MINIO_ROOT_PASSWORD=replace-with-a-different-random-secret
A6_SECRET_KEY=replace-with-a-long-random-signing-key
A6_BOOTSTRAP_ADMIN_PASSWORD=replace-with-the-initial-admin-password
A6_SECRETS_KEY=replace-with-a-fernet-key
```

The sample values above are placeholders, not usable secrets. Set unique strong values before startup. Because the PostgreSQL password is embedded in a database URL, use a URL-safe value or encode reserved characters correctly. Compose currently includes convenience defaults for PostgreSQL, MinIO, token signing, and the first admin password; do not rely on them outside a disposable local environment. Keep `.env` out of version control and use a deployment secret manager for production.

`A6_SECRETS_KEY` encrypts the assistant API key saved from the admin page; generate one with `python -c "import base64,os;print(base64.urlsafe_b64encode(os.urandom(32)).decode())"`. Rotating it makes previously saved assistant keys unreadable, so re-enter the key afterwards. The assistant itself is configured from the admin page, not from this file.

The initial administrator username defaults to `admin`. The bootstrap password is applied only when the account is first created. Updating `.env` later does not change the existing account password. The application currently has no self-service password reset flow, so decide on an account recovery procedure before launch.

`A6_DATA_ROOT` controls the host side of the bind mount. Inside the containers the API and worker receive the same fixed data-root setting. Use a stable directory and do not move it without migrating its contents.

### Start services

Run from the repository root. The first phase gives the stateful dependencies time to start; the stack does not currently define container health checks for startup ordering.

```bash
docker compose -f infra/docker-compose.yml up -d postgres redis minio
docker compose -f infra/docker-compose.yml exec postgres pg_isready -U gearsense -d gearsense
docker compose -f infra/docker-compose.yml exec redis redis-cli ping
docker compose -f infra/docker-compose.yml up --build -d api worker frontend
docker compose -f infra/docker-compose.yml ps
```

Production mode applies pending Alembic migrations during API startup. Open `http://127.0.0.1:8080/` and sign in with `admin` and the value set for `A6_BOOTSTRAP_ADMIN_PASSWORD`. Confirm `http://127.0.0.1:8080/health` reports a healthy API.

Useful operations:

```bash
docker compose -f infra/docker-compose.yml logs -f api worker
docker compose -f infra/docker-compose.yml up --build -d api worker frontend
docker compose -f infra/docker-compose.yml down
```

`down` stops and removes containers but preserves named volumes and the host data directory. Avoid `down --volumes` for routine maintenance; it removes the named PostgreSQL and MinIO volumes.

## Production Requirements

The checked-in Compose configuration is a reference, not a hardened public deployment. Before exposing it:

1. Put the frontend behind a TLS-terminating reverse proxy and configure DNS, certificates, request limits, and access logging.
2. Replace every convenience credential and signing-key default. Restrict access to the MinIO console; do not expose PostgreSQL or Redis to the public network.
3. Configure persistent storage with capacity and permissions appropriate for large signal datasets and model artifacts. Back up the data root, PostgreSQL database, and MinIO bucket; test restoration.
4. Run the API and at least one RQ worker. Ensure both use the same database, Redis, data root, and object-store settings.
5. Set resource limits, upload-size and request-time limits, log retention, monitoring, and an update/rollback procedure for the deployment environment.
6. Review account provisioning, access roles, secret rotation, and account recovery before creating production users.
7. Align the root dependency lock with the backend dependency manifest. The backend manifest declares PyArrow, but the Dockerfiles currently install the root dependency set; include the Parquet engine in the built image if Parquet import or preview is part of the release.

### Browser upload endpoint constraint

The current Compose configuration sets the object-store endpoint to the internal service name `minio`. Upload sessions return presigned URLs for the browser to use directly, but a user's browser normally cannot resolve a Docker-only service name. The MinIO S3 API port is also not published by the current Compose file. Therefore, browser ZIP uploads through this reference stack will not work from outside the Docker network as configured.

Before relying on browser uploads in a public deployment, provide an S3 endpoint that is reachable from both the API/worker and the user's browser, or implement separate internal and public endpoint configuration and proxy the upload route. Ensure the public hostname, TLS, and signature host used by presigned URLs agree. Do not solve this by exposing the MinIO console broadly.

## Database and Migrations

In `A6_ENV=production`, API startup runs `alembic upgrade head`. For an explicitly managed migration window, run this from the repository root against the configured database before starting the new application version:

```bash
PYTHONPATH=platform/backend uv run alembic -c platform/backend/alembic.ini upgrade head
```

Take a database backup before schema changes and coordinate API and worker rollouts with the migration. Development mode creates missing tables directly and is not a substitute for production migrations.

## Backups and Updates

Back up the PostgreSQL database, the entire configured data root, and the MinIO bucket. Dataset files may live in the data root while model artifacts or direct uploads live in the bucket, so backing up only one location is incomplete. Retain backups outside the application host and verify restoration periodically.

To update, pull the intended source revision, rebuild the application images, and start the services with the Compose commands above. Review API and worker logs after migrations and verify health, login, a dataset detail request, and one queued job before directing normal traffic to the new release.

For service boundaries and storage responsibilities, see [Architecture](architecture.md), [Backend](backend.md), and [External Data Root](../data/README.md).
