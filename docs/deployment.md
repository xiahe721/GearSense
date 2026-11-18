# Run and Deploy

This guide covers local development and the Compose stack used for a single-server deployment. The same source runs in both places; development substitutes infrastructure with in-process fallbacks instead of maintaining a separate dev build.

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

The application reads environment variables from the process only; it does not load `.env` automatically. Use `uvicorn --env-file .env` or export the variables before starting. `A6_DATA_ROOT` is resolved relative to the repository root when relative, and defaults to `../a6-data`.

Local fallbacks are chosen at runtime:

- No `A6_DATABASE_URL`: SQLite under the data root, with `create_all` instead of Alembic.
- No reachable Redis: training jobs run in a one-thread executor inside the API process. If Redis becomes reachable but no worker is running, jobs stay queued.
- No object-storage settings: uploads and artifacts use the filesystem under the data root.
- `.env`-style secrets are absent: development signing key and `admin`/`change-me` bootstrap account are used.

For reproducible backend test and migration commands, see [Development](development.md).

## Compose Stack

A single-server deployment runs five services:

- `frontend`: static Vite output served by Nginx, published on host port `8233`; Nginx proxies browser API and health requests to the API service.
- `api`: FastAPI, PostgreSQL metadata, Redis job dispatch, and the shared data-root mount.
- `worker`: RQ worker using the same database, Redis queue, data root, and token-signing key as the API. It reserves an NVIDIA GPU when one is available.
- `postgres`: persistent application metadata database.
- `redis`: job queue and worker coordination.

Uploads and training artifacts are stored on the shared data root through the filesystem adapter. This stack does not run MinIO or any other S3 service; object storage remains optional and must be configured externally if it is needed. The data root, the PostgreSQL volume, and any external object store are the persistent locations.

### Configure the deployment

Create an untracked environment file inside `infra/`. Compose reads `infra/.env` automatically because `infra/` is the project directory:

```bash
cp infra/.env.example infra/.env
chmod 600 infra/.env
```

Fill in real values:

```dotenv
A6_DATA_ROOT=/srv/gearsense-data
POSTGRES_PASSWORD=replace-with-a-url-safe-random-secret
A6_SECRET_KEY=replace-with-a-long-random-signing-key
A6_BOOTSTRAP_ADMIN_USERNAME=admin
A6_BOOTSTRAP_ADMIN_PASSWORD=replace-with-the-initial-admin-password
A6_SECRETS_KEY=replace-with-a-fernet-key
```

Use an absolute `A6_DATA_ROOT` on the host, start with an empty dedicated directory, and keep it outside the source checkout. A relative value is resolved against the `infra/` project directory, not the shell's current directory. Inside the containers both the API and worker receive `/srv/a6-data`.

If you keep the file at the repository root instead, pass it explicitly to every command with `--env-file .env`. The data-root path is still resolved relative to the `infra/` project directory.

The values above are placeholders. The Compose file requires `POSTGRES_PASSWORD`, `A6_SECRET_KEY`, `A6_BOOTSTRAP_ADMIN_PASSWORD`, and `A6_SECRETS_KEY`; startup fails with a message when one is missing. Because the PostgreSQL password is embedded in a database URL, use a URL-safe value. `A6_SECRETS_KEY` encrypts the assistant API key saved from the admin page; generate it with `python -c "import base64,os;print(base64.urlsafe_b64encode(os.urandom(32)).decode())"`. Rotating it makes previously saved assistant keys unreadable, so re-enter the key afterwards. The assistant itself is configured from the admin page, not from this file.

The bootstrap password is applied only when the account is first created. Updating `infra/.env` later does not change the existing account password. The application currently has no self-service password reset flow, so decide on an account recovery procedure before launch.

### GPU access

The worker reserves all NVIDIA GPUs:

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: all
          capabilities: [gpu]
```

Prerequisites on the host are the NVIDIA driver and the NVIDIA Container Toolkit (`nvidia-container-runtime`); no CUDA base image is required because the PyTorch wheel bundles its CUDA libraries. Verify GPU visibility after startup:

```bash
docker compose -f infra/docker-compose.yml exec worker \
  uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Remove the `deploy` block from the worker when the host has no GPU; training then runs on CPU and is substantially slower. The API performs CNN prediction on CPU; add the same block to the `api` service if that path needs the GPU.

### Start services

Run from the repository root. Health checks gate startup: the API waits for PostgreSQL and Redis, the worker waits for a healthy API, and Nginx waits for a healthy API.

```bash
docker compose -f infra/docker-compose.yml up -d --build
docker compose -f infra/docker-compose.yml ps
curl -fsS http://127.0.0.1:8233/health
```

Production mode applies pending Alembic migrations during API startup. Open `http://127.0.0.1:8233/` and sign in with the configured administrator username and `A6_BOOTSTRAP_ADMIN_PASSWORD`. The first startup creates the account, and seeds the bundled legacy dataset when it is present under the data root and the database is empty.

Useful operations:

```bash
docker compose -f infra/docker-compose.yml logs -f api worker frontend
docker compose -f infra/docker-compose.yml up --build -d
docker compose -f infra/docker-compose.yml down
```

`down` stops and removes containers but preserves the named PostgreSQL volume and the host data directory. Avoid `down --volumes` for routine maintenance; it removes the PostgreSQL volume.

### Uploads

Browser uploads use the filesystem adapter: `POST /api/v1/datasets/upload-sessions` returns an API-relative URL and the browser PUTs the archive to that route. Nginx accepts bodies up to 4 GB (`client_max_body_size 4096m`); adjust it and the API/worker disk capacity together. Keep `proxy_request_buffering off` so large archives stream to the API instead of being spooled twice.

Server-side imports are restricted by `A6_ALLOWED_IMPORT_ROOTS`, which defaults to `/srv/a6-data` inside the container. To import from other host directories, bind-mount them and extend that variable.

Only if an external S3-compatible service is used, set `A6_OBJECT_STORAGE_URL`, `A6_OBJECT_STORAGE_ACCESS_KEY`, and `A6_OBJECT_STORAGE_SECRET_KEY` on both the API and worker. Upload sessions then return presigned URLs, so the endpoint must be reachable from the user's browser with a matching public hostname and signature host. The current Compose stack leaves these values empty, so uploads and artifacts stay on the filesystem.

## Production Requirements

The checked-in Compose configuration is a reference for a single host, not a hardened public deployment. Before exposing it:

1. Put the published port behind a TLS-terminating reverse proxy and configure DNS, certificates, request limits, and access logging. Bind `8233` to a private interface or restrict it with a firewall; it is published on `0.0.0.0` for an external proxy or directly for a local test.
2. Replace every placeholder credential and signing key. Do not expose PostgreSQL or Redis to the public network.
3. Configure persistent storage with capacity and permissions appropriate for large signal datasets, uploads, and model artifacts. Back up the data root and the PostgreSQL database; test restoration.
4. Run the API and at least one RQ worker. Ensure both use the same database, Redis, data root, token-signing key, and optional object-store settings.
5. Set resource limits, upload-size and request-time limits, log retention, monitoring, and an update/rollback procedure for the deployment environment.
6. Review account provisioning, access roles, secret rotation, and account recovery before creating production users.
7. Keep the root dependency lock aligned with the backend manifest. PyArrow is now declared in both and installed in the image, so Parquet import and preview work in the built container.

## Database and Migrations

In `A6_ENV=production`, API startup runs `alembic upgrade head`. For an explicitly managed migration window, run this from the repository root against the configured database before starting the new application version:

```bash
PYTHONPATH=platform/backend uv run alembic -c platform/backend/alembic.ini upgrade head
```

Take a database backup before schema changes and coordinate API and worker rollouts with the migration. Development mode creates missing tables directly and is not a substitute for production migrations.

## Backups and Updates

Back up the PostgreSQL database and the entire configured data root (datasets, uploads, caches, and training artifacts). If an external object store is enabled, back up its bucket as well. Retain backups outside the application host and verify restoration periodically.

To update, pull the intended source revision, rebuild the application images, and start the services with the Compose commands above. Review API and worker logs after migrations and verify health, login, a dataset detail request, one browser upload, and one queued job before directing normal traffic to the new release.

For service boundaries and storage responsibilities, see [Architecture](architecture.md), [Backend](backend.md), and [External Data Root](../data/README.md).
