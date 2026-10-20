# Deployment

Use `infra/docker-compose.yml` for the reference deployment. Mount
`/srv/a6-data` into the API and worker containers. The frontend only receives
metadata and previews; workers access the large data files directly.

For local development, keep the data root outside the repository, for example
`/home/ryan/Projects/a6-data`. The bundled legacy dataset is stored at
`/home/ryan/Projects/a6-data/datasets/dataset_clean` and is handled through the
same external dataset root and catalog as uploaded or mounted datasets. No
dataset directory is required in the repository checkout.

Production startup runs the Alembic migrations under
`platform/backend/migrations`. To migrate manually before starting services:

```bash
PYTHONPATH=platform/backend uv run alembic -c platform/backend/alembic.ini upgrade head
```

Browser uploads use the filesystem adapter by default. Set
`A6_OBJECT_STORAGE_URL`, `A6_OBJECT_STORAGE_BUCKET`,
`A6_OBJECT_STORAGE_ACCESS_KEY`, and `A6_OBJECT_STORAGE_SECRET_KEY` to enable
the S3-compatible adapter. The Compose deployment includes MinIO for this
mode; the API returns a presigned PUT URL and only receives the small completion
request.

When object storage is enabled, trained model artifacts are uploaded to the same
bucket. Online prediction downloads and caches registered artifacts on demand.
