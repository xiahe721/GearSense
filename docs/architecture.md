# Architecture

`platform/` is the application boundary. FastAPI exposes versioned APIs,
workers execute training and ingestion jobs, SQLAlchemy stores metadata, and
the React frontend provides the workflow UI. Reusable ML code is owned by
`platform/backend/app/ml` so the deployed application has no dependency on
research-only directories.

Production uses PostgreSQL, Redis/RQ, and an external data root or S3-compatible
object storage. SQLite and a local worker fallback are supported for development.
