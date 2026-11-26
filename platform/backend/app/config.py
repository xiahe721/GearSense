from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    project_root: Path
    data_root: Path
    database_url: str
    redis_url: str
    environment: str
    object_storage_url: str | None
    object_storage_bucket: str
    object_storage_access_key: str | None
    object_storage_secret_key: str | None
    secret_key: str
    allowed_import_roots: tuple[Path, ...]
    admin_username: str
    admin_password: str
    assistant_model: str | None
    assistant_api_key: str | None
    assistant_base_url: str | None
    secrets_key: str | None
    custom_code_enabled: bool
    scalogram_workers: int
    scalogram_batch_rows: int
    scalogram_device: str

    @property
    def legacy_dataset_path(self) -> Path:
        """Return the bundled legacy dataset from the external data root."""
        return self.data_root / "datasets" / "dataset_clean"

    @classmethod
    def from_env(cls) -> "Settings":
        root = Path(__file__).resolve().parents[3]
        raw_root = Path(os.getenv("A6_DATA_ROOT", "../a6-data")).expanduser()
        data_root = raw_root if raw_root.is_absolute() else (root / raw_root).resolve()
        raw_allowed = os.getenv("A6_ALLOWED_IMPORT_ROOTS", str(data_root))
        allowed = tuple((root / Path(p.strip())).resolve() if not Path(p.strip()).is_absolute() else Path(p.strip()).resolve() for p in raw_allowed.split(",") if p.strip())
        environment = os.getenv("A6_ENV", "development")
        raw_custom = os.getenv("A6_CUSTOM_CODE_ENABLED")
        custom_code_enabled = (
            raw_custom.lower() in {"1", "true", "yes", "on"}
            if raw_custom is not None
            else environment != "production"
        )
        default_workers = min(4, os.cpu_count() or 1)
        try:
            scalogram_workers = max(1, int(os.getenv("A6_SCALOGRAM_WORKERS", str(default_workers))))
        except ValueError:
            scalogram_workers = default_workers
        try:
            scalogram_batch_rows = max(1, int(os.getenv("A6_SCALOGRAM_BATCH_ROWS", "256")))
        except ValueError:
            scalogram_batch_rows = 256
        scalogram_device = os.getenv("A6_SCALOGRAM_DEVICE", "auto").strip().lower() or "auto"
        return cls(root, data_root, os.getenv("A6_DATABASE_URL", f"sqlite:///{data_root / 'gearsense.sqlite3'}"), os.getenv("A6_REDIS_URL", "redis://localhost:6379/0"), environment, os.getenv("A6_OBJECT_STORAGE_URL") or None, os.getenv("A6_OBJECT_STORAGE_BUCKET", "gearsense"), os.getenv("A6_OBJECT_STORAGE_ACCESS_KEY") or None, os.getenv("A6_OBJECT_STORAGE_SECRET_KEY") or None, os.getenv("A6_SECRET_KEY", "development-secret"), allowed or (data_root,), os.getenv("A6_BOOTSTRAP_ADMIN_USERNAME", "admin"), os.getenv("A6_BOOTSTRAP_ADMIN_PASSWORD", "change-me"), os.getenv("A6_ASSISTANT_MODEL") or None, os.getenv("A6_ASSISTANT_API_KEY") or None, os.getenv("A6_ASSISTANT_BASE_URL") or None, os.getenv("A6_SECRETS_KEY") or None, custom_code_enabled, scalogram_workers, scalogram_batch_rows, scalogram_device)

    def ensure_dirs(self) -> None:
        for part in ("datasets", "uploads", "artifacts/runs", "artifacts/models", "cache", "logs"):
            (self.data_root / part).mkdir(parents=True, exist_ok=True)


settings = Settings.from_env()
