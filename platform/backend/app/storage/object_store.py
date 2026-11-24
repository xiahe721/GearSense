from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

from app.config import settings
from app.storage.uri import path_from_uri

def enabled() -> bool:
    return bool(settings.object_storage_url and settings.object_storage_access_key and settings.object_storage_secret_key)

def client():
    if not enabled(): raise RuntimeError("object storage is not configured")
    import boto3
    return boto3.client("s3", endpoint_url=settings.object_storage_url, aws_access_key_id=settings.object_storage_access_key, aws_secret_access_key=settings.object_storage_secret_key, region_name="us-east-1")

def presigned_put(key: str, content_type: str = "application/octet-stream") -> str:
    storage = client()
    try:
        storage.head_bucket(Bucket=settings.object_storage_bucket)
    except Exception:
        storage.create_bucket(Bucket=settings.object_storage_bucket)
    return storage.generate_presigned_url("put_object", Params={"Bucket": settings.object_storage_bucket, "Key": key}, ExpiresIn=3600)


def ensure_bucket() -> None:
    storage = client()
    try:
        storage.head_bucket(Bucket=settings.object_storage_bucket)
    except Exception:
        storage.create_bucket(Bucket=settings.object_storage_bucket)


def upload_file(source: Path, key: str, content_type: str = "application/octet-stream") -> str:
    ensure_bucket()
    client().upload_file(str(source), settings.object_storage_bucket, key, ExtraArgs={"ContentType": content_type})
    return f"s3://{settings.object_storage_bucket}/{key}"

def download(key: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    client().download_file(settings.object_storage_bucket, key, str(destination))

def key_from_uri(uri: str) -> str:
    parsed = urlparse(uri)
    return parsed.path.lstrip("/")


def download_uri(uri: str, destination: Path) -> None:
    parsed = urlparse(uri)
    if parsed.scheme == "file":
        source = path_from_uri(uri)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
        return
    if parsed.scheme == "s3":
        bucket = parsed.netloc or settings.object_storage_bucket
        key = parsed.path.lstrip("/")
        destination.parent.mkdir(parents=True, exist_ok=True)
        client().download_file(bucket, key, str(destination))
        return
    raise ValueError(f"不支持的模型文件 URI: {uri}")


def delete_uri(uri: str) -> None:
    """Delete one object-store artifact; local files are left to the caller."""
    parsed = urlparse(uri)
    if parsed.scheme == "s3":
        bucket = parsed.netloc or settings.object_storage_bucket
        client().delete_object(Bucket=bucket, Key=parsed.path.lstrip("/"))
