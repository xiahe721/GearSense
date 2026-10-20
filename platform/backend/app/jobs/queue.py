from __future__ import annotations
import threading
from concurrent.futures import ThreadPoolExecutor
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gearsense-worker")
_events: dict[str, threading.Event] = {}
def event(job_id: str): return _events.setdefault(job_id, threading.Event())
def enqueue(job_id: str):
    try:
        from redis import Redis
        from rq import Queue
        client = Redis.from_url(__import__('app.config', fromlist=['settings']).settings.redis_url); client.ping(); Queue("gearsense", connection=client).enqueue("app.jobs.runner.run", job_id, job_timeout="24h"); return "redis"
    except Exception:
        if __import__('app.config', fromlist=['settings']).settings.environment == "production":
            raise RuntimeError("Redis worker queue is unavailable in production")
        from app.jobs.runner import run
        _executor.submit(run, job_id); return "local"
