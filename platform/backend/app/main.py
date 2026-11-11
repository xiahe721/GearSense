from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select

from app.api.v1 import auth, datasets, jobs, models, predictions, users, workflows
from app.config import settings
from app.db.models import User
from app.db.session import SessionLocal, init_db
from app.errors import install as install_error_handlers
from app.services import datasets as datasets_service
from app.services import jobs as jobs_service


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.ensure_dirs()
    init_db()
    with SessionLocal() as db:
        auth.bootstrap(db)
        admin = db.scalar(select(User).where(User.username == settings.admin_username))
        if admin:
            datasets_service.seed_legacy(db, admin.id)
            datasets_service.normalize_legacy(db)
        jobs_service.recover_stale_jobs(db)
    yield


app = FastAPI(title="GearSense Diagnosis Platform", version="0.1.0", lifespan=lifespan)
install_error_handlers(app)
app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

for router in (
    auth.router,
    users.router,
    datasets.router,
    datasets.version_router,
    workflows.router,
    jobs.router,
    jobs.run_router,
    models.router,
    predictions.router,
):
    app.include_router(router, prefix="/api/v1")


@app.get("/health")
def health():
    return {"status": "ok", "service": "gearsense-api"}


frontend = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if frontend.exists():
    app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
