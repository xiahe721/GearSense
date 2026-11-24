from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from sqlalchemy import select

from app.api.v1 import admin, assistant, auth, datasets, jobs, models, predictions, users, workflows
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
            datasets_service.backfill_missing_segments(db)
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
    assistant.router,
    admin.router,
):
    app.include_router(router, prefix="/api/v1")


@app.get("/health")
def health():
    return {"status": "ok", "service": "gearsense-api"}


class SPAStaticFiles(StaticFiles):
    """Serve the built SPA and fall back to index.html for client-side routes.

    Mirrors the ``try_files ... /index.html`` rule in the Nginx config, so deep
    links such as ``/datasets?dataset=...`` work when FastAPI serves the build.
    """

    async def get_response(self, path: str, scope):
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code != 404:
                raise
            return await super().get_response("index.html", scope)


frontend = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if frontend.exists():
    app.mount("/", SPAStaticFiles(directory=frontend, html=True), name="frontend")
