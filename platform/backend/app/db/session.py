from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from app.config import settings

class Base(DeclarativeBase): pass
connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

def init_db() -> None:
    from app.db import models  # noqa: F401
    if settings.environment == "production":
        from alembic import command
        from alembic.config import Config
        config = Config(str(settings.project_root / "platform" / "backend" / "alembic.ini"))
        config.set_main_option("script_location", str(settings.project_root / "platform" / "backend" / "migrations"))
        tables = set(inspect(engine).get_table_names())
        version = None
        if "alembic_version" in tables:
            with engine.connect() as connection:
                version = connection.execute(text("SELECT version_num FROM alembic_version LIMIT 1")).scalar()
        if version is None and tables & {"users", "dataset_versions", "jobs", "workflows", "registered_models", "predictions"}:
            Base.metadata.create_all(engine)
            inspector = inspect(engine)
            if "jobs" in inspector.get_table_names() and "cancel_requested" not in {column["name"] for column in inspector.get_columns("jobs")}:
                with engine.begin() as connection:
                    connection.execute(text("ALTER TABLE jobs ADD COLUMN cancel_requested BOOLEAN DEFAULT FALSE"))
            if "registered_models" in inspector.get_table_names() and "ux_registered_models_job_id" not in {index["name"] for index in inspector.get_indexes("registered_models")}:
                with engine.begin() as connection:
                    connection.execute(text("CREATE UNIQUE INDEX ux_registered_models_job_id ON registered_models (job_id)"))
            command.stamp(config, "head")
            return
        command.upgrade(config, "head")
        return
    Base.metadata.create_all(engine)
    inspector = inspect(engine)
    if "jobs" in inspector.get_table_names():
        columns = {column["name"] for column in inspector.get_columns("jobs")}
        if "cancel_requested" not in columns:
            with engine.begin() as connection:
                connection.execute(text("ALTER TABLE jobs ADD COLUMN cancel_requested BOOLEAN DEFAULT FALSE"))

def get_db():
    session = SessionLocal()
    try: yield session
    finally: session.close()
