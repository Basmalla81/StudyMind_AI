"""Engine / session setup. Set DATABASE_URL in the environment (or .env)."""
import logging
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from .models import Base

logger = logging.getLogger(__name__)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SQLITE_URL = f"sqlite:///{(_PROJECT_ROOT / 'studymind.db').as_posix()}"
_DEFAULT_PG_URL = "postgresql+psycopg2://postgres:postgres@localhost:5432/studymind"


def _make_engine(url: str):
    kwargs: dict = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(url, **kwargs)


_env_url = os.getenv("DATABASE_URL", "").strip()
if _env_url:
    DATABASE_URL = _env_url
    engine = _make_engine(DATABASE_URL)
else:
    # Try local PostgreSQL if psycopg2 is available and reachable; otherwise fall back to local SQLite
    # so the server and frontend work out of the box without requiring PostgreSQL setup.
    _pg_ok = False
    try:
        _pg_engine = _make_engine(_DEFAULT_PG_URL)
        with _pg_engine.connect() as _conn:
            _conn.execute(text("SELECT 1"))
        DATABASE_URL = _DEFAULT_PG_URL
        engine = _pg_engine
        _pg_ok = True
    except Exception:
        pass
    if not _pg_ok:
        DATABASE_URL = _SQLITE_URL
        engine = _make_engine(DATABASE_URL)
        logger.info("PostgreSQL not configured/running; using local SQLite database at %s", _PROJECT_ROOT / "studymind.db")

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db() -> None:
    """Create all tables (use schema.sql or Alembic in production)."""
    Base.metadata.create_all(engine)


def get_db():
    """FastAPI dependency:  db: Session = Depends(get_db)"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
