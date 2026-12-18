"""user/db.py — Sync SQLAlchemy session for BaseHandler.process() methods.
Handlers run in threads (via listen()), so they use sync sessions."""
import os
from contextlib import contextmanager
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from package.app.settings import settings

_DSN = (
    f"postgresql+psycopg2://{settings.POSTGRES_USER}:{settings.POSTGRES_PASSWORD}"
    f"@{settings.POSTGRES_HOST}:{settings.POSTGRES_PORT}/{settings.POSTGRES_DB}"
)

def _env_int(name: str, default: int, minimum: int = 0) -> int:
    try:
        return max(minimum, int(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return max(minimum, default)


_engine = create_engine(
    _DSN,
    pool_pre_ping=True,
    pool_size=_env_int("DB_POOL_SIZE", 5, 1),
    max_overflow=_env_int("DB_MAX_OVERFLOW", 10),
    pool_timeout=_env_int("DB_POOL_TIMEOUT_SECONDS", 30, 1),
)
_SessionLocal = sessionmaker(bind=_engine, autocommit=False, autoflush=False)


@contextmanager
def get_sync_session() -> Session:
    db = _SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
