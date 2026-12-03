"""
database.py — SQLite engine, WAL/FK pragmas, and SQLAlchemy 2.0 session factory.

What this file does:
    Initializes profile-isolated SQLite engines (`db/fedshield_dev101.db` or
    `db/fedshield_research_v1.db`), configures SQLite WAL journaling and foreign-key
    enforcement on every DB connection, creates tables declaratively, and exposes
    transactional context helpers plus FastAPI session dependency utilities.

Overall design:
    - Guarantees parent directories exist before opening SQLite connections.
    - Attaches `PRAGMA foreign_keys=ON` and `PRAGMA journal_mode=WAL` automatically via
      SQLAlchemy `connect` event listener for every connection.
    - Uses `check_same_thread=False` safely for local FastAPI uvicorn handling while
      relying on short-lived request-scoped SQLAlchemy `Session` instances.

Elements:
    create_sqlite_engine(sqlite_url) -> Engine
    create_session_factory(engine) -> sessionmaker[Session]
    init_db(engine) -> None
    session_scope(session_factory) -> Iterator[Session]

Final output:
    Ready SQLAlchemy `Engine` and `sessionmaker` configured for local CPU operation.
"""

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from shared.db_models import Base


def _configure_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
    """
    Enable SQLite foreign-key constraints and WAL mode when a connection opens.

    Use: Prevents orphaned foreign keys and reduces read/write contention under FastAPI + UI.
    How it works: Executes `PRAGMA foreign_keys=ON`, `WAL`, and `NORMAL` sync via cursor.
    Concepts: SQLite connection lifecycle PRAGMA enforcement.
    Places used: Registered on `Engine` connect events in `create_sqlite_engine()`.
    Output: Before: raw DBAPI SQLite connection. After: PRAGMA-hardened connection.
    """
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA temp_store=MEMORY")
    cursor.execute("PRAGMA cache_size=-32768")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.close()


def create_sqlite_engine(sqlite_url: str, echo: bool = False) -> Engine:
    """
    Create a configured SQLAlchemy 2.0 SQLite `Engine` and ensure parent folder exists.

    Use: Central factory for file-backed profile DBs and temporary test DBs.
    How it works: Extracts filesystem path when not `:memory:`, calls `mkdir(parents=True)`,
                  creates SQLAlchemy engine with `future=True` and `check_same_thread=False`,
                  and hooks `_configure_sqlite_pragmas`.
    Concepts: Zero-infrastructure local relational persistence.
    Places used: `db/seed.py`, `backend/app/main.py`, evaluation runners, test fixtures.
    Output: Before: SQLite URL string. After: initialized SQLAlchemy `Engine`.
    """
    if sqlite_url.startswith("sqlite:///") and ":memory:" not in sqlite_url:
        db_path = Path(sqlite_url.replace("sqlite:///", "", 1))
        db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        sqlite_url,
        echo=echo,
        future=True,
        connect_args={"check_same_thread": False},
    )
    event.listen(engine, "connect", _configure_sqlite_pragmas)
    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """
    Create a SQLAlchemy 2.0 `sessionmaker` bound to `engine`.

    Use: Produces explicit non-autocommit sessions with `expire_on_commit=False`.
    How it works: Configures `sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)`.
    Concepts: Safe DTO/service object inspection after commit.
    Places used: `backend/app/main.py`, `db/seed.py`, evaluation scripts, tests.
    Output: Before: `Engine`. After: configured `sessionmaker[Session]`.
    """
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """
    Materialize all declarative tables and indexes defined on `shared.db_models.Base`.

    Use: Idempotently initializes fresh or empty SQLite databases.
    How it works: Calls `Base.metadata.create_all(bind=engine)`.
    Concepts: Idempotent declarative DDL creation.
    Places used: `db/seed.py`, `backend/app/main.py` lifespan, test setups.
    Output: Before: empty DB file. After: populated FedShield schema.
    """
    Base.metadata.create_all(bind=engine)


@contextmanager
def session_scope(session_factory: sessionmaker[Session]) -> Iterator[Session]:
    """
    Provide a transactional unit-of-work context manager with rollback-on-exception.

    Use: Keeps non-FastAPI CLI/seeder/eval database operations atomic and leak-free.
    How it works: Opens session, yields it, commits on clean exit, rolls back on exception, closes.
    Concepts: Unit-of-work transactional resource management.
    Places used: `db/seed.py`, `evaluation/live_eval.py`, `evaluation/ingest_results.py`, tests.
    Output: Before: session factory. After: committed/closed session scope.
    """
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
