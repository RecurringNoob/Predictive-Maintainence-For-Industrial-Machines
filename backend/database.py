from collections.abc import AsyncGenerator
import logging
from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase
from config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

_is_sqlite = settings.database_url.startswith("sqlite")

if _is_sqlite:
    from sqlalchemy.pool import StaticPool
    engine = create_async_engine(
        settings.database_url,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        echo=False,
    )
else:
    engine = create_async_engine(
        settings.database_url,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=20,
        echo=False,
    )

AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    pass


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


def add_missing_columns(sync_conn) -> list[str]:
    """Add NULLABLE columns that exist in the ORM models but not yet in the database.

    Base.metadata.create_all() only creates missing TABLES, never alters existing ones, so databases created
    before a column was introduced (e.g. predictions.alert) would break. This small idempotent step covers
    that case for both PostgreSQL and SQLite without needing Alembic. Returns the columns it added.
    """
    insp = inspect(sync_conn)
    added: list[str] = []
    for table in Base.metadata.sorted_tables:
        if not insp.has_table(table.name):
            continue
        existing = {c["name"] for c in insp.get_columns(table.name)}
        for col in table.columns:
            if col.name in existing:
                continue
            if not col.nullable:
                logger.warning("Column %s.%s is missing and NOT NULL: add it with a real migration.", table.name, col.name)
                continue
            prep = sync_conn.dialect.identifier_preparer
            ddl = f"ALTER TABLE {prep.quote(table.name)} ADD COLUMN {prep.quote(col.name)} {col.type.compile(dialect=sync_conn.dialect)}"
            sync_conn.execute(text(ddl))
            added.append(f"{table.name}.{col.name}")
    return added


async def init_db() -> None:
    """Create tables on startup. TimescaleDB is used when available (self-hosted
    PostgreSQL), and silently skipped on managed databases like Neon that don't
    support it. Plain PostgreSQL works fine for typical sensor ingestion volumes.
    """

    # Step 1: Create all ORM tables — own transaction, auto-commits on exit.
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        added = await conn.run_sync(add_missing_columns)
    if added:
        logger.info("Added missing columns: %s", ", ".join(added))
    logger.info("ORM tables created / confirmed.")

    # Step 2: TimescaleDB — isolated connection so a failure here cannot
    # poison the connection used for indexes below.
    if not _is_sqlite:
        async with engine.connect() as conn:
            try:
                await conn.execute(
                    text("CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;")
                )
                await conn.execute(
                    text(
                        "SELECT create_hypertable('sensor_readings', 'recorded_at', "
                        "if_not_exists => TRUE);"
                    )
                )
                await conn.commit()
                logger.info("TimescaleDB hypertable enabled for sensor_readings.")
            except Exception as exc:
                await conn.rollback()  # clear the aborted transaction before closing
                logger.info(
                    "TimescaleDB not available (%s). "
                    "Continuing with standard PostgreSQL.",
                    exc,
                )

    # Step 3: Plain indexes — fresh connection, always clean state.
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS idx_sensor_readings_recorded_at "
                "ON sensor_readings (recorded_at DESC);"
            )
        )
        await conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS idx_predictions_predicted_at "
                "ON predictions (predicted_at DESC);"
            )
        )
    logger.info("Database tables and indexes ready.")