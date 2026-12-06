"""
Shared pytest fixtures.

* A real (but tiny) FailureRiskModel is trained once per session on the committed AI4I data, so
  the tests exercise the same code path as production instead of pickled MagicMocks.
* The API tests use an in-memory SQLite database (aiosqlite); TimescaleDB-specific DDL is skipped.
"""
from unittest.mock import MagicMock, patch

import joblib
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sklearn.ensemble import RandomForestClassifier
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from database import Base, get_db
from ml.data import load_clean
from ml.model import FailureRiskModel
from ml.pipeline import build_pipeline

TEST_DB_URL = "sqlite+aiosqlite:///:memory:"
THRESHOLD = 0.12


def tiny_forest(seed: int = 0) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=60, class_weight="balanced", min_samples_leaf=2,
                                  max_features=0.5, random_state=seed, n_jobs=-1)


@pytest.fixture(scope="session")
def dataset():
    return load_clean(verbose=False)


@pytest.fixture(scope="session")
def risk_model(dataset) -> FailureRiskModel:
    X, y = dataset
    return FailureRiskModel.fit(build_pipeline(tiny_forest()), X, y, threshold=THRESHOLD, calibrate=True, folds=3)


@pytest.fixture(scope="session")
def model_path(risk_model, tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("ml") / "predictive_maintenance.pkl"
    joblib.dump(risk_model, path)
    return str(path)


@pytest_asyncio.fixture
async def db_session():
    engine = create_async_engine(TEST_DB_URL, echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as session:
        yield session

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture
async def async_client(db_session, model_path):
    """HTTP client wired to the real FastAPI app with the DB overridden and a real tiny model loaded.
    The lifespan (and therefore the IoT scheduler) is not run, so the ML service is initialised here."""
    from services.ml_service import init_ml_service

    init_ml_service(model_path)
    with patch("services.iot_poller.create_scheduler", return_value=MagicMock()):
        from main import app

        app.dependency_overrides[get_db] = lambda: db_session
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            yield client
        app.dependency_overrides.clear()
