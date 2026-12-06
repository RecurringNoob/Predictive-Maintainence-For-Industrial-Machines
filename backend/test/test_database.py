"""add_missing_columns(): the lightweight migration that lets old databases gain the new risk columns."""
from sqlalchemy import create_engine, inspect, text

from database import add_missing_columns

OLD_PREDICTIONS = """CREATE TABLE predictions (
    id INTEGER PRIMARY KEY, reading_id INTEGER NOT NULL, predicted_at DATETIME,
    failure_type VARCHAR(64) NOT NULL, confidence FLOAT, model_version VARCHAR(16) NOT NULL)"""
NEW_COLS = {"predictions.failure_probability", "predictions.alert", "predictions.tool_wear_advisory"}


def legacy_engine():
    eng = create_engine("sqlite://")
    with eng.begin() as c:
        c.execute(text(OLD_PREDICTIONS))
        c.execute(text("INSERT INTO predictions (reading_id, failure_type, confidence, model_version) VALUES (1, 'No Failure', 0.9, 'v1')"))
    return eng


def test_adds_new_columns_and_preserves_existing_rows():
    eng = legacy_engine()
    with eng.begin() as conn:
        assert set(add_missing_columns(conn)) == NEW_COLS
    with eng.connect() as conn:
        cols = {c["name"] for c in inspect(conn).get_columns("predictions")}
        assert {"failure_probability", "alert", "tool_wear_advisory"} <= cols
        row = conn.execute(text("SELECT failure_type, confidence, failure_probability, alert FROM predictions")).one()
        assert tuple(row) == ("No Failure", 0.9, None, None)       # old data intact, new fields NULL


def test_is_idempotent():
    eng = legacy_engine()
    with eng.begin() as conn:
        add_missing_columns(conn)
    with eng.begin() as conn:
        assert add_missing_columns(conn) == []


def test_missing_tables_are_left_to_create_all():
    with create_engine("sqlite://").begin() as conn:
        assert add_missing_columns(conn) == []


def test_new_columns_are_writable_after_migration():
    eng = legacy_engine()
    with eng.begin() as conn:
        add_missing_columns(conn)
        conn.execute(text("INSERT INTO predictions (reading_id, failure_type, confidence, model_version, failure_probability, alert, tool_wear_advisory) "
                          "VALUES (2, 'Power Failure', 0.9, 'v1', 0.93, 1, 0)"))
        assert conn.execute(text("SELECT alert FROM predictions WHERE reading_id = 2")).scalar() == 1
