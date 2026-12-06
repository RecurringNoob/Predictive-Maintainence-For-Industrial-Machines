"""Unit tests for ml.features.add_features (shared by training and inference)."""
import numpy as np
import pandas as pd
import pytest

from ml.features import RAW_COLUMNS, add_features


def row(**kw) -> pd.DataFrame:
    base = {"Type": 1, "Air temperature [K]": 300.0, "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": 1500.0, "Torque [Nm]": 40.0, "Tool wear [min]": 100.0}
    base.update(kw)
    return pd.DataFrame([base])


def test_engineered_values_are_exact():
    out = add_features(row())
    assert out["temp_diff"].iloc[0] == pytest.approx(10.0)
    assert out["power_w"].iloc[0] == pytest.approx(40.0 * 1500.0 * 2 * np.pi / 60)   # ~6283.19 W
    assert out["strain"].iloc[0] == pytest.approx(100.0 * 40.0)


def test_raw_columns_preserved_and_new_ones_appended():
    out = add_features(row())
    assert list(out.columns) == RAW_COLUMNS + ["temp_diff", "power_w", "strain"]


def test_does_not_mutate_input():
    df = row()
    before = df.copy()
    add_features(df)
    pd.testing.assert_frame_equal(df, before)


def test_vectorised_over_many_rows():
    df = pd.concat([row(), row(**{"Torque [Nm]": 60.0}), row(**{"Tool wear [min]": 0.0})], ignore_index=True)
    out = add_features(df)
    assert out["strain"].tolist() == pytest.approx([4000.0, 6000.0, 0.0])


def test_extra_columns_are_dropped():
    df = row().assign(junk=1)
    assert "junk" not in add_features(df).columns


def test_missing_column_raises():
    with pytest.raises(KeyError):
        add_features(row().drop(columns=["Torque [Nm]"]))


def test_zero_rpm_gives_zero_power_not_nan():
    assert add_features(row(**{"Rotational speed [rpm]": 0.0}))["power_w"].iloc[0] == 0.0
