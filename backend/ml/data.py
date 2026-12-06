"""Dataset loading and cleaning (AI4I 2020 predictive maintenance data)."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.features import RAW_COLUMNS, TYPE_ENCODING

DATA_PATH = Path(__file__).parent / "data" / "ai4i2020.csv"
TARGET = "Failure Type"
NO_FAIL = "No Failure"
RANDOM_FAIL = "Random Failures"


def load_clean(path: Path = DATA_PATH, verbose: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) with the 6 raw model inputs and the failure-type label.

    Dropped rows:
      * 'Random Failures' - injected at random in AI4I, so unpredictable by construction.
      * Target==1 but labelled 'No Failure' - contradictory labels (label noise).
    """
    df = pd.read_csv(path, encoding="utf-8-sig")
    n0 = len(df)
    df = df[df[TARGET] != RANDOM_FAIL]
    df = df[~((df["Target"] == 1) & (df[TARGET] == NO_FAIL))].reset_index(drop=True)
    df["Type"] = df["Type"].map(TYPE_ENCODING)
    if df["Type"].isna().any():
        raise ValueError("Unexpected machine Type values (expected L/M/H)")
    if verbose:
        print(f"Loaded {n0:,} rows -> {len(df):,} after cleaning ({(df[TARGET] != NO_FAIL).sum()} failures)")
    return df[RAW_COLUMNS], df[TARGET]


def split(X: pd.DataFrame, y: pd.Series, cfg: dict):
    """Stratified train/test split. Tuning and training both call this, so the held-out test rows are
    never seen by hyper-parameter search."""
    return train_test_split(X, y, test_size=cfg["test_size"], stratify=y, random_state=cfg["seed"])
