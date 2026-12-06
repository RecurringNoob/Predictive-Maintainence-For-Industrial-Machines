"""Feature engineering shared by training and inference.

Lives in its own module so the fitted Pipeline can be unpickled by the API
(pickle stores the function by import path: ml.features.add_features).
"""
import numpy as np
import pandas as pd

TYPE_ENCODING = {"L": 0, "M": 1, "H": 2}

RAW_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Append physically meaningful features to the 6 raw columns.

    temp_diff : process - air temperature (K)  -> heat dissipation
    power_w   : torque * angular speed (W)      -> power failure
    strain    : tool wear * torque (min*Nm)     -> overstrain
    """
    out = df[RAW_COLUMNS].copy()
    out["temp_diff"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["power_w"] = out["Torque [Nm]"] * out["Rotational speed [rpm]"] * 2 * np.pi / 60
    out["strain"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    return out
