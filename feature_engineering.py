"""Shared feature engineering for model training and API inference."""
import pandas as pd

FEATURE_COLUMNS = [
    "occupancy",
    "arrivals",
    "visitors",
    "departures",
    "occupancy_ratio",
    "arrival_pressure",
    "projected_occupancy",
]


def create_features(data: pd.DataFrame) -> pd.DataFrame:
    """Build the same seven model features from raw parking observations.

    arrival_pressure is deliberately defined as arrivals + visitors (a count),
    not the normalized value stored in the source CSV. This ensures training
    and API inference use the same definition.
    """
    required = ["occupancy", "arrivals", "visitors", "departures"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")

    df = data.copy()
    df["occupancy_ratio"] = df["occupancy"] / 100.0
    df["arrival_pressure"] = df["arrivals"] + df["visitors"]
    df["projected_occupancy"] = (
        df["occupancy"] + df["arrivals"] + df["visitors"] - df["departures"]
    )
    return df[FEATURE_COLUMNS]
