import pandas as pd
import numpy as np

POSITION_FEATURES = {
    "FW": ["goals", "assists", "shots_per90", "xg_per90", "xa_per90",
           "dribbles_completed_per90", "progressive_carries_per90", "minutes_played"],
    "MF": ["assists", "key_passes_per90", "xa_per90", "progressive_carries_per90",
           "pass_accuracy_pct", "goals", "dribbles_completed_per90", "minutes_played"],
    "DF": ["tackles_per90", "interceptions_per90", "aerials_won_pct",
           "pass_accuracy_pct", "minutes_played", "goals"],
    "GK": ["pass_accuracy_pct", "aerials_won_pct", "minutes_played"],
}

ALL_FEATURE_COLS = [
    "goals", "assists", "shots_per90", "key_passes_per90", "xg_per90", "xa_per90",
    "progressive_carries_per90", "dribbles_completed_per90", "tackles_per90",
    "interceptions_per90", "pass_accuracy_pct", "aerials_won_pct",
    "minutes_played", "age", "yellow_cards",
    "age_squared", "minutes_ratio", "goal_contribution_per90", "xg_overperformance",
]


def get_feature_columns(position_group: str) -> list[str]:
    return POSITION_FEATURES.get(position_group, POSITION_FEATURES["MF"])


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["age_squared"] = df["age"] ** 2
    max_minutes = df["minutes_played"].max() if df["minutes_played"].max() > 0 else 3240
    df["minutes_ratio"] = df["minutes_played"] / max_minutes
    df["goal_contribution_per90"] = (
        (df["goals"] + df["assists"]) / (df["minutes_played"] / 90 + 1e-6)
    ).clip(0, 10)
    df["xg_overperformance"] = df["goals"] - df["xg_per90"] * (df["minutes_played"] / 90)
    return df


def split_by_position(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    groups = {}
    for pos in ["FW", "MF", "DF", "GK"]:
        subset = df[df["position_group"] == pos].copy()
        if not subset.empty:
            groups[pos] = create_features(subset)
    return groups
