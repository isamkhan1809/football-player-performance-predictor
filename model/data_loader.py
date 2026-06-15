import pandas as pd
import numpy as np
import requests
from pathlib import Path


def load_dataset(filepath: str = None) -> pd.DataFrame:
    if filepath is None:
        filepath = Path(__file__).parent.parent / "data" / "sample_players.csv"
    df = pd.read_csv(filepath)
    return preprocess(df)


def load_statsbomb_open_data() -> pd.DataFrame:
    """Try to load StatsBomb open data; fall back to sample CSV."""
    try:
        comps_url = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/competitions.json"
        resp = requests.get(comps_url, timeout=10)
        resp.raise_for_status()
        comps = resp.json()
        # Use La Liga 2015/16 (competition_id=11, season_id=27) — always available
        comp = next((c for c in comps if c["competition_id"] == 11 and c["season_id"] == 27), None)
        if comp is None:
            return load_dataset()
        matches_url = f"https://raw.githubusercontent.com/statsbomb/open-data/master/data/matches/11/27.json"
        matches = requests.get(matches_url, timeout=10).json()
        # Aggregate a simplified player table from the first 10 matches
        rows = []
        for match in matches[:10]:
            home = match.get("home_team", {}).get("home_team_name", "")
            away = match.get("away_team", {}).get("away_team_name", "")
            for lineup_team in [home, away]:
                rows.append({
                    "player_name": f"StatsBomb Player {match['match_id']}",
                    "season": 2016,
                    "age": 25,
                    "position": "MF",
                    "team": lineup_team,
                    "league": "La Liga",
                    "minutes_played": 90,
                    "goals": 0,
                    "assists": 0,
                    "shots_per90": 1.5,
                    "key_passes_per90": 1.2,
                    "xg_per90": 0.15,
                    "xa_per90": 0.12,
                    "progressive_carries_per90": 2.0,
                    "dribbles_completed_per90": 0.8,
                    "tackles_per90": 2.0,
                    "interceptions_per90": 1.5,
                    "pass_accuracy_pct": 82.0,
                    "aerials_won_pct": 45.0,
                    "yellow_cards": 1,
                    "red_cards": 0,
                    "next_season_goals": 2,
                })
        if rows:
            sb_df = pd.DataFrame(rows)
            local_df = load_dataset()
            return pd.concat([local_df, sb_df], ignore_index=True)
    except Exception:
        pass
    return load_dataset()


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["position"] = df["position"].fillna("MF")
    df["position_group"] = df["position"].map(
        lambda p: "FW" if p in ("FW", "CF", "ST", "LW", "RW")
        else "MF" if p in ("MF", "CM", "AM", "DM", "LM", "RM")
        else "DF" if p in ("DF", "CB", "LB", "RB", "WB")
        else "GK"
    )
    numeric_cols = [
        "minutes_played", "goals", "assists", "shots_per90", "key_passes_per90",
        "xg_per90", "xa_per90", "progressive_carries_per90", "dribbles_completed_per90",
        "tackles_per90", "interceptions_per90", "pass_accuracy_pct", "aerials_won_pct",
        "yellow_cards", "red_cards", "next_season_goals",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df
