import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .features import POSITION_FEATURES, create_features, get_feature_columns


class PlayerPredictor:
    def __init__(self):
        self.models: dict[str, dict] = {}
        self.scalers: dict[str, StandardScaler] = {}
        self.knn_models: dict[str, NearestNeighbors] = {}
        self.position_dfs: dict[str, pd.DataFrame] = {}
        self.is_trained = False

    def train(self, df: pd.DataFrame, target_col: str = "next_season_goals") -> dict:
        from .features import split_by_position
        df = create_features(df)
        position_groups = split_by_position(df)
        results = {}

        for pos, pos_df in position_groups.items():
            feature_cols = get_feature_columns(pos)
            valid_cols = [c for c in feature_cols if c in pos_df.columns]
            extra = ["age_squared", "minutes_ratio", "goal_contribution_per90", "xg_overperformance"]
            for c in extra:
                if c in pos_df.columns and c not in valid_cols:
                    valid_cols.append(c)

            if target_col not in pos_df.columns or len(pos_df) < 5:
                continue

            X = pos_df[valid_cols].fillna(0).values
            y = pos_df[target_col].values

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            self.scalers[pos] = scaler

            estimators = {
                "Linear Regression": LinearRegression(),
                "Ridge": Ridge(alpha=1.0),
                "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
                "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
            }

            pos_results = {}
            trained = {}
            for name, model in estimators.items():
                try:
                    cv_scores = cross_val_score(model, X_scaled, y, cv=min(5, len(X)), scoring="neg_mean_absolute_error")
                    model.fit(X_scaled, y)
                    trained[name] = model
                    pos_results[name] = {"mae": float(-cv_scores.mean()), "std": float(cv_scores.std())}
                except Exception:
                    pass

            self.models[pos] = trained
            self.position_dfs[pos] = pos_df.copy()

            # KNN for similar players
            knn = NearestNeighbors(n_neighbors=min(4, len(X)), metric="cosine")
            knn.fit(X_scaled)
            self.knn_models[pos] = (knn, valid_cols, pos_df["player_name"].values if "player_name" in pos_df.columns else [])

            results[pos] = pos_results

        self.is_trained = True
        return results

    def predict(self, player_stats: dict) -> dict:
        pos_group = player_stats.get("position_group", "FW")
        if pos_group not in self.models:
            pos_group = list(self.models.keys())[0] if self.models else "FW"

        row = pd.DataFrame([player_stats])
        row = create_features(row)

        feature_cols = get_feature_columns(pos_group)
        extra = ["age_squared", "minutes_ratio", "goal_contribution_per90", "xg_overperformance"]
        valid_cols = [c for c in feature_cols + extra if c in row.columns]

        X = row[valid_cols].fillna(0).values
        if pos_group in self.scalers:
            X = self.scalers[pos_group].transform(X)

        predictions = {}
        for name, model in self.models.get(pos_group, {}).items():
            try:
                pred = float(model.predict(X)[0])
                predictions[name] = max(0, round(pred, 1))
            except Exception:
                pass

        if not predictions:
            return {"predictions": {}, "ensemble_prediction": 0.0, "confidence_interval": (0, 0), "similar_players": []}

        ensemble = round(float(np.mean(list(predictions.values()))), 1)
        std = float(np.std(list(predictions.values())))
        ci = (max(0, round(ensemble - 1.96 * std, 1)), round(ensemble + 1.96 * std, 1))

        similar = []
        if pos_group in self.knn_models:
            knn, knn_cols, names = self.knn_models[pos_group]
            knn_valid = [c for c in knn_cols if c in row.columns]
            Xk = row[knn_valid].fillna(0).values
            if pos_group in self.scalers:
                Xk = self.scalers[pos_group].transform(Xk)
            try:
                _, indices = knn.kneighbors(Xk)
                similar = [str(names[i]) for i in indices[0] if i < len(names)]
            except Exception:
                pass

        return {
            "predictions": predictions,
            "ensemble_prediction": ensemble,
            "confidence_interval": ci,
            "similar_players": similar,
        }

    def get_feature_importance(self, position: str) -> dict:
        model = self.models.get(position, {}).get("Random Forest")
        if model is None or not hasattr(model, "feature_importances_"):
            return {}
        cols = get_feature_columns(position)
        extra = ["age_squared", "minutes_ratio", "goal_contribution_per90", "xg_overperformance"]
        all_cols = cols + [c for c in extra if c not in cols]
        n = len(model.feature_importances_)
        return {all_cols[i]: float(model.feature_importances_[i]) for i in range(min(n, len(all_cols)))}

    def save_models(self, path: str = "./saved_models.pkl") -> None:
        with open(path, "wb") as f:
            pickle.dump({"models": self.models, "scalers": self.scalers,
                         "knn_models": self.knn_models, "position_dfs": self.position_dfs}, f)

    def load_models(self, path: str = "./saved_models.pkl") -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.models = data["models"]
        self.scalers = data["scalers"]
        self.knn_models = data["knn_models"]
        self.position_dfs = data.get("position_dfs", {})
        self.is_trained = True
