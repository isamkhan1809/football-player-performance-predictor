import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score


def evaluate_models(predictions: dict, actuals: np.ndarray) -> dict:
    results = {}
    for model_name, preds in predictions.items():
        preds_arr = np.array(preds)
        results[model_name] = {
            "mae": round(mean_absolute_error(actuals, preds_arr), 3),
            "rmse": round(np.sqrt(mean_squared_error(actuals, preds_arr)), 3),
            "r2": round(r2_score(actuals, preds_arr), 3),
        }
    return results


def cross_validate_all(df: pd.DataFrame, predictor) -> pd.DataFrame:
    from .features import split_by_position, get_feature_columns, create_features
    from sklearn.linear_model import Ridge
    rows = []
    df = create_features(df)
    for pos, pos_df in split_by_position(df).items():
        if "next_season_goals" not in pos_df.columns or len(pos_df) < 5:
            continue
        cols = get_feature_columns(pos)
        valid = [c for c in cols if c in pos_df.columns]
        X = pos_df[valid].fillna(0).values
        y = pos_df["next_season_goals"].values
        try:
            scores = cross_val_score(Ridge(), X, y, cv=min(5, len(X)), scoring="neg_mean_absolute_error")
            rows.append({"position": pos, "model": "Ridge (CV)", "mae": round(-scores.mean(), 3), "std": round(scores.std(), 3)})
        except Exception:
            pass
    return pd.DataFrame(rows)


def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "Model") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_true, y=y_pred, mode="markers",
        marker=dict(color="#9333ea", size=8, opacity=0.7),
        name="Predictions",
    ))
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    fig.add_trace(go.Scatter(
        x=[min_val, max_val], y=[min_val, max_val],
        mode="lines", line=dict(color="#6d28d9", dash="dash"), name="Perfect Prediction",
    ))
    fig.update_layout(
        title=f"{model_name} — Actual vs Predicted Goals",
        xaxis_title="Actual Goals", yaxis_title="Predicted Goals",
        template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
    )
    return fig


def residual_plot(y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    residuals = np.array(y_pred) - np.array(y_true)
    fig = go.Figure(go.Scatter(
        x=y_pred, y=residuals, mode="markers",
        marker=dict(color="#7c3aed", size=7, opacity=0.7),
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="#9333ea")
    fig.update_layout(
        title="Residual Plot", xaxis_title="Predicted", yaxis_title="Residual",
        template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
    )
    return fig
