import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from model.data_loader import load_dataset, load_statsbomb_open_data
from model.features import POSITION_FEATURES, get_feature_columns, create_features, split_by_position
from model.predictor import PlayerPredictor
from model.evaluator import cross_validate_all, plot_actual_vs_predicted

st.set_page_config(page_title="Football Player Performance Predictor", layout="wide", page_icon="⚽")

st.markdown("""
<style>
    .stApp { background-color: #0d1117; color: #c9d1d9; }
    .metric-card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 1rem; }
    h1, h2, h3 { color: #9333ea; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    try:
        return load_statsbomb_open_data()
    except Exception:
        return load_dataset()


@st.cache_resource
def get_trained_predictor(df):
    predictor = PlayerPredictor()
    predictor.train(df)
    return predictor


df = load_data()
predictor = get_trained_predictor(df)

st.title("⚽ Football Player Performance Predictor")
st.markdown("*Predict next-season goal output using ensemble ML models trained on player statistics.*")

tab1, tab2, tab3 = st.tabs(["🎯 Predict", "📊 Explore Data", "🧪 Model Performance"])

# ── Tab 1: Predict ────────────────────────────────────────────────────────────
with tab1:
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Player Input")
        input_mode = st.radio("Input mode", ["Manual entry", "Select from dataset"], horizontal=True)

        if input_mode == "Select from dataset":
            players = df["player_name"].unique().tolist() if "player_name" in df.columns else []
            selected_player = st.selectbox("Select player", players)
            player_row = df[df["player_name"] == selected_player].iloc[-1].to_dict() if players else {}
            stats = player_row
        else:
            stats = {}
            position = st.selectbox("Position", ["FW", "MF", "DF", "GK"])
            stats["position_group"] = position
            stats["age"] = st.slider("Age", 17, 38, 24)
            stats["minutes_played"] = st.slider("Minutes Played", 0, 3600, 2500)

            feature_cols = get_feature_columns(position)
            defaults = {
                "goals": 10, "assists": 5, "shots_per90": 2.5, "key_passes_per90": 2.0,
                "xg_per90": 0.35, "xa_per90": 0.20, "progressive_carries_per90": 3.0,
                "dribbles_completed_per90": 1.2, "tackles_per90": 2.0,
                "interceptions_per90": 1.5, "pass_accuracy_pct": 82.0,
                "aerials_won_pct": 45.0, "yellow_cards": 3, "red_cards": 0,
            }
            for col in feature_cols:
                if col in defaults:
                    step = 0.1 if "per90" in col or "pct" in col or col in ("xg_per90", "xa_per90") else 1
                    stats[col] = st.number_input(col.replace("_", " ").title(), value=float(defaults.get(col, 0)), step=step)

        if st.button("🔮 Predict Next Season Goals", type="primary", use_container_width=True):
            if "position_group" not in stats and "position" in stats:
                stats["position_group"] = stats["position"]
            result = predictor.predict(stats)

            with col_right:
                st.subheader("Prediction Results")
                ens = result["ensemble_prediction"]
                ci = result["confidence_interval"]

                st.metric("Ensemble Prediction", f"{ens} goals", f"95% CI: {ci[0]} – {ci[1]}")

                if result["predictions"]:
                    fig = go.Figure(go.Bar(
                        x=list(result["predictions"].keys()),
                        y=list(result["predictions"].values()),
                        marker_color=["#9333ea", "#7c3aed", "#6d28d9", "#4f46e5"],
                    ))
                    fig.update_layout(
                        title="Per-Model Predictions", yaxis_title="Predicted Goals",
                        template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                        height=300,
                    )
                    st.plotly_chart(fig, use_container_width=True)

                if result["similar_players"]:
                    st.subheader("Similar Players")
                    for p in result["similar_players"]:
                        st.markdown(f"- {p}")

# ── Tab 2: Explore Data ───────────────────────────────────────────────────────
with tab2:
    st.subheader("Player Stats Explorer")

    col1, col2, col3 = st.columns(3)
    pos_filter = col1.multiselect("Position", df["position_group"].unique().tolist() if "position_group" in df.columns else ["FW", "MF", "DF", "GK"], default=None)
    league_filter = col2.multiselect("League", df["league"].unique().tolist() if "league" in df.columns else [])
    season_filter = col3.multiselect("Season", sorted(df["season"].unique().tolist()) if "season" in df.columns else [])

    filtered = df.copy()
    if pos_filter:
        filtered = filtered[filtered["position_group"].isin(pos_filter)]
    if league_filter:
        filtered = filtered[filtered["league"].isin(league_filter)]
    if season_filter:
        filtered = filtered[filtered["season"].isin(season_filter)]

    st.dataframe(filtered.head(50), use_container_width=True)

    col_a, col_b = st.columns(2)

    with col_a:
        if "goals" in filtered.columns and "position_group" in filtered.columns:
            fig = px.bar(
                filtered.groupby("position_group")["goals"].mean().reset_index(),
                x="position_group", y="goals", title="Avg Goals by Position",
                color="position_group", color_discrete_sequence=["#9333ea", "#7c3aed", "#6d28d9", "#4f46e5"],
                template="plotly_dark",
            )
            fig.update_layout(paper_bgcolor="#0d1117", plot_bgcolor="#0d1117")
            st.plotly_chart(fig, use_container_width=True)

    with col_b:
        if "age" in filtered.columns and "goals" in filtered.columns:
            fig = px.scatter(
                filtered, x="age", y="goals", color="position_group",
                title="Age vs Goals", template="plotly_dark",
                color_discrete_sequence=["#9333ea", "#7c3aed", "#6d28d9", "#4f46e5"],
            )
            fig.update_layout(paper_bgcolor="#0d1117", plot_bgcolor="#0d1117")
            st.plotly_chart(fig, use_container_width=True)

    numeric_df = filtered.select_dtypes(include=[np.number])
    if not numeric_df.empty:
        corr = numeric_df.corr()
        fig = px.imshow(corr, color_continuous_scale="Purples", title="Feature Correlation Heatmap", template="plotly_dark")
        fig.update_layout(paper_bgcolor="#0d1117")
        st.plotly_chart(fig, use_container_width=True)

# ── Tab 3: Model Performance ──────────────────────────────────────────────────
with tab3:
    st.subheader("Cross-Validation Results")
    cv_df = cross_validate_all(df, predictor)
    if not cv_df.empty:
        st.dataframe(cv_df, use_container_width=True)
    else:
        st.info("Not enough data for cross-validation per position group.")

    for pos in predictor.models:
        importance = predictor.get_feature_importance(pos)
        if importance:
            st.subheader(f"Feature Importance — {pos}")
            imp_df = pd.DataFrame({"feature": list(importance.keys()), "importance": list(importance.values())}).sort_values("importance", ascending=True)
            fig = go.Figure(go.Bar(x=imp_df["importance"], y=imp_df["feature"], orientation="h", marker_color="#9333ea"))
            fig.update_layout(template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#0d1117", height=300)
            st.plotly_chart(fig, use_container_width=True)
