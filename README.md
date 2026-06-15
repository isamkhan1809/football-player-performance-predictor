<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,8,12,14,20&height=200&section=header&text=Football%20Player%20Performance%20Predictor&fontSize=40&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=StatsBomb%20Open%20Data%20%7C%20Scikit-learn%20%7C%20Next-Season%20Prediction&descAlignY=60&descAlign=50" width="100%"/>

</div>

<div align="center">

[![Typing SVG](https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=22&duration=3000&pause=800&color=9333EA&center=true&vCenter=true&multiline=false&repeat=true&width=700&lines=Football+Player+Performance+Predictor;StatsBomb+Open+Data+%7C+Scikit-learn;Goals+%7C+Assists+%7C+xG+%E2%80%94+Next+Season+Prediction;Random+Forest+%7C+Gradient+Boosting+%7C+Ridge+Regression)](https://git.io/typing-svg)

</div>

<div align="center">

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-7c3aed?style=flat-square)

</div>

---

## ◈ Overview

<table><tr><td>

Predict a football player's next-season goal output using ensemble machine learning trained on historical performance statistics. Supports **StatsBomb open data** (auto-fetched) with a local sample dataset fallback. Separate models are trained per position group (FW/MF/DF/GK) with feature engineering tailored to each role.

</td></tr></table>

---

## ◈ Features

- **Position-aware modelling** — separate feature sets and models for FW, MF, DF, GK
- **Ensemble prediction** — Linear Regression, Ridge, Random Forest, Gradient Boosting averaged
- **Confidence intervals** — 95% CI from cross-model standard deviation
- **Similar player lookup** — KNN cosine similarity to find comparable players
- **Feature importance** — Random Forest importance per position group
- **StatsBomb integration** — auto-fetches open data from GitHub, falls back to local CSV
- **3-tab Streamlit app** — Predict | Explore Data | Model Performance

---

## ◈ Models

| Model | Type | Notes |
|:---|:---|:---|
| Linear Regression | Baseline | Fast, interpretable |
| Ridge Regression | Regularised | Handles multicollinearity |
| Random Forest | Ensemble | Feature importance + non-linear |
| Gradient Boosting | Ensemble | Best predictive accuracy |

---

## ◈ Feature Engineering

| Feature | Description |
|:---|:---|
| `age_squared` | Non-linear age curve (peak ~27, decline after) |
| `minutes_ratio` | Fitness proxy (minutes / max possible) |
| `goal_contribution_per90` | (Goals + Assists) per 90 mins |
| `xg_overperformance` | Goals minus expected goals (finishing quality) |

---

## ◈ Quick Start

```bash
git clone https://github.com/isamkhan1809/football-player-performance-predictor
cd football-player-performance-predictor
pip install -r requirements.txt
streamlit run streamlit_app.py
```

---

## ◈ Data Sources

- **StatsBomb Open Data** — [github.com/statsbomb/open-data](https://github.com/statsbomb/open-data) (auto-loaded)
- **Local sample CSV** — `data/sample_players.csv` — 50+ player-seasons with realistic stats

---

## ◈ Tech Stack

<div align="center">

<a href="https://python.org"><img src="https://skillicons.dev/icons?i=python&theme=dark" width="48"/></a>

![scikit-learn](https://img.shields.io/badge/Random%20Forest-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![scikit-learn](https://img.shields.io/badge/Gradient%20Boosting-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit%20Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly%20Charts-3F4F75?style=flat-square&logo=plotly&logoColor=white)

</div>

---

<div align="center">

*"Data doesn't lie — xG doesn't either."*

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,8,12,14,20&height=120&section=footer&animation=fadeIn" width="100%"/>

</div>
