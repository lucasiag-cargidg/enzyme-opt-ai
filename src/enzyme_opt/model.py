"""Yield prediction models with honest cross-validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES


def candidate_models() -> dict:
    return {
        "Ridge (baseline)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RandomForest": RandomForestRegressor(
            n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
    }


def evaluate(df: pd.DataFrame, cv: int = 5) -> pd.DataFrame:
    X, y = df[FEATURES].values, df["yield_pct"].values
    rows = []
    for name, model in candidate_models().items():
        r2 = cross_val_score(model, X, y, cv=cv, scoring="r2")
        mae = -cross_val_score(model, X, y, cv=cv,
                                scoring="neg_mean_absolute_error")
        rows.append({"model": name, "cv_r2_mean": r2.mean(),
                     "cv_r2_std": r2.std(), "cv_mae_pct": mae.mean()})
    return pd.DataFrame(rows).sort_values("cv_r2_mean", ascending=False)


def train_best(df: pd.DataFrame):
    """Train the best model by CV R2; return (model, name, importances)."""
    scores = evaluate(df)
    best_name = scores.iloc[0]["model"]
    model = candidate_models()[best_name]
    model.fit(df[FEATURES].values, df["yield_pct"].values)
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = pd.Series(model.feature_importances_, index=FEATURES)
        importances = importances.sort_values(ascending=False)
    return model, best_name, importances, scores
