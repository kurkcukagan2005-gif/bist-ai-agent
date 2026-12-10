from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score


def build_classifier(random_state: int = 42) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=200,
        learning_rate=0.03,
        num_leaves=15,
        subsample_for_bin=5000,
        random_state=random_state,
        verbose=-1,
    )


def run_walk_forward(
    df: pd.DataFrame,
    feature_cols: list[str],
    train_days: int = 504,
    test_days: int = 63,
    step_days: int = 63,
) -> pd.DataFrame:
    """Gelecek sızıntısı olmadan kayan pencere walk-forward metriklerini üretir."""
    labeled = df.dropna(subset=["target"]).sort_index()
    unique_dates = np.sort(labeled.index.unique())
    results: list[dict] = []

    start_idx = 0
    while start_idx + train_days + test_days <= len(unique_dates):
        train_dates = unique_dates[start_idx : start_idx + train_days]
        test_dates = unique_dates[
            start_idx + train_days : start_idx + train_days + test_days
        ]

        tr = labeled[labeled.index.isin(train_dates)]
        te = labeled[labeled.index.isin(test_dates)]

        if tr["target"].nunique() < 2 or te["target"].nunique() < 2:
            start_idx += step_days
            continue

        clf = build_classifier()
        clf.fit(tr[feature_cols], tr["target"])
        probs = clf.predict_proba(te[feature_cols])[:, 1]

        results.append(
            {
                "test_start": str(pd.Timestamp(test_dates[0]).date()),
                "test_end": str(pd.Timestamp(test_dates[-1]).date()),
                "rows": int(len(te)),
                "roc_auc": round(float(roc_auc_score(te["target"], probs)), 4),
                "brier": round(float(brier_score_loss(te["target"], probs)), 4),
            }
        )
        start_idx += step_days

    return pd.DataFrame(results)


def train_latest_model(
    df: pd.DataFrame,
    feature_cols: list[str],
    recent_years: int = 3,
) -> LGBMClassifier:
    """Son dönem etiketli verisiyle canlı tahmin modelini eğitir."""
    labeled = df.dropna(subset=["target"]).sort_index()
    if not labeled.empty and recent_years > 0:
        cutoff_date = labeled.index.max() - pd.DateOffset(years=recent_years)
        recent = labeled[labeled.index >= cutoff_date]
        if len(recent) >= 200 and recent["target"].nunique() >= 2:
            labeled = recent

    clf = build_classifier()
    clf.fit(labeled[feature_cols], labeled["target"])
    return clf


def save_model_artifacts(
    model: LGBMClassifier,
    feature_cols: list[str],
    wf_df: pd.DataFrame,
    model_path: str | Path = "data/lgbm_model.joblib",
    summary_path: str | Path = "data/walk_forward_summary.json",
) -> None:
    m_path = Path(model_path)
    m_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_cols": feature_cols}, m_path)

    s_path = Path(summary_path)
    s_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "windows_count": int(len(wf_df)),
        "mean_roc_auc": round(float(wf_df["roc_auc"].mean()), 4) if not wf_df.empty else None,
        "mean_brier": round(float(wf_df["brier"].mean()), 4) if not wf_df.empty else None,
        "windows": wf_df.to_dict(orient="records") if not wf_df.empty else [],
    }
    s_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")