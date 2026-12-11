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
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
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
    top_k: int = 10,
) -> pd.DataFrame:
    """Gelecek sızıntısı olmadan kayan pencere walk-forward ve Top-K metriklerini üretir."""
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
        te = labeled[labeled.index.isin(test_dates)].copy()

        if tr["target"].nunique() < 2 or te["target"].nunique() < 2:
            start_idx += step_days
            continue

        clf = build_classifier()
        clf.fit(tr[feature_cols], tr["target"])
        probs = clf.predict_proba(te[feature_cols])[:, 1]
        te = te.assign(_prob=probs)

        top_picks = (
            te.sort_values("_prob", ascending=False)
            .groupby(level=0)
            .head(max(1, min(top_k, 10)))
        )
        top_k_hit = float(top_picks["target"].mean()) if not top_picks.empty else np.nan
        if "rel_ret_1d" in top_picks.columns:
            # rel_ret_1d T günü fazla getirisi; bir sonraki gün için shift(-1) varsa onu alalım
            if "_next_rel_ret" in te.columns:
                top_k_ret = float(
                    te.sort_values("_prob", ascending=False)
                    .groupby(level=0)
                    .head(max(1, min(top_k, 10)))["_next_rel_ret"]
                    .mean()
                    * 100.0
                )
            else:
                top_k_ret = np.nan
        else:
            top_k_ret = np.nan

        results.append(
            {
                "test_start": str(pd.Timestamp(test_dates[0]).date()),
                "test_end": str(pd.Timestamp(test_dates[-1]).date()),
                "rows": int(len(te)),
                "roc_auc": round(float(roc_auc_score(te["target"], probs)), 4),
                "brier": round(float(brier_score_loss(te["target"], probs)), 4),
                "top_k_hit_rate": round(top_k_hit, 4) if pd.notna(top_k_hit) else None,
                "top_k_mean_next_rel_ret_pct": (
                    round(top_k_ret, 3) if pd.notna(top_k_ret) else None
                ),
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
        "mean_top_k_hit_rate": (
            round(float(wf_df["top_k_hit_rate"].dropna().mean()), 4)
            if not wf_df.empty and "top_k_hit_rate" in wf_df.columns and wf_df["top_k_hit_rate"].notna().any()
            else None
        ),
        "mean_top_k_next_rel_ret_pct": (
            round(float(wf_df["top_k_mean_next_rel_ret_pct"].dropna().mean()), 3)
            if not wf_df.empty
            and "top_k_mean_next_rel_ret_pct" in wf_df.columns
            and wf_df["top_k_mean_next_rel_ret_pct"].notna().any()
            else None
        ),
        "windows": wf_df.to_dict(orient="records") if not wf_df.empty else [],
    }
    s_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")