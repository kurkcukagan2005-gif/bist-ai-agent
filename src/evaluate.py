from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score


def log_predictions(
    signals: list[dict],
    as_of_date: str,
    log_path: str | Path = "data/predictions_log.csv",
) -> pd.DataFrame:
    """Günlük T+1 tahminlerini log dosyasına ekler veya günceller."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for item in signals:
        rows.append(
            {
                "as_of_date": as_of_date,
                "symbol": item["symbol"],
                "close_t": item["close"],
                "prob_up_t1": item["prob_up_t1"],
                "news_sentiment": item["news_sentiment"],
                "has_kap_event": item["has_kap_event"],
                "macro_sentiment": item["macro_sentiment"],
                "actual_ret_1d": np.nan,
                "actual_rel_ret_1d": np.nan,
                "actual_target": np.nan,
            }
        )

    new_df = pd.DataFrame(rows)
    if path.exists() and path.stat().st_size > 0:
        old_df = pd.read_csv(path)
        combined = pd.concat([old_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["as_of_date", "symbol"], keep="last")
    else:
        combined = new_df

    combined = combined.sort_values(["as_of_date", "symbol"])
    combined.to_csv(path, index=False)
    return combined


def settle_predictions(
    stocks_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    rel_threshold: float = 0.005,
    log_path: str | Path = "data/predictions_log.csv",
) -> pd.DataFrame:
    """Önceki günlerin tahminlerini bir sonraki işlem günü (T+1) getirileriyle eşleştirir."""
    path = Path(log_path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()

    log_df = pd.read_csv(path)
    bench_ret = bench_df["Close"].pct_change()

    for sym, grp in stocks_df.groupby("symbol"):
        s_ret = grp.sort_index()["Close"].pct_change()
        rel_ret = (s_ret - bench_ret.reindex(s_ret.index).fillna(0.0)).shift(-1)

        mask = (log_df["symbol"] == sym) & (log_df["actual_rel_ret_1d"].isna())
        for idx in log_df[mask].index:
            d = pd.Timestamp(log_df.loc[idx, "as_of_date"])
            if d in rel_ret.index and pd.notna(rel_ret.loc[d]):
                val = float(rel_ret.loc[d])
                log_df.loc[idx, "actual_ret_1d"] = round(float(s_ret.shift(-1).loc[d]), 6)
                log_df.loc[idx, "actual_rel_ret_1d"] = round(val, 6)
                log_df.loc[idx, "actual_target"] = int(val > rel_threshold)

    log_df.to_csv(path, index=False)
    return log_df


def summarize_realized_performance(log_path: str | Path = "data/predictions_log.csv") -> dict:
    """Gerçekleşmiş canlı tahminlerin temel doğruluk metriklerini özetler."""
    path = Path(log_path)
    if not path.exists() or path.stat().st_size == 0:
        return {"settled_count": 0}

    df = pd.read_csv(path).dropna(subset=["actual_target", "prob_up_t1"])
    if df.empty:
        return {"settled_count": 0}

    y_true = df["actual_target"].astype(int)
    y_prob = df["prob_up_t1"].astype(float)

    out = {
        "settled_count": int(len(df)),
        "mean_actual_rel_ret_pct": round(float(df["actual_rel_ret_1d"].mean() * 100), 3),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
    }
    if y_true.nunique() >= 2:
        out["roc_auc"] = round(float(roc_auc_score(y_true, y_prob)), 4)

    high_conf = df[y_prob >= 0.50]
    if not high_conf.empty:
        out["high_prob_count"] = int(len(high_conf))
        out["high_prob_hit_rate"] = round(float(high_conf["actual_target"].mean()), 4)
        out["high_prob_avg_rel_ret_pct"] = round(float(high_conf["actual_rel_ret_1d"].mean() * 100), 3)

    return out