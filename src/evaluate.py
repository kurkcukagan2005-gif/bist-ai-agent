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

    rows = [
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
        for item in signals
    ]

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
    if log_df.empty or stocks_df.empty:
        return log_df

    bench_ret = bench_df.sort_index()["Close"].pct_change()
    log_df["_date_key"] = pd.to_datetime(log_df["as_of_date"]).dt.normalize()

    for sym, grp in stocks_df.groupby("symbol"):
        g = grp.sort_index()
        g = g[~g.index.duplicated(keep="last")]
        s_ret = g["Close"].pct_change()
        next_s_ret = s_ret.shift(-1)
        next_rel_ret = (s_ret - bench_ret.reindex(s_ret.index).fillna(0.0)).shift(-1)

        mask = (log_df["symbol"] == sym) & (log_df["actual_rel_ret_1d"].isna())
        if not mask.any():
            continue

        dates_for_sym = log_df.loc[mask, "_date_key"]
        mapped_ret = dates_for_sym.map(next_s_ret)
        mapped_rel = dates_for_sym.map(next_rel_ret)
        valid = mapped_rel.notna()

        if valid.any():
            valid_idx = log_df.loc[mask].index[valid]
            rel_vals = mapped_rel[valid].astype(float)
            ret_vals = mapped_ret[valid].astype(float)
            log_df.loc[valid_idx, "actual_ret_1d"] = ret_vals.round(6)
            log_df.loc[valid_idx, "actual_rel_ret_1d"] = rel_vals.round(6)
            log_df.loc[valid_idx, "actual_target"] = (rel_vals > rel_threshold).astype(int)

    log_df = log_df.drop(columns=["_date_key"], errors="ignore")
    log_df.to_csv(path, index=False)
    return log_df


def summarize_realized_performance(
    log_path: str | Path = "data/predictions_log.csv",
    cost_bps: float = 20.0,
) -> dict:
    """Gerçekleşmiş canlı tahminlerin doğruluk ve maliyet sonrası getiri metriklerini özetler."""
    path = Path(log_path)
    if not path.exists() or path.stat().st_size == 0:
        return {"settled_count": 0}

    df = pd.read_csv(path).dropna(subset=["actual_target", "prob_up_t1"])
    if df.empty:
        return {"settled_count": 0}

    y_true = df["actual_target"].astype(int)
    y_prob = df["actual_prob"] if "actual_prob" in df.columns else df["prob_up_t1"].astype(float)
    cost_rate = cost_bps / 10_000.0
    net_rel_ret = df["actual_rel_ret_1d"].astype(float) - cost_rate

    out = {
        "settled_count": int(len(df)),
        "mean_actual_rel_ret_pct": round(float(df["actual_rel_ret_1d"].mean() * 100), 3),
        "net_mean_actual_rel_ret_pct": round(float(net_rel_ret.mean() * 100), 3),
        "assumed_cost_bps": float(cost_bps),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
    }
    if y_true.nunique() >= 2:
        out["roc_auc"] = round(float(roc_auc_score(y_true, y_prob)), 4)

    high_conf = df[y_prob >= 0.50]
    if not high_conf.empty:
        hc_net_ret = high_conf["actual_rel_ret_1d"].astype(float) - cost_rate
        out["high_prob_count"] = int(len(high_conf))
        out["high_prob_hit_rate"] = round(float(high_conf["actual_target"].mean()), 4)
        out["high_prob_avg_rel_ret_pct"] = round(
            float(high_conf["actual_rel_ret_1d"].mean() * 100), 3
        )
        out["high_prob_net_avg_rel_ret_pct"] = round(float(hc_net_ret.mean() * 100), 3)

    return out