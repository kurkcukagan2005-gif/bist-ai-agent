from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLS: list[str] = [
    "ret_1d",
    "ret_5d",
    "rel_ret_1d",
    "vol_20d",
    "sma_dist_20",
    "rsi_14",
    "news_sentiment",
    "has_kap_event",
    "macro_sentiment",
    "macro_policy_flag",
]


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    return 100.0 - (100.0 / (1.0 + rs))


def build_price_features(
    stocks_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    rel_threshold: float = 0.005,
) -> pd.DataFrame:
    """Hisse ve XU100 verisinden sızıntısız özellik ve T+1 hedef sütunlarını üretir."""
    bench_ret_1d = bench_df["Close"].pct_change().rename("bench_ret_1d")

    frames: list[pd.DataFrame] = []
    for sym, grp in stocks_df.groupby("symbol"):
        df = grp.sort_index().copy()
        df["ret_1d"] = df["Close"].pct_change()
        df["ret_5d"] = df["Close"].pct_change(5)
        df["vol_20d"] = df["ret_1d"].rolling(20).std()

        sma_20 = df["Close"].rolling(20).mean()
        df["sma_dist_20"] = (df["Close"] - sma_20) / (sma_20 + 1e-9)
        df["rsi_14"] = compute_rsi(df["Close"], period=14)

        df = df.join(bench_ret_1d, how="left")
        df["bench_ret_1d"] = df["bench_ret_1d"].fillna(0.0)
        df["rel_ret_1d"] = df["ret_1d"] - df["bench_ret_1d"]

        # Sonraki işlem günü endekse göre fazla getiri hedefi
        next_rel_ret = df["rel_ret_1d"].shift(-1)
        df["target"] = np.where(next_rel_ret.notna(), (next_rel_ret > rel_threshold).astype(float), np.nan)

        df["news_sentiment"] = 0.0
        df["has_kap_event"] = 0
        df["macro_sentiment"] = 0.0
        df["macro_policy_flag"] = 0

        frames.append(df)

    out = pd.concat(frames).sort_index()
    out = out.dropna(subset=["ret_1d", "ret_5d", "vol_20d", "sma_dist_20", "rsi_14"])
    return out


def attach_latest_news_and_macro(
    live_df: pd.DataFrame,
    news_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    as_of_date: pd.Timestamp,
    lookback_days: int = 5,
) -> pd.DataFrame:
    """Yalnızca as_of_date ve öncesi haber/makro verisini son güne (T) bağlar."""
    enriched = live_df.copy()
    cutoff = as_of_date - pd.Timedelta(days=lookback_days)

    if not news_df.empty:
        valid_news = news_df[
            (news_df["date"] >= cutoff) & (news_df["date"] <= as_of_date)
        ].copy()
        if not valid_news.empty:
            age_days = (as_of_date - valid_news["date"]).dt.days.clip(lower=0)
            valid_news["weight"] = np.where(age_days <= 2, 1.0, 0.6)
            valid_news["w_sent"] = valid_news["sentiment"] * valid_news["weight"]

            agg = (
                valid_news.groupby("symbol")
                .agg(
                    w_sent_sum=("w_sent", "sum"),
                    w_sum=("weight", "sum"),
                    has_kap_event=("is_kap", "max"),
                    news_count=("title", "count"),
                )
                .reset_index()
            )
            agg["news_sentiment"] = agg["w_sent_sum"] / (agg["w_sum"] + 1e-9)
            enriched = enriched.drop(columns=["news_sentiment", "has_kap_event"], errors="ignore").merge(
                agg[["symbol", "news_sentiment", "has_kap_event", "news_count"]],
                on="symbol",
                how="left",
            )

    enriched["news_sentiment"] = enriched["news_sentiment"].fillna(0.0)
    enriched["has_kap_event"] = enriched["has_kap_event"].fillna(0).astype(int)
    enriched["news_count"] = enriched.get("news_count", pd.Series(0, index=enriched.index)).fillna(0).astype(int)

    macro_sent_val = 0.0
    macro_policy_val = 0
    if not macro_df.empty:
        valid_macro = macro_df[
            (macro_df["date"] >= cutoff) & (macro_df["date"] <= as_of_date)
        ].copy()
        if not valid_macro.empty:
            age_days_m = (as_of_date - valid_macro["date"]).dt.days.clip(lower=0)
            weights_m = np.where(age_days_m <= 2, 1.0, 0.6)
            macro_sent_val = float(
                np.sum(valid_macro["macro_sentiment"] * weights_m) / (np.sum(weights_m) + 1e-9)
            )
            macro_policy_val = int(valid_macro["is_policy_event"].max())

    enriched["macro_sentiment"] = macro_sent_val
    enriched["macro_policy_flag"] = macro_policy_val
    return enriched