from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLS: list[str] = [
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "rel_ret_1d",
    "rel_ret_5d",
    "bench_ret_5d",
    "close_pos_1d",
    "cs_rank_rel_ret_1d",
    "cs_rank_vol_ratio_20",
    "vol_20d",
    "vol_ratio_20",
    "range_pct_1d",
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
    bench_close = bench_df["Close"]
    bench_ret_1d = bench_close.pct_change().rename("bench_ret_1d")
    bench_ret_5d = bench_close.pct_change(5).rename("bench_ret_5d")

    frames: list[pd.DataFrame] = []
    for sym, grp in stocks_df.groupby("symbol"):
        df = grp.sort_index().copy()
        df["ret_1d"] = df["Close"].pct_change()
        df["ret_5d"] = df["Close"].pct_change(5)
        df["ret_20d"] = df["Close"].pct_change(20)
        df["vol_20d"] = df["ret_1d"].rolling(20).std()

        if "Volume" in df.columns:
            vol_sma_20 = df["Volume"].rolling(20).mean()
            df["vol_ratio_20"] = df["Volume"] / (vol_sma_20 + 1e-9)
        else:
            df["vol_ratio_20"] = 1.0

        if "High" in df.columns and "Low" in df.columns:
            hl_span = (df["High"] - df["Low"]).clip(lower=1e-9)
            df["range_pct_1d"] = hl_span / (df["Close"] + 1e-9)
            df["close_pos_1d"] = ((df["Close"] - df["Low"]) / hl_span).clip(0.0, 1.0)
        else:
            df["range_pct_1d"] = df["ret_1d"].abs()
            df["close_pos_1d"] = 0.5

        sma_20 = df["Close"].rolling(20).mean()
        df["sma_dist_20"] = (df["Close"] - sma_20) / (sma_20 + 1e-9)
        df["rsi_14"] = compute_rsi(df["Close"], period=14)

        df = df.join(bench_ret_1d, how="left").join(bench_ret_5d, how="left")
        df["bench_ret_1d"] = df["bench_ret_1d"].fillna(0.0)
        df["bench_ret_5d"] = df["bench_ret_5d"].fillna(0.0)
        df["rel_ret_1d"] = df["ret_1d"] - df["bench_ret_1d"]
        df["rel_ret_5d"] = df["ret_5d"] - df["bench_ret_5d"]

        next_rel_ret = df["rel_ret_1d"].shift(-1)
        df["target"] = np.where(
            next_rel_ret.notna(), (next_rel_ret > rel_threshold).astype(float), np.nan
        )

        df["news_sentiment"] = 0.0
        df["has_kap_event"] = 0
        df["macro_sentiment"] = 0.0
        df["macro_policy_flag"] = 0

        frames.append(df)

    out = pd.concat(frames).sort_index()

    # Aynı gün kesitsel sıralamalar (sadece o günün mevcut satırları içinde)
    out["cs_rank_rel_ret_1d"] = out.groupby(level=0)["rel_ret_1d"].rank(pct=True)
    out["cs_rank_vol_ratio_20"] = out.groupby(level=0)["vol_ratio_20"].rank(pct=True)

    out = out.dropna(
        subset=[
            "ret_1d",
            "ret_5d",
            "ret_20d",
            "vol_20d",
            "vol_ratio_20",
            "range_pct_1d",
            "close_pos_1d",
            "cs_rank_rel_ret_1d",
            "cs_rank_vol_ratio_20",
            "sma_dist_20",
            "rsi_14",
        ]
    )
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
            enriched = (
                enriched.drop(columns=["news_sentiment", "has_kap_event"], errors="ignore")
                .merge(
                    agg[["symbol", "news_sentiment", "has_kap_event", "news_count"]],
                    on="symbol",
                    how="left",
                )
            )

    enriched["news_sentiment"] = enriched["news_sentiment"].fillna(0.0)
    enriched["has_kap_event"] = enriched["has_kap_event"].fillna(0).astype(int)
    if "news_count" not in enriched.columns:
        enriched["news_count"] = 0
    enriched["news_count"] = enriched["news_count"].fillna(0).astype(int)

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


def attach_historical_news_and_macro(
    feat_df: pd.DataFrame,
    news_history_df: pd.DataFrame | None = None,
    macro_history_df: pd.DataFrame | None = None,
    lookback_days: int = 5,
) -> pd.DataFrame:
    """Her işlem günü d için yalnızca [d - lookback_days, d] penceresindeki arşiv verisini bağlar."""
    out = feat_df.copy()
    out["news_sentiment"] = 0.0
    out["has_kap_event"] = 0
    out["macro_sentiment"] = 0.0
    out["macro_policy_flag"] = 0

    if out.empty:
        return out

    idx_dates = pd.to_datetime(out.index).normalize()
    unique_dates = pd.DatetimeIndex(sorted(idx_dates.unique()))

    if news_history_df is not None and not news_history_df.empty and "symbol" in news_history_df.columns:
        nh = news_history_df.copy()
        nh["date"] = pd.to_datetime(nh["date"]).dt.normalize()
        nh = nh.dropna(subset=["date", "symbol", "sentiment"])

        stock_pairs: list[dict] = []
        for sym, grp in nh.groupby("symbol"):
            sym_dates = unique_dates[
                (unique_dates >= grp["date"].min())
                & (unique_dates <= grp["date"].max() + pd.Timedelta(days=lookback_days))
            ]
            for d in sym_dates:
                cutoff = d - pd.Timedelta(days=lookback_days)
                win = grp[(grp["date"] >= cutoff) & (grp["date"] <= d)]
                if win.empty:
                    continue
                age = (d - win["date"]).dt.days.clip(lower=0)
                w = np.where(age <= 2, 1.0, 0.6)
                sent_val = float(
                    np.sum(win["sentiment"].to_numpy(dtype=float) * w) / (np.sum(w) + 1e-9)
                )
                kap_val = int(win["is_kap"].max()) if "is_kap" in win.columns else 0
                stock_pairs.append(
                    {
                        "norm_date": d,
                        "symbol": sym,
                        "hist_news_sent": sent_val,
                        "hist_kap": kap_val,
                    }
                )

        if stock_pairs:
            sdf = pd.DataFrame(stock_pairs)
            out["_norm_date"] = idx_dates
            out = out.merge(
                sdf, left_on=["_norm_date", "symbol"], right_on=["norm_date", "symbol"], how="left"
            )
            out.index = feat_df.index
            out["news_sentiment"] = out["hist_news_sent"].fillna(0.0)
            out["has_kap_event"] = out["hist_kap"].fillna(0).astype(int)
            out = out.drop(
                columns=["_norm_date", "norm_date", "hist_news_sent", "hist_kap"], errors="ignore"
            )

    if macro_history_df is not None and not macro_history_df.empty:
        mh = macro_history_df.copy()
        mh["date"] = pd.to_datetime(mh["date"]).dt.normalize()
        mh = mh.dropna(subset=["date", "macro_sentiment"])

        macro_rows: list[dict] = []
        m_dates = unique_dates[
            (unique_dates >= mh["date"].min())
            & (unique_dates <= mh["date"].max() + pd.Timedelta(days=lookback_days))
        ]
        for d in m_dates:
            cutoff = d - pd.Timedelta(days=lookback_days)
            win = mh[(mh["date"] >= cutoff) & (mh["date"] <= d)]
            if win.empty:
                continue
            age = (d - win["date"]).dt.days.clip(lower=0)
            w = np.where(age <= 2, 1.0, 0.6)
            m_sent = float(
                np.sum(win["macro_sentiment"].to_numpy(dtype=float) * w) / (np.sum(w) + 1e-9)
            )
            m_pol = int(win["is_policy_event"].max()) if "is_policy_event" in win.columns else 0
            macro_rows.append(
                {
                    "norm_date": d,
                    "hist_macro_sent": m_sent,
                    "hist_macro_pol": m_pol,
                }
            )

        if macro_rows:
            mdf = pd.DataFrame(macro_rows).set_index("norm_date")
            norm_idx = pd.to_datetime(out.index).normalize()
            out["macro_sentiment"] = (
                norm_idx.map(mdf["hist_macro_sent"]).fillna(0.0).to_numpy(dtype=float)
            )
            out["macro_policy_flag"] = (
                norm_idx.map(mdf["hist_macro_pol"]).fillna(0).astype(int).to_numpy()
            )

    return out