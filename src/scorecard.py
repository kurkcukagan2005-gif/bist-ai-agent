from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def record_evening_picks(
    signals: list[dict],
    as_of_date: str,
    top_n: int = 3,
    min_prob: float = 0.0,
    picks_path: str | Path = "data/daily_picks.csv",
) -> pd.DataFrame:
    """Akşam kapanışında yarın (T+1) için öne çıkan hisseleri kaydeder."""
    path = Path(picks_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    sorted_sigs = sorted(signals, key=lambda x: x["prob_up_t1"], reverse=True)
    selected = [s for s in sorted_sigs if s["prob_up_t1"] >= min_prob][:top_n]
    if not selected and sorted_sigs:
        selected = sorted_sigs[:top_n]

    rows = [
        {
            "signal_date": as_of_date,
            "rank": rank,
            "symbol": item["symbol"],
            "ref_close": item["close"],
            "prob_up_t1": item["prob_up_t1"],
            "news_sentiment": item["news_sentiment"],
            "has_kap_event": item["has_kap_event"],
            "macro_sentiment": item["macro_sentiment"],
            "target_date": np.nan,
            "intraday_high": np.nan,
            "next_close": np.nan,
            "max_intraday_up_pct": np.nan,
            "close_ret_pct": np.nan,
            "xu100_ret_pct": np.nan,
            "rel_close_ret_pct": np.nan,
            "intraday_fade_pct": np.nan,
        }
        for rank, item in enumerate(selected, start=1)
    ]

    new_df = pd.DataFrame(rows)
    if path.exists() and path.stat().st_size > 0:
        old_df = pd.read_csv(path)
        combined = pd.concat([old_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["signal_date", "symbol"], keep="last")
    else:
        combined = new_df

    combined = combined.sort_values(["signal_date", "rank"])
    combined.to_csv(path, index=False)
    return combined


def evaluate_yesterday_picks(
    stocks_df: pd.DataFrame,
    bench_df: pd.DataFrame | None = None,
    picks_path: str | Path = "data/daily_picks.csv",
) -> tuple[pd.DataFrame, list[str]]:
    """Önceki akşam seçilen hisselerin T+1 performansını, XU100 göreceli getirisini ve gün içi geri çekilmesini hesaplar."""
    path = Path(picks_path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(), ["Henüz değerlendirilecek geçmiş akşam tahmini bulunmuyor."]

    df = pd.read_csv(path)
    if df.empty or stocks_df.empty:
        return df, ["Bugün için sonuçlanan dünkü tahmin kaydı henüz oluşmadı."]

    for col in ["xu100_ret_pct", "rel_close_ret_pct", "intraday_fade_pct"]:
        if col not in df.columns:
            df[col] = np.nan

    bench_ret_by_date: dict[pd.Timestamp, float] = {}
    if bench_df is not None and not bench_df.empty and "Close" in bench_df.columns:
        b = bench_df.sort_index()
        b = b[~b.index.duplicated(keep="last")]
        b_ret = b["Close"].pct_change() * 100.0
        bench_ret_by_date = {
            pd.Timestamp(dt).normalize(): float(val)
            for dt, val in b_ret.dropna().items()
        }

    lines: list[str] = []

    for sym, grp in stocks_df.groupby("symbol"):
        g = grp.sort_index()
        g = g[~g.index.duplicated(keep="last")]
        dates = list(g.index)
        date_to_pos = {pd.Timestamp(d).normalize(): i for i, d in enumerate(dates)}

        mask = (df["symbol"] == sym) & (df["max_intraday_up_pct"].isna())
        for idx in df[mask].index:
            sig_d = pd.Timestamp(df.loc[idx, "signal_date"]).normalize()
            if sig_d not in date_to_pos:
                continue
            pos = date_to_pos[sig_d]
            if pos + 1 >= len(dates):
                continue

            next_d = dates[pos + 1]
            next_d_norm = pd.Timestamp(next_d).normalize()
            ref_close = float(df.loc[idx, "ref_close"])

            if "High" in g.columns and pd.notna(g.loc[next_d, "High"]):
                day_high = float(g.loc[next_d, "High"])
            else:
                day_high = float(g.loc[next_d, "Close"])
            next_close = float(g.loc[next_d, "Close"])

            max_up_pct = ((day_high - ref_close) / (ref_close + 1e-9)) * 100.0
            close_pct = ((next_close - ref_close) / (ref_close + 1e-9)) * 100.0
            fade_pct = ((day_high - next_close) / (day_high + 1e-9)) * 100.0

            df.loc[idx, "target_date"] = str(next_d_norm.date())
            df.loc[idx, "intraday_high"] = round(day_high, 2)
            df.loc[idx, "next_close"] = round(next_close, 2)
            df.loc[idx, "max_intraday_up_pct"] = round(max_up_pct, 2)
            df.loc[idx, "close_ret_pct"] = round(close_pct, 2)
            df.loc[idx, "intraday_fade_pct"] = round(fade_pct, 2)

            if next_d_norm in bench_ret_by_date:
                xu100_pct = bench_ret_by_date[next_d_norm]
                rel_pct = close_pct - xu100_pct
                df.loc[idx, "xu100_ret_pct"] = round(xu100_pct, 2)
                df.loc[idx, "rel_close_ret_pct"] = round(rel_pct, 2)

    df.to_csv(path, index=False)

    settled = df.dropna(subset=["max_intraday_up_pct"])
    if settled.empty:
        return df, ["Bugün için sonuçlanan dünkü tahmin kaydı henüz oluşmadı."]

    latest_target = settled["target_date"].max()
    day_rows = settled[settled["target_date"] == latest_target].sort_values("rank")
    for _, r in day_rows.iterrows():
        rel_part = ""
        if pd.notna(r.get("rel_close_ret_pct")):
            rel_part = f", XU100 göreceli {float(r['rel_close_ret_pct']):+.2f}%"
        fade_part = ""
        if pd.notna(r.get("intraday_fade_pct")):
            fade_part = f", zirveden geri çekilme {float(r['intraday_fade_pct']):.2f}%"

        lines.append(
            f"{r['symbol']} ({r['signal_date']} -> {r['target_date']}): "
            f"gün içi en fazla {float(r['max_intraday_up_pct']):+.2f}%, "
            f"kapanış {float(r['close_ret_pct']):+.2f}%{rel_part}{fade_part} "
            f"(tahmin olasılığı %{float(r['prob_up_t1'])*100:.1f})"
        )

    return df, lines