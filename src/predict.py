from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data_loader import (
    BENCHMARK_TICKER,
    fetch_macro_news,
    fetch_ohlcv,
    fetch_stock_news,
    filter_liquid_candidates,
    load_universe,
)
from src.evaluate import (
    log_predictions,
    settle_predictions,
    summarize_realized_performance,
)
from src.features import (
    FEATURE_COLS,
    attach_historical_news_and_macro,
    attach_latest_news_and_macro,
    build_price_features,
)
from src.model import (
    run_walk_forward,
    save_model_artifacts,
    train_latest_model,
)
from src.scorecard import (
    evaluate_yesterday_picks,
    record_evening_picks,
)
from src.portfolio import allocate_positions
from src.notifier import write_daily_report


def append_news_history(
    new_df: pd.DataFrame,
    history_path: str | Path = "data/news_history.csv",
    dedup_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Çekilen haber/makro kayıtlarını kalıcı arşive tekilleştirerek ekler."""
    path = Path(history_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    cols = dedup_cols or ["symbol", "title", "date"]
    if path.exists() and path.stat().st_size > 0:
        existing = pd.read_csv(path)
        existing["date"] = pd.to_datetime(existing["date"])
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df.copy()

    if combined.empty:
        return combined

    combined["date"] = pd.to_datetime(combined["date"])
    valid_keys = [c for c in cols if c in combined.columns]
    if valid_keys:
        combined = combined.drop_duplicates(subset=valid_keys, keep="last")
    combined = combined.sort_values("date", ascending=False)
    combined.to_csv(path, index=False)
    return combined


def build_macro_context_note(macro_df: pd.DataFrame, as_of_date: pd.Timestamp) -> str:
    cutoff = as_of_date - pd.Timedelta(days=3)
    if macro_df.empty:
        return "Son 3 günde öne çıkan ek makro başlık kaydı bulunmadı."

    recent = macro_df[
        (macro_df["date"] >= cutoff) & (macro_df["date"] <= as_of_date)
    ].sort_values("date", ascending=False)
    if recent.empty:
        return "Son 3 günde öne çıkan ek makro başlık kaydı bulunmadı."

    top_titles = recent["title"].head(3).tolist()
    avg_sent = float(recent["macro_sentiment"].mean())
    policy_active = int(recent["is_policy_event"].max())

    tone = (
        "pozitif"
        if avg_sent > 0.1
        else ("negatif/temkinli" if avg_sent < -0.1 else "karışık/dengeli")
    )
    policy_txt = (
        "Politika/enflasyon gündemi aktif"
        if policy_active
        else "Standart piyasa akışı"
    )
    return f"{policy_txt} ({tone}, ort. skor {avg_sent:+.2f}): " + " | ".join(top_titles)


def build_stock_commentary(row: pd.Series) -> str:
    prob = float(row["prob_up_t1"])
    sent = float(row["news_sentiment"])
    kap = int(row["has_kap_event"])
    macro_sent = float(row["macro_sentiment"])

    signal_part = (
        f"T+1 yükseliş olasılığı %{prob * 100:.1f} (kısa vadeli pozitif eğilim)"
        if prob >= 0.55
        else (
            f"T+1 yükseliş olasılığı %{prob * 100:.1f} (temkinli/düşük olasılık bandı)"
            if prob <= 0.40
            else f"T+1 yükseliş olasılığı %{prob * 100:.1f} (nötr/kararsız bant)"
        )
    )

    news_part = []
    if kap:
        news_part.append("KAP/olay sinyali tespit edildi")
    if abs(sent) >= 0.15:
        news_part.append(f"hisse haber tonu {sent:+.2f}")
    news_str = (
        ", ".join(news_part)
        if news_part
        else "hisse özelinde belirgin yeni KAP/haber tonu yok"
    )

    macro_part = (
        f"makro gündem baskısı/hassasiyeti ({macro_sent:+.2f}) BIST geneliyle birlikte izlenmeli"
        if abs(macro_sent) >= 0.15 or int(row["macro_policy_flag"]) == 1
        else "makro gündem sakin"
    )

    return f"{signal_part}; {news_str}; {macro_part}."


def run_pipeline(
    tickers: list[str] | None = None,
    universe_path: str | Path = "data/bist_universe.json",
    max_candidates: int = 50,
    top_k: int = 10,
    output_json: str | Path = "docs/latest_signal.json",
    run_wf: bool = True,
) -> dict:
    raw_universe = tickers or load_universe(universe_path)
    symbols = filter_liquid_candidates(raw_universe, max_candidates=max_candidates)

    stocks_df, bench_df = fetch_ohlcv(
        tickers=symbols, benchmark=BENCHMARK_TICKER, period="6y"
    )
    feat_df = build_price_features(stocks_df, bench_df)

    settle_predictions(stocks_df, bench_df)
    _, yesterday_scorecard = evaluate_yesterday_picks(stocks_df, bench_df=bench_df)

    news_df = fetch_stock_news(tickers=symbols)
    macro_df = fetch_macro_news()

    news_history_df = append_news_history(
        news_df, "data/news_history.csv", dedup_cols=["symbol", "title", "date"]
    )
    macro_history_df = append_news_history(
        macro_df, "data/macro_history.csv", dedup_cols=["title", "date"]
    )
    feat_df = attach_historical_news_and_macro(
        feat_df=feat_df,
        news_history_df=news_history_df,
        macro_history_df=macro_history_df,
        lookback_days=5,
    )
    feat_df["_next_rel_ret"] = feat_df.groupby("symbol")["rel_ret_1d"].shift(-1)

    bounded_top_k = max(1, min(top_k, 10))
    wf_df = (
        run_walk_forward(feat_df, FEATURE_COLS, top_k=bounded_top_k)
        if run_wf
        else pd.DataFrame()
    )
    model = train_latest_model(feat_df, FEATURE_COLS, recent_years=3)
    save_model_artifacts(model, FEATURE_COLS, wf_df)

    latest_date = feat_df.index.max()
    live_base = feat_df.loc[feat_df.index == latest_date].copy()
    live_enriched = attach_latest_news_and_macro(
        live_df=live_base,
        news_df=news_df,
        macro_df=macro_df,
        as_of_date=latest_date,
        lookback_days=5,
    )
    live_enriched["prob_up_t1"] = model.predict_proba(live_enriched[FEATURE_COLS])[:, 1]
    live_enriched = live_enriched.sort_values("prob_up_t1", ascending=False)

    top_df = live_enriched.head(bounded_top_k)
    macro_note = build_macro_context_note(macro_df, latest_date)

    signals = []
    for _, row in top_df.iterrows():
        signals.append(
            {
                "symbol": row["symbol"],
                "close": round(float(row["Close"]), 2),
                "ret_1d": round(float(row["ret_1d"]) * 100, 2),
                "rsi_14": round(float(row["rsi_14"]), 1),
                "news_count": int(row["news_count"]),
                "news_sentiment": round(float(row["news_sentiment"]), 3),
                "has_kap_event": int(row["has_kap_event"]),
                "macro_sentiment": round(float(row["macro_sentiment"]), 3),
                "macro_policy_flag": int(row["macro_policy_flag"]),
                "prob_up_t1": round(float(row["prob_up_t1"]), 4),
                "commentary": build_stock_commentary(row),
            }
        )

    as_of_str = str(latest_date.date())
    log_predictions(signals, as_of_str)
    record_evening_picks(signals, as_of_str, top_n=min(5, len(signals)))
    realized_summary = summarize_realized_performance()

    portfolio_plan = allocate_positions(
        signals=signals,
        features_df=live_enriched,
        min_prob=0.40,
        max_weight=0.25,
        max_positions=5,
    )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "as_of_date": as_of_str,
        "benchmark": BENCHMARK_TICKER,
        "universe_size": len(raw_universe),
        "screened_candidates": len(symbols),
        "top_k": len(signals),
        "macro_context": macro_note,
        "yesterday_scorecard": yesterday_scorecard,
        "realized_performance": realized_summary,
        "portfolio_plan": portfolio_plan,
        "walk_forward_summary": {
            "windows_count": int(len(wf_df)),
            "mean_roc_auc": (
                round(float(wf_df["roc_auc"].mean()), 4) if not wf_df.empty else None
            ),
            "mean_brier": (
                round(float(wf_df["brier"].mean()), 4) if not wf_df.empty else None
            ),
        },
        "signals": signals,
    }

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_daily_report(payload)
    return payload