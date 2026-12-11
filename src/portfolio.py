from __future__ import annotations

import numpy as np
import pandas as pd


def allocate_positions(
    signals: list[dict],
    features_df: pd.DataFrame | None = None,
    min_prob: float = 0.40,
    baseline_prob: float = 0.35,
    max_weight: float = 0.25,
    max_positions: int = 5,
    stop_mult: float = 1.5,
    target_mult: float = 2.0,
) -> dict:
    """T+1 sinyallerinden olasılık, volatilite ve tek hisse tavanına göre portföy dağılımı üretir."""
    if not signals:
        return {
            "min_prob": min_prob,
            "max_weight": max_weight,
            "invested_weight": 0.0,
            "cash_weight": 1.0,
            "positions": [],
        }

    vol_lookup: dict[str, tuple[float, float]] = {}
    if features_df is not None and not features_df.empty and "symbol" in features_df.columns:
        latest_dt = features_df.index.max()
        snap = features_df.loc[features_df.index == latest_dt]
        for _, r in snap.iterrows():
            sym = str(r["symbol"])
            v20 = float(r["vol_20d"]) if "vol_20d" in snap.columns and pd.notna(r["vol_20d"]) else 0.02
            rng = float(r["range_pct_1d"]) if "range_pct_1d" in snap.columns and pd.notna(r["range_pct_1d"]) else v20
            vol_lookup[sym] = (max(v20, 0.005), max(rng, 0.005))

    qualified = [s for s in signals if float(s.get("prob_up_t1", 0.0)) >= min_prob]
    qualified = sorted(qualified, key=lambda x: float(x["prob_up_t1"]), reverse=True)[:max_positions]

    if not qualified:
        return {
            "min_prob": min_prob,
            "max_weight": max_weight,
            "invested_weight": 0.0,
            "cash_weight": 1.0,
            "positions": [],
        }

    raw_scores: list[float] = []
    meta: list[dict] = []
    for item in qualified:
        sym = str(item["symbol"])
        prob = float(item["prob_up_t1"])
        close_px = float(item["close"])
        v20, rng = vol_lookup.get(sym, (0.02, 0.02))

        prob_edge = max(prob - baseline_prob, 0.01)
        inv_vol = 1.0 / v20
        score = prob_edge * inv_vol
        raw_scores.append(score)

        # Günlük oynaklık bandına göre referans stop ve hedef fiyatlar
        daily_band = max(v20, rng * 0.75)
        stop_px = close_px * (1.0 - min(daily_band * stop_mult, 0.08))
        target_px = close_px * (1.0 + min(daily_band * target_mult, 0.12))

        meta.append(
            {
                "symbol": sym,
                "prob_up_t1": round(prob, 4),
                "vol_20d": round(v20, 4),
                "ref_close": round(close_px, 2),
                "ref_stop": round(stop_px, 2),
                "ref_target": round(target_px, 2),
            }
        )

    total_score = float(np.sum(raw_scores))
    weights = np.array(
        [s / total_score if total_score > 0 else 1.0 / len(meta) for s in raw_scores],
        dtype=float,
    )

    # Tek hisse tavanını (max_weight) aşan payı kalan pozisyonlara yeniden dağıt
    cap = float(np.clip(max_weight, 0.05, 1.0))
    weights = np.minimum(weights, cap)
    if float(weights.sum()) > 0 and float(weights.sum()) < 1.0:
        for _ in range(10):
            deficit = 1.0 - float(weights.sum())
            room = cap - weights
            adjustable = room > 1e-9
            if deficit <= 1e-9 or not adjustable.any():
                break
            add = np.minimum(room[adjustable], deficit * (weights[adjustable] / float(weights[adjustable].sum())))
            weights[adjustable] += add

    invested = round(float(weights.sum()), 4)
    cash = round(max(0.0, 1.0 - invested), 4)

    positions: list[dict] = []
    for row_meta, w in zip(meta, weights):
        w_clean = round(float(w), 4)
        positions.append(
            {
                **row_meta,
                "weight": w_clean,
                "weight_pct": round(w_clean * 100.0, 2),
            }
        )

    return {
        "min_prob": min_prob,
        "max_weight": cap,
        "invested_weight": invested,
        "cash_weight": cash,
        "positions": positions,
    }