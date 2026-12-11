from __future__ import annotations

import json
from pathlib import Path


def format_daily_report(payload: dict) -> str:
    """Pipeline çıktısından (payload) okunaklı günlük BIST özet raporu üretir."""
    as_of = payload.get("as_of_date", "-")
    macro = payload.get("macro_context", "-")
    top_k = payload.get("top_k", 0)
    signals = payload.get("signals", [])
    scorecard = payload.get("yesterday_scorecard", [])
    plan = payload.get("portfolio_plan", {})
    realized = payload.get("realized_performance", {})
    wf = payload.get("walk_forward_summary", {})

    lines: list[str] = [
        f"📊 BIST-AI-Agent Günlük Rapor ({as_of})",
        f"🌐 Makro Not: {macro}",
        "",
    ]

    if scorecard:
        lines.append("📋 Dünkü Tahmin Karnesi:")
        for item in scorecard:
            lines.append(f"  • {item}")
        lines.append("")

    if plan:
        inv_pct = float(plan.get("invested_weight", 0.0)) * 100.0
        cash_pct = float(plan.get("cash_weight", 1.0)) * 100.0
        lines.append(f"💼 Portföy Planı (Yatırım: %{inv_pct:.1f} | Nakit: %{cash_pct:.1f}):")
        positions = plan.get("positions", [])
        if positions:
            for pos in positions:
                lines.append(
                    f"  • {pos['symbol']}: %{pos['weight_pct']:.1f} "
                    f"(p={pos['prob_up_t1']:.2f}, Ref Stop={pos['ref_stop']}, Hedef={pos['ref_target']})"
                )
        else:
            lines.append("  • Kanaat eşiğini geçen pozisyon yok; nakit/bekleme modu.")
        lines.append("")

    lines.append(f"🎯 T+1 İçin Öne Çıkan İlk {top_k} Hisse:")
    for idx, sig in enumerate(signals, start=1):
        lines.append(
            f"  {idx}. {sig['symbol']} | Kapanış: {sig['close']} | "
            f"p_up: {sig['prob_up_t1']:.2f} | KAP: {sig['has_kap_event']} | "
            f"Sent: {sig['news_sentiment']:+.2f}"
        )

    if wf and wf.get("windows_count", 0) > 0:
        lines.extend(
            [
                "",
                f"🧪 Walk-Forward ({wf['windows_count']} pencere): "
                f"Ort. ROC-AUC={wf.get('mean_roc_auc')} | Ort. Brier={wf.get('mean_brier')}",
            ]
        )

    if realized and realized.get("settled_count", 0) > 0:
        lines.append(
            f"📈 Gerçekleşen ({realized['settled_count']} işlem): "
            f"Brüt Ort. Fazla Getiri={realized.get('mean_actual_rel_ret_pct')}% | "
            f"Net Ort.={realized.get('net_mean_actual_rel_ret_pct')}%"
        )

    return "\n".join(lines)


def write_daily_report(
    payload: dict,
    report_path: str | Path = "docs/daily_report.txt",
) -> Path:
    """Üretilen günlük raporu metin dosyasına yazar."""
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = format_daily_report(payload)
    path.write_text(text, encoding="utf-8")
    return path


def format_from_json(json_path: str | Path = "docs/latest_signal.json") -> str:
    """Kayıtlı latest_signal.json dosyasından rapor metni üretir."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    return format_daily_report(data)