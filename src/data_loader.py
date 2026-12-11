from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import feedparser
import numpy as np
import pandas as pd
import yfinance as yf
from bs4 import BeautifulSoup

DEFAULT_TICKERS: list[str] = [
    "THYAO.IS",
    "ASELS.IS",
    "TUPRS.IS",
    "KCHOL.IS",
    "AKBNK.IS",
]

BENCHMARK_TICKER: str = "XU100.IS"

POS_KEYWORDS: dict[str, float] = {
    "ihale": 0.6,
    "sözleşme": 0.6,
    "sipariş": 0.6,
    "anlaşma": 0.5,
    "temettü": 0.7,
    "bedelsiz": 0.6,
    "geri alım": 0.5,
    "net kâr": 0.5,
    "kâr": 0.4,
    "kar": 0.4,
    "büyüme": 0.4,
    "rekor": 0.6,
    "yatırım": 0.4,
    "onay": 0.4,
    "artış": 0.3,
    "hedef fiyat": 0.3,
    "alımda": 0.4,
    "ihracat": 0.4,
    "kapasite artışı": 0.5,
}

NEG_KEYWORDS: dict[str, float] = {
    "zarar": -0.7,
    "ceza": -0.7,
    "soruşturma": -0.7,
    "iptal": -0.6,
    "geri çekildi": -0.6,
    "düşüş": -0.4,
    "azalış": -0.4,
    "bedelli": -0.5,
    "borç": -0.3,
    "dava": -0.5,
    "grev": -0.6,
    "durdurma": -0.6,
    "satışta": -0.4,
    "kâr düşüşü": -0.6,
    "zarar açıkladı": -0.7,
}

KAP_KEYWORDS: list[str] = [
    "kap",
    "kamuyu aydınlatma",
    "özel durum",
    "ihale",
    "sözleşme",
    "temettü",
    "bedelsiz",
    "geri alım",
    "finansal rapor",
    "genel kurul",
    "vbap",
    "sermaye artırımı",
]

MACRO_QUERIES: list[str] = [
    'FED OR FOMC OR "faiz kararı" OR "10 yıllık" OR DXY OR "tarım dışı"',
    'TCMB OR PPK OR enflasyon OR TÜFE OR ÜFE OR "asgari ücret"',
    'BIST OR "borsa istanbul" OR CDS OR "yabancı yatırımcı" OR petrol OR altın',
]

MACRO_POS_TERMS: dict[str, float] = {
    "faiz indirimi": 0.6,
    "gevşeme": 0.4,
    "beklentinin altında": 0.4,
    "beklenti altı": 0.4,
    "toparlandı": 0.4,
    "yükseldi": 0.3,
    "iyileşme": 0.4,
    "destek": 0.3,
    "cds geriledi": 0.5,
}

MACRO_NEG_TERMS: dict[str, float] = {
    "faiz artırımı": -0.6,
    "faiz artırdı": -0.6,
    "faiz artışı": -0.5,
    "ek artış": -0.6,
    "şahin": -0.5,
    "enflasyon yüksek": -0.4,
    "beklentiyi aş": -0.4,
    "beklenti üzeri": -0.4,
    "satış baskısı": -0.5,
    "geriledi": -0.3,
    "riskten kaçış": -0.5,
    "cds yükseldi": -0.5,
}


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", BeautifulSoup(text or "", "html.parser").get_text()).strip()


def _parse_rss_entries(rss_url: str, max_items: int = 25) -> list[tuple[datetime, str]]:
    try:
        feed = feedparser.parse(rss_url)
    except Exception:
        return []

    parsed: list[tuple[datetime, str]] = []
    entries = getattr(feed, "entries", None) or []
    for entry in entries[:max_items]:
        title = _clean_text(entry.get("title", ""))
        published = entry.get("published_parsed")
        if not published or not title:
            continue
        try:
            parsed.append((datetime(*published[:6]), title))
        except Exception:
            continue
    return parsed


def _extract_symbol_df(raw: pd.DataFrame, symbol: str) -> pd.DataFrame | None:
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        level_0 = raw.columns.get_level_values(0)
        if symbol not in level_0:
            return None
        df = raw[symbol].copy()
    else:
        df = raw.copy()
    if "Close" not in df.columns:
        return None
    df = df.dropna(subset=["Close"]).copy()
    if df.empty:
        return None
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df.sort_index()


def load_universe(universe_path: str | Path = "data/bist_universe.json") -> list[str]:
    """Taranacak .IS hisse listesini JSON dosyasından yükler; yoksa varsayılana döner."""
    path = Path(universe_path)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        tickers = data.get("tickers", [])
        if tickers:
            normalized = [
                str(t).strip().upper()
                if str(t).strip().upper().endswith(".IS")
                else f"{str(t).strip().upper()}.IS"
                for t in tickers
                if str(t).strip()
            ]
            if normalized:
                return list(dict.fromkeys(normalized))
    return list(DEFAULT_TICKERS)


def filter_liquid_candidates(
    tickers: list[str],
    max_candidates: int = 50,
    min_avg_dollar_volume: float = 25_000_000.0,
) -> list[str]:
    """Son 1 aylık veriye bakarak likit ve güncel veri sunan en güçlü adayları seçer."""
    clean_tickers = list(dict.fromkeys(tickers))
    if len(clean_tickers) <= max_candidates:
        return clean_tickers

    try:
        raw = yf.download(
            tickers=clean_tickers,
            period="1mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
    except Exception:
        return clean_tickers[:max_candidates]

    if raw is None or raw.empty:
        return clean_tickers[:max_candidates]

    scores: list[tuple[str, float]] = []
    for sym in clean_tickers:
        try:
            df = _extract_symbol_df(raw, sym)
            if df is None or "Volume" not in df.columns:
                continue
            df = df.dropna(subset=["Close", "Volume"])
            if len(df) < 10:
                continue

            avg_vol_proxy = float((df["Close"] * df["Volume"]).tail(15).mean())
            lookback_idx = max(0, len(df) - 6)
            prev_close = float(df["Close"].iloc[lookback_idx])
            last_close = float(df["Close"].iloc[-1])
            ret_5d = (last_close / prev_close - 1.0) if prev_close > 0 else 0.0

            if avg_vol_proxy >= min_avg_dollar_volume:
                scores.append((sym, avg_vol_proxy * (1.0 + max(ret_5d, -0.2))))
        except Exception:
            continue

    scores.sort(key=lambda x: x[1], reverse=True)
    selected = [sym for sym, _ in scores[:max_candidates]]
    return selected if selected else clean_tickers[:max_candidates]


def fetch_ohlcv(
    tickers: list[str] | None = None,
    benchmark: str = BENCHMARK_TICKER,
    period: str = "6y",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hisse ve endeks günlük OHLCV verilerini çeker."""
    symbols = tickers or DEFAULT_TICKERS
    all_symbols = list(dict.fromkeys(symbols + [benchmark]))

    raw = yf.download(
        tickers=all_symbols,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=True,
    )

    if raw is None or raw.empty:
        raise RuntimeError("yfinance üzerinden OHLCV verisi çekilemedi.")

    stock_frames: list[pd.DataFrame] = []
    for sym in symbols:
        df_sym = _extract_symbol_df(raw, sym)
        if df_sym is None:
            continue
        df_sym["symbol"] = sym
        stock_frames.append(df_sym)

    if not stock_frames:
        raise RuntimeError("Seçilen hisselere ait geçerli OHLCV satırı bulunamadı.")

    stocks_df = pd.concat(stock_frames).sort_index()

    bench_df = _extract_symbol_df(raw, benchmark)
    if bench_df is None:
        raise RuntimeError(f"Benchmark ({benchmark}) için geçerli OHLCV satırı bulunamadı.")

    return stocks_df, bench_df


def count_mentioned_tickers(text: str, tickers: list[str] | None = None) -> int:
    codes = [t.replace(".IS", "").upper() for t in (tickers or DEFAULT_TICKERS)]
    upper = text.upper()
    hits = sum(1 for code in codes if re.search(rf"\b{re.escape(code)}\b", upper))
    return max(1, hits)


def score_stock_headline(
    text: str, tickers: list[str] | None = None
) -> tuple[float, int]:
    clean = text.lower()
    raw_score = 0.0
    for word, weight in POS_KEYWORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", clean):
            raw_score += weight
    for word, weight in NEG_KEYWORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", clean):
            raw_score += weight

    mentioned = count_mentioned_tickers(text, tickers=tickers)
    clipped = float(np.clip(raw_score / mentioned, -1.0, 1.0))
    is_kap = int(any(k in clean for k in KAP_KEYWORDS))
    return clipped, is_kap


def fetch_stock_news(
    tickers: list[str] | None = None, max_items: int = 25
) -> pd.DataFrame:
    """Hisse ve KAP odaklı haber başlıklarını çeker ve skorlar."""
    symbols = tickers or DEFAULT_TICKERS
    rows: list[dict] = []

    for sym in symbols:
        code = sym.replace(".IS", "")
        query = quote(f'"{code}" (KAP OR "özel durum" OR ihale OR temettü OR hisse)')
        rss_url = f"https://news.google.com/rss/search?q={query}&hl=tr&gl=TR&ceid=TR:tr"

        for pub_dt, title in _parse_rss_entries(rss_url, max_items=max_items):
            sent, is_kap = score_stock_headline(title, tickers=symbols)
            rows.append(
                {
                    "symbol": sym,
                    "published_at": pub_dt,
                    "date": pd.Timestamp(pub_dt.date()),
                    "title": title,
                    "sentiment": sent,
                    "is_kap": is_kap,
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=["symbol", "published_at", "date", "title", "sentiment", "is_kap"]
        )

    return pd.DataFrame(rows).drop_duplicates(subset=["symbol", "title", "date"])


def score_macro_headline(text: str) -> tuple[float, int]:
    clean = text.lower()
    score = 0.0
    for term, weight in MACRO_POS_TERMS.items():
        if term in clean:
            score += weight
    for term, weight in MACRO_NEG_TERMS.items():
        if term in clean:
            score += weight

    is_policy = int(
        any(
            k in clean
            for k in ["fed", "fomc", "tcmb", "ppk", "merkez bankası", "enflasyon", "tüfe"]
        )
    )
    return float(np.clip(score, -1.0, 1.0)), is_policy


def fetch_macro_news(max_items_per_query: int = 20) -> pd.DataFrame:
    """TR ve ABD/küresel makro başlıklarını çeker ve skorlar."""
    rows: list[dict] = []
    for q in MACRO_QUERIES:
        rss_url = f"https://news.google.com/rss/search?q={quote(q)}&hl=tr&gl=TR&ceid=TR:tr"
        for pub_dt, title in _parse_rss_entries(rss_url, max_items=max_items_per_query):
            sent, is_policy = score_macro_headline(title)
            rows.append(
                {
                    "published_at": pub_dt,
                    "date": pd.Timestamp(pub_dt.date()),
                    "title": title,
                    "macro_sentiment": sent,
                    "is_policy_event": is_policy,
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=["published_at", "date", "title", "macro_sentiment", "is_policy_event"]
        )

    return pd.DataFrame(rows).drop_duplicates(subset=["title", "date"])