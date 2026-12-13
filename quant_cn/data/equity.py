from __future__ import annotations

import time

import pandas as pd

from ..bars import append_today_bar, normalize_ohlcv
from .cache import read_cache, write_cache
from .sina_hq import fetch_hq


def _retry(fn, tries: int = 3, pause: float = 0.8):
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            last = e
            time.sleep(pause * (i + 1))
    raise last


def fetch_etf_history(symbol: str, start: str, end: str) -> pd.DataFrame:
    """symbol 如 sh510300。优先新浪基金日线，失败则新浪 A 股接口。"""
    import akshare as ak

    cached = read_cache("etf", symbol)
    def _sina_fund():
        return ak.fund_etf_hist_sina(symbol=symbol)

    def _sina_stock():
        return ak.stock_zh_a_hist_sina(symbol=symbol, period="daily", start_date=start, end_date=end, adjust="")

    df = None
    err = None
    try:
        df = _retry(_sina_fund)
    except Exception as e:
        err = e
        try:
            df = _retry(_sina_stock)
        except Exception as e2:
            err = e2
    if df is None or len(df) == 0:
        if cached is not None and len(cached):
            return normalize_ohlcv(cached)
        raise RuntimeError(f"无法获取 {symbol} 日线: {err}")
    out = normalize_ohlcv(df)
    out = out[(out["date"] >= pd.Timestamp(start)) & (out["date"] <= pd.Timestamp(end))]
    write_cache("etf", symbol, out)
    return out.reset_index(drop=True)


def fetch_index_history(symbol: str, start: str, end: str) -> pd.DataFrame:
    """symbol 如 sh000300。"""
    import akshare as ak

    cached = read_cache("index", symbol)
    try:
        df = _retry(lambda: ak.index_zh_daily_sina(symbol=symbol))
        out = normalize_ohlcv(df)
        out = out[(out["date"] >= pd.Timestamp(start)) & (out["date"] <= pd.Timestamp(end))]
        write_cache("index", symbol, out)
        return out.reset_index(drop=True)
    except Exception as e:
        if cached is not None and len(cached):
            return normalize_ohlcv(cached)
        raise RuntimeError(f"无法获取指数 {symbol} 日线: {e}") from e


def enrich_with_hq(bars: pd.DataFrame, hq: dict | None) -> pd.DataFrame:
    if not hq or not hq.get("date"):
        return bars
    return append_today_bar(bars, hq)


def hq_code(market: str, code: str) -> str:
    return f"{market}{code}"
