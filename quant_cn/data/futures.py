from __future__ import annotations

import time

import pandas as pd

from ..bars import normalize_ohlcv
from .cache import read_cache, write_cache


def _retry(fn, tries: int = 3, pause: float = 0.8):
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            last = e
            time.sleep(pause * (i + 1))
    raise last


def fetch_main_continuous(sina_symbol: str, start: str, end: str) -> pd.DataFrame:
    """新浪主力连续，如 AU0、RB0、IF0。仅用于信号，实盘下单当前主力合约。"""
    import akshare as ak

    cached = read_cache("fut", sina_symbol)
    try:
        df = _retry(lambda: ak.futures_main_sina(symbol=sina_symbol, start_date=start.replace("-", ""), end_date=end.replace("-", "")))
        out = normalize_ohlcv(df)
        write_cache("fut", sina_symbol, out)
        return out.reset_index(drop=True)
    except Exception as e:
        if cached is not None and len(cached):
            return normalize_ohlcv(cached)
        raise RuntimeError(f"无法获取期货连续 {sina_symbol}: {e}") from e


def fetch_curve(chinese_name: str) -> pd.DataFrame | None:
    """尝试拉取品种全部合约以估计期限结构。若合约列表陈旧则返回 None。"""
    import akshare as ak

    try:
        df = _retry(lambda: ak.futures_zh_realtime_sina(symbol=chinese_name))
    except Exception:
        return None
    if df is None or df.empty:
        return None
    work = df.copy()
    if "tradedate" in work.columns:
        work["tradedate"] = pd.to_datetime(work["tradedate"], errors="coerce")
        latest = work["tradedate"].max()
        if pd.isna(latest):
            return None
        # 若最新成交日早于 60 天，视为链数据陈旧
        if (pd.Timestamp.today().normalize() - latest).days > 60:
            return None
        work = work[work["tradedate"] >= latest - pd.Timedelta(days=5)]
    # 过滤连续合约与过期代码
    if "symbol" in work.columns:
        work = work[~work["symbol"].astype(str).str.endswith("0") | work["symbol"].astype(str).str.match(r".+\d{3,4}$")]
        # keep non-continuous: symbols like AU2612
        work = work[work["symbol"].astype(str).str.match(r"^[A-Za-z]{1,2}\d{3,4}$")]
    if work.empty:
        return None
    return work.reset_index(drop=True)


def term_structure_signal(curve: pd.DataFrame | None) -> dict:
    """用近月、次近月价格估计展期收益。backwardation（近高远低）对做多更友好。"""
    empty = {"available": False, "roll_yield": None, "shape": None, "front": None, "next": None, "note": "期限结构数据不可用，仅用趋势确认"}
    if curve is None or len(curve) < 2:
        return empty
    price_col = "trade" if "trade" in curve.columns else ("close" if "close" in curve.columns else None)
    if price_col is None:
        return empty
    work = curve.copy()
    work["_px"] = pd.to_numeric(work[price_col], errors="coerce")
    work = work[work["_px"] > 0]
    if "volume" in work.columns:
        work = work[pd.to_numeric(work["volume"], errors="coerce").fillna(0) > 0]
    if len(work) < 2:
        return empty
    # 按合约代码月份排序
    work["_code"] = work["symbol"].astype(str)
    work = work.sort_values("_code")
    front, nxt = work.iloc[0], work.iloc[1]
    p0, p1 = float(front["_px"]), float(nxt["_px"])
    if p1 <= 0:
        return empty
    # 粗略年化：（近-远）/远，未按精确月份差折算时只给方向
    raw = (p0 - p1) / p1
    shape = "backwardation" if raw > 0.001 else ("contango" if raw < -0.001 else "flat")
    return {
        "available": True,
        "roll_yield": raw,
        "shape": shape,
        "front": str(front["_code"]),
        "next": str(nxt["_code"]),
        "note": f"{front['_code']}相对{nxt['_code']}为{shape}，展期近似{raw:+.2%}",
    }
