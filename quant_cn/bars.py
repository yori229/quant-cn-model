from __future__ import annotations

import pandas as pd

OHLCV_COLS = ["date", "open", "high", "low", "close", "volume"]


def _pick(df: pd.DataFrame, names: list[str]) -> str | None:
    lower = {str(c).strip().lower(): c for c in df.columns}
    for n in names:
        if n in df.columns:
            return n
        if n.lower() in lower:
            return lower[n.lower()]
    return None


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=OHLCV_COLS)
    out = pd.DataFrame()
    date_col = _pick(df, ["date", "日期", "时间", "trade_date", "datetime"])
    if date_col is None:
        raise ValueError(f"找不到日期列: {list(df.columns)}")
    out["date"] = pd.to_datetime(df[date_col]).dt.tz_localize(None).dt.normalize()
    mapping = {
        "open": ["open", "开盘", "开盘价"],
        "high": ["high", "最高", "最高价"],
        "low": ["low", "最低", "最低价"],
        "close": ["close", "收盘", "收盘价"],
        "volume": ["volume", "成交量", "vol"],
    }
    for dest, cands in mapping.items():
        src = _pick(df, cands)
        out[dest] = pd.to_numeric(df[src], errors="coerce") if src else pd.NA
    amount_col = _pick(df, ["amount", "成交额", "turnover"])
    if amount_col:
        out["amount"] = pd.to_numeric(df[amount_col], errors="coerce")
    oi_col = _pick(df, ["oi", "hold", "持仓量", "position"])
    if oi_col:
        out["oi"] = pd.to_numeric(df[oi_col], errors="coerce")
    settle_col = _pick(df, ["settle", "settlement", "动态结算价", "结算价"])
    if settle_col:
        out["settle"] = pd.to_numeric(df[settle_col], errors="coerce")
    out = out.dropna(subset=["date", "close"]).sort_values("date")
    out = out.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    for col in ["open", "high", "low"]:
        out[col] = out[col].fillna(out["close"])
    out["volume"] = out["volume"].fillna(0)
    return out


def append_today_bar(hist: pd.DataFrame, today: dict) -> pd.DataFrame:
    """用当日快照补全日线尚未更新的最后一根K。"""
    if not today or today.get("close") is None:
        return hist
    day = pd.Timestamp(today["date"]).normalize()
    bar = {
        "date": day,
        "open": float(today.get("open") or today["close"]),
        "high": float(today.get("high") or today["close"]),
        "low": float(today.get("low") or today["close"]),
        "close": float(today["close"]),
        "volume": float(today.get("volume") or 0),
    }
    if "amount" in today and today["amount"] is not None:
        bar["amount"] = float(today["amount"])
    if hist is None or hist.empty:
        return normalize_ohlcv(pd.DataFrame([bar]))
    hist = hist.copy()
    last = hist["date"].max()
    if day < last:
        return hist
    if day == last:
        hist.loc[hist["date"] == day, list(bar.keys())] = [bar[k] for k in bar]
        return normalize_ohlcv(hist)
    extra = {c: bar.get(c) for c in hist.columns}
    extra.update(bar)
    return normalize_ohlcv(pd.concat([hist, pd.DataFrame([extra])], ignore_index=True))
