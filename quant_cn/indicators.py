from __future__ import annotations

import numpy as np
import pandas as pd


def atr(df: pd.DataFrame, window: int = 20) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev = close.shift(1)
    tr = pd.concat([(high - low).abs(), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / window, adjust=False).mean()


def realized_vol(close: pd.Series, window: int = 20, periods: int = 242) -> pd.Series:
    ret = np.log(close / close.shift(1))
    return ret.rolling(window).std(ddof=1) * np.sqrt(periods)


def donchian_prior(series: pd.Series, window: int, how: str) -> pd.Series:
    rolled = series.shift(1).rolling(window, min_periods=window)
    return rolled.max() if how == "high" else rolled.min()


def tsmom_signs(close: pd.Series, windows: list[int]) -> pd.DataFrame:
    out = pd.DataFrame(index=close.index)
    for w in windows:
        ret = close / close.shift(w) - 1.0
        out[f"ret_{w}"] = ret
        out[f"sign_{w}"] = np.where(ret > 0, 1.0, np.where(ret < 0, -1.0, 0.0))
        out.loc[ret.isna(), f"sign_{w}"] = np.nan
    sign_cols = [c for c in out.columns if c.startswith("sign_")]
    out["score"] = out[sign_cols].mean(axis=1, skipna=True)
    out["windows_used"] = out[sign_cols].notna().sum(axis=1)
    return out


def sma(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window, min_periods=window).mean()


def fourth_wednesday(year: int, month: int) -> pd.Timestamp:
    d = pd.Timestamp(year=year, month=month, day=1)
    # weekday: Mon=0 ... Wed=2
    first_wed = d + pd.Timedelta(days=(2 - d.weekday()) % 7)
    return first_wed + pd.Timedelta(days=21)
