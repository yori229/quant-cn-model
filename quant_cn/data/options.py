from __future__ import annotations

import time
from typing import Any

import pandas as pd

from ..indicators import fourth_wednesday
from .cache import write_cache


def _retry(fn, tries: int = 3, pause: float = 0.6):
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            last = e
            time.sleep(pause * (i + 1))
    raise last


def greeks_to_dict(df: pd.DataFrame) -> dict[str, Any]:
    return {str(k).strip(): v for k, v in zip(df["字段"], df["值"])}


def pick_expiry_month(months: list[str], as_of: pd.Timestamp, min_dte: int = 7) -> str | None:
    """months 形如 202612。避开到期日不足 min_dte 的近月（含到期日当天）。"""
    usable = []
    for m in months:
        m = str(m).strip()
        if len(m) != 6 or not m.isdigit():
            continue
        year, mon = int(m[:4]), int(m[4:])
        expiry = fourth_wednesday(year, mon)
        dte = (expiry.normalize() - as_of.normalize()).days
        if dte >= min_dte:
            usable.append((dte, m, expiry))
    if not usable:
        return None
    usable.sort()
    return usable[0][1]


def fetch_months(sina_list: str) -> list[str]:
    import akshare as ak

    df = _retry(lambda: ak.option_sse_list_sina(symbol=sina_list, exchange="null"))
    if df is None or df.empty:
        return []
    col = df.columns[0]
    return [str(x) for x in df[col].tolist()]


def fetch_codes(underlying: str, month: str) -> tuple[list[str], list[str]]:
    import akshare as ak

    calls = _retry(lambda: ak.option_sse_codes_sina(symbol="看涨期权", trade_date=month, underlying=underlying))
    puts = _retry(lambda: ak.option_sse_codes_sina(symbol="看跌期权", trade_date=month, underlying=underlying))
    c = [str(x) for x in calls["期权代码"].tolist()] if calls is not None and len(calls) else []
    p = [str(x) for x in puts["期权代码"].tolist()] if puts is not None and len(puts) else []
    return c, p


def fetch_chain(codes: list[str], pause: float = 0.12) -> pd.DataFrame:
    import akshare as ak

    rows = []
    for i, code in enumerate(codes):
        try:
            g = _retry(lambda c=code: ak.option_sse_greeks_sina(symbol=c), tries=2, pause=0.4)
            d = greeks_to_dict(g)
            rows.append({
                "code": code,
                "name": d.get("期权合约简称"),
                "trade_code": d.get("交易代码"),
                "strike": _num(d.get("行权价")),
                "last": _num(d.get("最新价")),
                "iv": _num(d.get("隐含波动率")),
                "delta": _num(d.get("Delta")),
                "gamma": _num(d.get("Gamma")),
                "theta": _num(d.get("Theta")),
                "vega": _num(d.get("Vega")),
                "volume": _num(d.get("成交量")),
                "high": _num(d.get("最高价")),
                "low": _num(d.get("最低价")),
            })
        except Exception:
            continue
        time.sleep(pause)
    df = pd.DataFrame(rows)
    if not df.empty:
        write_cache("opt_chain", codes[0][:4] + "_" + str(len(codes)), df)
    return df


def _num(x):
    try:
        if x is None or x == "":
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def atm_iv(chain: pd.DataFrame, spot: float) -> dict:
    out = {"atm_iv": None, "atm_strike": None, "call_iv": None, "put_iv": None, "note": "无可用隐含波动率"}
    if chain is None or chain.empty or not spot:
        return out
    work = chain.dropna(subset=["strike"]).copy()
    # 过滤明显失效的深度实值 IV（接近 0）
    work["iv_sane"] = work["iv"].where((work["iv"] >= 0.05) & (work["iv"] <= 1.5))
    work["dist"] = (work["strike"] - spot).abs()
    # 认购、认沽分开，取最接近平值且 IV 合理的
    def _side(name_kw):
        sub = work[work["name"].astype(str).str.contains(name_kw, na=False)]
        sub = sub[sub["iv_sane"].notna()]
        if sub.empty:
            return None
        return sub.sort_values(["dist", "volume"], ascending=[True, False]).iloc[0]

    call = _side("购")
    put = _side("沽")
    ivs = []
    if call is not None:
        out["call_iv"] = float(call["iv_sane"])
        out["atm_strike"] = float(call["strike"])
        ivs.append(out["call_iv"])
    if put is not None:
        out["put_iv"] = float(put["iv_sane"])
        if out["atm_strike"] is None:
            out["atm_strike"] = float(put["strike"])
        ivs.append(out["put_iv"])
    if ivs:
        out["atm_iv"] = sum(ivs) / len(ivs)
        out["note"] = f"平值附近行权价{out['atm_strike']:g}，ATM IV={out['atm_iv']:.1%}"
    return out
