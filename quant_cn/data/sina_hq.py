from __future__ import annotations

import time
from typing import Iterable

import requests

HEADERS = {
    "Referer": "https://finance.sina.com.cn",
    "User-Agent": "Mozilla/5.0 (compatible; quant-cn-model/0.1; +local)",
}


def fetch_hq(symbols: Iterable[str], pause: float = 0.2) -> dict[str, dict]:
    """拉取新浪 hq 快照。symbols 形如 sh510300、sz159915、sh000300。"""
    codes = [s.strip() for s in symbols if s]
    out: dict[str, dict] = {}
    if not codes:
        return out
    # 分批，避免 URL 过长
    for i in range(0, len(codes), 40):
        batch = codes[i : i + 40]
        url = "https://hq.sinajs.cn/list=" + ",".join(batch)
        r = requests.get(url, headers=HEADERS, timeout=20)
        r.encoding = "gbk"
        r.raise_for_status()
        for line in r.text.splitlines():
            if "hq_str_" not in line or "=" not in line:
                continue
            left, right = line.split("=", 1)
            code = left.split("hq_str_")[-1].strip()
            raw = right.strip().strip(";").strip().strip('"')
            if not raw:
                continue
            parts = raw.split(",")
            parsed = _parse(code, parts)
            if parsed:
                out[code] = parsed
        if i + 40 < len(codes):
            time.sleep(pause)
    return out


def _parse(code: str, p: list[str]) -> dict | None:
    # A股/ETF/指数: 名称,今开,昨收,最新,最高,最低,买一,卖一,成交量,成交额,...,日期,时间,状态
    if len(p) < 6:
        return None
    try:
        open_ = float(p[1]) if p[1] else None
        preclose = float(p[2]) if p[2] else None
        last = float(p[3]) if p[3] else None
        high = float(p[4]) if p[4] else None
        low = float(p[5]) if p[5] else None
        bid = float(p[6]) if len(p) > 6 and p[6] else None
        ask = float(p[7]) if len(p) > 7 and p[7] else None
        volume = float(p[8]) if len(p) > 8 and p[8] else 0.0
        amount = float(p[9]) if len(p) > 9 and p[9] else None
    except ValueError:
        return None
    date = p[-3] if len(p) >= 32 else None
    time_ = p[-2] if len(p) >= 32 else None
    status = p[-1] if len(p) >= 32 else None
    # 有些行日期在倒数第三，状态可能带额外字段；上面 ETF 样本是 date, time, status
    if len(p) >= 32:
        date, time_, status = p[30], p[31], p[32] if len(p) > 32 else ""
    if last is None or last <= 0:
        return None
    return {
        "code": code,
        "name": p[0],
        "open": open_,
        "preclose": preclose,
        "close": last,
        "high": high if high else last,
        "low": low if low else last,
        "bid": bid,
        "ask": ask,
        "volume": volume,
        "amount": amount,
        "date": date,
        "time": time_,
        "status": status,
    }


def is_halted(snap: dict | None) -> bool:
    if not snap:
        return False
    st = str(snap.get("status") or "")
    if st.startswith("01") or "停" in st:
        return True
    if (snap.get("volume") or 0) == 0 and (snap.get("close") or 0) > 0:
        # 成交量为零可能是停牌，也可能是尚未开盘
        return True
    return False


def is_limit_locked(snap: dict | None, threshold: float = 0.095) -> bool:
    if not snap or not snap.get("preclose"):
        return False
    pre = snap["preclose"]
    last = snap["close"]
    if pre <= 0:
        return False
    chg = (last / pre) - 1.0
    if abs(chg) < threshold:
        return False
    bid, ask = snap.get("bid"), snap.get("ask")
    # 涨停：买一接近最新且卖一空或远离；这里用涨跌幅接近限幅作为锁定近似
    return True
