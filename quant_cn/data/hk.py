"""港股公开数据：新浪日线/快照、恒生指数、港交所每手、外汇局中间价。不使用东方财富作为默认源。"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from ..bars import append_today_bar, normalize_ohlcv
from .cache import read_cache, write_cache

HEADERS = {
    "Referer": "https://finance.sina.com.cn",
    "User-Agent": "Mozilla/5.0 (compatible; quant-cn-model/0.1; +local)",
}

HKEX_SECURITIES_XLSX = "https://www.hkex.com.hk/eng/services/trading/securities/securitieslists/ListOfSecurities.xlsx"
HSI_REVIEW_PDF = "https://www.hsi.com.hk/content/dam/wpb/hsil/en_hk/press_releases/content/20261120T174500.pdf"
SNAPSHOT_PATH = Path(__file__).with_name("hk_universe_snapshot.json")
HSTECH_EXPAND = pd.Timestamp("2026-12-07")


def normalize_hk_code(code: str | int) -> str:
    s = str(code).strip().upper().replace(".HK", "").replace("HK", "")
    s = "".join(ch for ch in s if ch.isdigit())
    return s.zfill(5)


def _retry(fn, tries: int = 3, pause: float = 0.8):
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            last = e
            time.sleep(pause * (i + 1))
    raise last


def fetch_hk_index_history(symbol: str, start: str, end: str) -> pd.DataFrame:
    """symbol 如 HSI、HSTECH。来源：akshare.index_hk_daily_sina（新浪）。"""
    import akshare as ak

    key = symbol.upper()
    cached = read_cache("hkindex", key)

    def _pull():
        return ak.index_hk_daily_sina(symbol=key)

    try:
        df = _retry(_pull)
        out = normalize_ohlcv(df)
        write_cache("hkindex", key, out)
    except Exception as e:
        if cached is not None and len(cached):
            out = normalize_ohlcv(cached)
        else:
            raise RuntimeError(f"无法获取港股指数 {key} 日线: {e}") from e
    out = out[(out["date"] >= pd.Timestamp(start)) & (out["date"] <= pd.Timestamp(end))]
    return out.reset_index(drop=True)


def fetch_hk_stock_history(symbol: str, start: str, end: str, adjust: str = "qfq") -> pd.DataFrame:
    """symbol 如 00700。默认前复权（新浪），最新一根价格与现价一致，便于通道/动量。"""
    import akshare as ak

    code = normalize_hk_code(symbol)
    cache_key = f"{code}_{adjust or 'raw'}"
    cached = read_cache("hkstock", cache_key)

    def _pull():
        return ak.stock_hk_hist_sina(symbol=code, period="daily", adjust=adjust or "")

    try:
        df = _retry(_pull)
        out = normalize_ohlcv(df)
        write_cache("hkstock", cache_key, out)
    except Exception as e:
        if cached is not None and len(cached):
            out = normalize_ohlcv(cached)
        else:
            raise RuntimeError(f"无法获取港股 {code} 日线: {e}") from e
    out = out[(out["date"] >= pd.Timestamp(start)) & (out["date"] <= pd.Timestamp(end))]
    return out.reset_index(drop=True)


def fetch_hkd_cny_safe(start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """国家外汇管理局人民币汇率中间价，港元栏为人民币/100港元。"""
    import akshare as ak

    cached = read_cache("fx", "safe_hkd_cny")
    try:
        df = _retry(ak.fx_central_parity_safe)
        if df is None or df.empty or "港元" not in df.columns:
            raise RuntimeError("外汇局中间价缺少港元栏")
        out = pd.DataFrame({
            "date": pd.to_datetime(df["日期"]).dt.tz_localize(None).dt.normalize(),
            "hkd_per_100_cny": pd.to_numeric(df["港元"], errors="coerce"),
        })
        out["hkd_cny"] = out["hkd_per_100_cny"] / 100.0
        out = out.dropna(subset=["date", "hkd_cny"]).sort_values("date").drop_duplicates("date")
        write_cache("fx", "safe_hkd_cny", out)
    except Exception as e:
        if cached is not None and len(cached):
            out = cached.copy()
            out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
        else:
            raise RuntimeError(f"无法获取港币兑人民币中间价: {e}") from e
    if start:
        out = out[out["date"] >= pd.Timestamp(start)]
    if end:
        out = out[out["date"] <= pd.Timestamp(end)]
    return out.reset_index(drop=True)


def fx_on_or_before(fx: pd.DataFrame, as_of: pd.Timestamp) -> tuple[float | None, pd.Timestamp | None]:
    if fx is None or fx.empty:
        return None, None
    sub = fx[fx["date"] <= pd.Timestamp(as_of).normalize()]
    if sub.empty:
        return None, None
    row = sub.iloc[-1]
    return float(row["hkd_cny"]), pd.Timestamp(row["date"])


def fetch_hkex_securities() -> pd.DataFrame:
    """港交所官方 List of Securities（每手、是否缴印花税、是否适用 VCM、交易货币）。"""
    cached = read_cache("hkex", "list_of_securities")
    try:
        r = requests.get(HKEX_SECURITIES_XLSX, headers={"User-Agent": HEADERS["User-Agent"]}, timeout=60)
        r.raise_for_status()
        from io import BytesIO

        raw = pd.read_excel(BytesIO(r.content), sheet_name=0, header=None)
        # 找表头行
        header_idx = None
        for i, row in raw.iterrows():
            vals = [str(v).strip() for v in row.tolist()]
            if any(v == "Stock Code" for v in vals) and any("Board Lot" in v for v in vals):
                header_idx = i
                break
        if header_idx is None:
            raise RuntimeError("港交所证券名单找不到表头")
        header_note = " ".join(str(v) for v in raw.iloc[:header_idx, 0].tolist() if pd.notna(v))
        df = raw.iloc[header_idx + 1 :].copy()
        df.columns = [str(c).replace("\n", " ").strip() for c in raw.iloc[header_idx]]
        def _col(*cands):
            for c in df.columns:
                cl = c.lower()
                for k in cands:
                    if k.lower() in cl or k == c:
                        return c
            return None

        code_c = _col("Stock Code")
        name_c = _col("Name of Securities")
        cat_c = _col("Category")
        lot_c = _col("Board Lot")
        stamp_c = _col("Subject to Stamp Duty")
        vcm_c = _col("VCM Eligible")
        ccy_c = _col("Trading Currency")
        out = pd.DataFrame({
            "code": df[code_c].map(lambda x: normalize_hk_code(x) if pd.notna(x) else None),
            "name_en": df[name_c].astype(str) if name_c else "",
            "category": df[cat_c].astype(str) if cat_c else "",
            "lot_raw": df[lot_c] if lot_c else None,
            "stamp_duty": df[stamp_c].astype(str).str.upper().str.startswith("Y") if stamp_c else True,
            "vcm_eligible": df[vcm_c].astype(str).str.upper().str.startswith("Y") if vcm_c else False,
            "currency": df[ccy_c].astype(str).str.upper() if ccy_c else "HKD",
        })
        out["lot"] = (
            out["lot_raw"].astype(str).str.replace(",", "", regex=False).str.replace(" ", "", regex=False)
        )
        out["lot"] = pd.to_numeric(out["lot"], errors="coerce")
        out = out[out["code"].notna() & out["code"].str.fullmatch(r"\d{5}")]
        out = out.drop_duplicates("code")
        out["source_note"] = header_note
        write_cache("hkex", "list_of_securities", out.drop(columns=["lot_raw"]))
        return out.drop(columns=["lot_raw"]).reset_index(drop=True)
    except Exception as e:
        if cached is not None and len(cached):
            cached = cached.copy()
            if "code" in cached.columns:
                cached["code"] = cached["code"].map(lambda x: normalize_hk_code(x) if pd.notna(x) else None)
            return cached
        raise RuntimeError(f"无法获取港交所证券名单（每手股数）: {e}") from e


def load_universe_snapshot() -> dict[str, Any]:
    return json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))


def select_universe(as_of: pd.Timestamp, snapshot: dict | None = None) -> list[dict[str, Any]]:
    snap = snapshot or load_universe_snapshot()
    as_of = pd.Timestamp(as_of).normalize()
    use_expanded = as_of >= HSTECH_EXPAND
    out = []
    for m in snap["members"]:
        in_hstech = m.get("hstech_from_2026_12_07") if use_expanded else m.get("hstech_current")
        if m.get("in_hsi") or in_hstech:
            item = dict(m)
            item["in_hstech_asof"] = bool(in_hstech)
            out.append(item)
    return out


def fetch_hk_hq(codes: list[str], pause: float = 0.2) -> dict[str, dict]:
    """新浪 rt_hk 快照。字段与 A 股 hq 不同，单独解析。"""
    out: dict[str, dict] = {}
    norm = [normalize_hk_code(c) for c in codes if c]
    if not norm:
        return out
    for i in range(0, len(norm), 40):
        batch = norm[i : i + 40]
        url = "https://hq.sinajs.cn/list=" + ",".join(f"rt_hk{c}" for c in batch)
        r = requests.get(url, headers=HEADERS, timeout=20)
        r.encoding = "gbk"
        r.raise_for_status()
        for line in r.text.splitlines():
            if "hq_str_" not in line or "=" not in line:
                continue
            left, right = line.split("=", 1)
            raw_code = left.split("hq_str_")[-1].strip()
            code = raw_code.replace("rt_hk", "").replace("hk", "")
            code = normalize_hk_code(code)
            raw = right.strip().strip(";").strip().strip('"')
            if not raw:
                continue
            parsed = _parse_hk_hq(code, raw.split(","))
            if parsed:
                out[code] = parsed
        if i + 40 < len(norm):
            time.sleep(pause)
    return out


def _parse_hk_hq(code: str, p: list[str]) -> dict | None:
    # 英文名,中文名,今开,昨收,最高,最低,最新,涨跌额,涨跌幅,买一,卖一,成交额,成交量,...,日期,时间
    if len(p) < 7:
        return None
    def f(i):
        try:
            return float(p[i]) if i < len(p) and p[i] not in ("", "0.000") else None
        except ValueError:
            return None

    last = f(6)
    if last is None or last <= 0:
        last = f(3)
    if last is None or last <= 0:
        return None
    date = p[17] if len(p) > 17 else None
    time_ = p[18] if len(p) > 18 else None
    # 部分行日期在更后位置
    for tok in p:
        if tok and len(tok) >= 10 and tok[4] == "/" and tok[7] == "/":
            date = tok
            break
    open_ = f(2)
    preclose = f(3)
    high = f(4) or last
    low = f(5) or last
    amount = f(11)
    volume = f(12) or 0.0
    return {
        "code": code,
        "name_en": p[0],
        "name": p[1] if len(p) > 1 else p[0],
        "open": open_,
        "preclose": preclose,
        "close": last,
        "high": high,
        "low": low,
        "bid": f(9),
        "ask": f(10),
        "amount": amount,
        "volume": volume,
        "date": date.replace("/", "-") if date else None,
        "time": time_,
        "status": p[-1] if p else "",
    }


def enrich_with_hq(bars: pd.DataFrame, hq: dict | None) -> pd.DataFrame:
    if not hq or not hq.get("date"):
        return bars
    return append_today_bar(bars, hq)


def is_hk_halted(snap: dict | None, hsi_traded_today: bool = False) -> bool:
    if not snap:
        return False
    name = str(snap.get("name") or "")
    if "停牌" in name or "暫停" in name or "暂停" in name:
        return True
    if hsi_traded_today and (snap.get("volume") or 0) == 0:
        return True
    return False
