from __future__ import annotations

import time
from typing import Any

import pandas as pd

from ..data.equity import enrich_with_hq, fetch_etf_history, fetch_index_history, hq_code
from ..data.sina_hq import fetch_hq, is_halted, is_limit_locked
from ..indicators import sma, tsmom_signs
from ..partial_tp import attach_and_maybe_override, evaluate_partial_tp, finalize_partial_sizes
from ..risk import apply_book_caps, cost_hurdle_ok, last_amount_average, size_etf
from ..signals import build_instrument_signal, walk_channel_state


def _asof_start(as_of: pd.Timestamp, lookback_days: int) -> str:
    return (as_of - pd.Timedelta(days=lookback_days)).strftime("%Y%m%d")


def compute_regime(index_bars: dict[str, pd.DataFrame], etf_bars: dict[str, pd.DataFrame], cfg: dict, as_of: pd.Timestamp) -> dict[str, Any]:
    primary = index_bars.get("000300")
    if primary is None or primary.empty:
        return {"name": "未知", "reason": "缺少沪深300日线，无法判断体制", "long_ok": False, "series": None}
    close = primary["close"]
    ma = sma(close, int(cfg["ma_regime"]))
    ts = tsmom_signs(close, list(cfg["tsmom_windows"]))
    last = primary.iloc[-1]
    last_close = float(last["close"])
    last_ma = float(ma.iloc[-1]) if not pd.isna(ma.iloc[-1]) else None
    ret_252 = None
    if "tsmom_ret_252" in ts.columns or "ret_252" in ts.columns:
        col = "ret_252" if "ret_252" in ts.columns else "ret_252"
    ret_252 = float(ts["ret_252"].iloc[-1]) if "ret_252" in ts.columns and not pd.isna(ts["ret_252"].iloc[-1]) else None
    score = float(ts["score"].iloc[-1]) if not pd.isna(ts["score"].iloc[-1]) else None

    # 广度：20日收益为正的 ETF 占比
    win = int(cfg["breadth_window"])
    signs = []
    for code, df in etf_bars.items():
        if df is None or len(df) <= win:
            continue
        r = float(df["close"].iloc[-1] / df["close"].iloc[-1 - win] - 1)
        signs.append(1 if r > 0 else 0)
    breadth = sum(signs) / len(signs) if signs else None

    above_ma = last_ma is not None and last_close > last_ma
    mom_pos = ret_252 is not None and ret_252 > 0
    mom_neg = ret_252 is not None and ret_252 < 0
    breadth_ok = breadth is not None and breadth >= float(cfg["breadth_on_threshold"])
    if above_ma and mom_pos and (breadth is None or breadth_ok):
        name = "多头体制"
        long_ok = True
    elif (not above_ma) and mom_neg:
        name = "空头体制"
        long_ok = False
    else:
        name = "混合体制"
        long_ok = True  # 允许开多，但须通道与动量同时成立（由信号引擎约束）
        if above_ma and mom_pos and breadth is not None and not breadth_ok:
            name = "混合体制（指数偏多但广度不足）"

    # 历史过滤序列：空头体制日不允许新开股票类多头
    hist = primary[["date", "close"]].copy()
    hist["ma200"] = ma
    hist["ret_252"] = ts["ret_252"] if "ret_252" in ts.columns else pd.NA
    hist["risk_off"] = (hist["close"] < hist["ma200"]) & (hist["ret_252"] < 0)
    reason = (
        f"沪深300收{last_close:.2f}，"
        + (f"MA200={last_ma:.2f}，" if last_ma else "MA200不足，")
        + (f"12个月动量{ret_252:+.1%}，" if ret_252 is not None else "12个月动量不足，")
        + (f"样本ETF中{breadth:.0%}近{win}日收正。" if breadth is not None else "广度不足。")
        + f"当前判定为{name}。"
    )
    return {
        "name": name,
        "reason": reason,
        "long_ok": long_ok,
        "above_ma": above_ma,
        "ret_252": ret_252,
        "tsmom_score": score,
        "breadth": breadth,
        "close": last_close,
        "ma200": last_ma,
        "risk_off_series": hist[["date", "risk_off"]],
        "as_of": str(as_of.date()),
    }


def run_equity(cfg: dict, as_of: pd.Timestamp, nav: float, logs: list[str]) -> dict[str, Any]:
    start = _asof_start(as_of, int(cfg["lookback_calendar_days"]))
    end = as_of.strftime("%Y%m%d")
    min_bars = int(cfg["min_bars"])
    defensive = set(cfg.get("defensive_etfs") or [])
    rt_cost = float(cfg["costs"]["etf_round_trip"])
    hurdle = float(cfg["costs"]["min_stop_to_cost_multiple"])

    index_bars: dict[str, pd.DataFrame] = {}
    etf_bars: dict[str, pd.DataFrame] = {}
    hq_codes = []
    for idx in cfg["index_universe"]:
        hq_codes.append(hq_code(idx["market"], idx["code"]))
    for etf in cfg["etf_universe"]:
        hq_codes.append(hq_code(etf["market"], etf["code"]))

    logs.append("拉取指数与ETF快照（新浪 hq）…")
    try:
        hq = fetch_hq(hq_codes)
        logs.append(f"快照成功 {len(hq)} 只")
    except Exception as e:
        hq = {}
        logs.append(f"快照失败，将仅用日线：{e}")

    for idx in cfg["index_universe"]:
        code, mkt, name = idx["code"], idx["market"], idx["name"]
        key = hq_code(mkt, code)
        try:
            bars = fetch_index_history(key, start, end)
            bars = enrich_with_hq(bars, hq.get(key))
            bars = bars[bars["date"] <= as_of].reset_index(drop=True)
            index_bars[code] = bars
            last = bars["date"].iloc[-1].date() if len(bars) else None
            logs.append(f"指数 {name} {code} 至 {last}，共 {len(bars)} 根")
        except Exception as e:
            logs.append(f"指数 {name} {code} 失败：{e}")
        time.sleep(0.25)

    for etf in cfg["etf_universe"]:
        code, mkt, name = etf["code"], etf["market"], etf["name"]
        key = hq_code(mkt, code)
        try:
            bars = fetch_etf_history(key, start, end)
            bars = enrich_with_hq(bars, hq.get(key))
            bars = bars[bars["date"] <= as_of].reset_index(drop=True)
            etf_bars[code] = bars
            last = bars["date"].iloc[-1].date() if len(bars) else None
            logs.append(f"ETF {name} {code} 至 {last}，共 {len(bars)} 根")
        except Exception as e:
            logs.append(f"ETF {name} {code} 失败：{e}")
        time.sleep(0.25)

    if not index_bars and not etf_bars:
        return {"ok": False, "error": "A股/ETF 日线全部不可用", "rows": [], "regime": None, "logs": logs}

    regime = compute_regime(index_bars, etf_bars, cfg, as_of)
    logs.append(regime["reason"])
    risk_off = regime.get("risk_off_series")

    rows = []
    for etf in cfg["etf_universe"]:
        code, name, theme = etf["code"], etf["name"], etf["theme"]
        df = etf_bars.get(code)
        snap = hq.get(hq_code(etf["market"], code))
        if df is None or len(df) < min_bars:
            logs.append(f"{name} {code} 样本不足（需至少 {min_bars} 根），跳过")
            continue
        if "ST" in name.upper() or str(name).startswith("ST") or "*ST" in str(name):
            logs.append(f"{name} {code} 为 ST，跳过")
            continue
        adv = last_amount_average(df, 20)
        if adv is not None and adv < float(cfg["min_etf_adv_cny"]):
            logs.append(f"{name} {code} 20日均成交额 {adv/1e8:.2f} 亿元，低于门槛，跳过")
            continue
        if snap and is_halted(snap) and (snap.get("volume") or 0) == 0 and str(snap.get("status", "")).startswith("01"):
            logs.append(f"{name} {code} 疑似停牌，跳过")
            continue
        limit_locked = bool(snap and is_limit_locked(snap, float(cfg["limit_lock_threshold"])))

        is_def = code in defensive
        if risk_off is not None:
            merged = df.merge(risk_off, on="date", how="left")
            long_filter = ~merged["risk_off"].fillna(False)
            if is_def:
                long_filter[:] = True
        else:
            long_filter = pd.Series(True, index=df.index)
            merged = df

        aux, path = walk_channel_state(df, cfg, allow_short=False, long_filter=long_filter)
        sig = build_instrument_signal(aux, path, cfg, allow_short=False)
        # 空头体制下股票类不新开
        if (not is_def) and (not regime["long_ok"]) and sig.status == "新开" and sig.state == "LONG":
            sig.status, sig.direction, sig.state = "回避", "回避", "FLAT"
            sig.reason = "空头体制下不新开股票/风格/行业ETF多头。" + sig.reason
            sig.entry_zone_low = sig.entry_zone_high = sig.stop = None
            sig.strength = 0
        if limit_locked and sig.status == "新开":
            sig.status, sig.direction = "回避", "回避"
            sig.reason = "疑似涨跌停锁定，不在此刻新开。" + sig.reason
            sig.entry_zone_low = sig.entry_zone_high = None

        tick = float((cfg.get("partial_take_profit") or {}).get("etf_tick") or 0.001)
        ptp = evaluate_partial_tp(aux, path, sig, cfg, tick)
        attach_and_maybe_override(sig, ptp, True)

        entry_mid = None
        if sig.status == "持有":
            entry_mid = sig.close
        elif sig.entry_zone_low and sig.entry_zone_high:
            entry_mid = (sig.entry_zone_low + sig.entry_zone_high) / 2
        elif sig.entry_zone_low:
            entry_mid = sig.entry_zone_low
        elif sig.status == "新开":
            entry_mid = sig.close

        size = None
        skip_cost = False
        if sig.status in ("新开", "持有") and sig.state == "LONG" and entry_mid and sig.stop:
            if not cost_hurdle_ok(entry_mid, sig.stop, rt_cost, hurdle):
                skip_cost = True
                sig.status, sig.direction = "回避", "回避"
                sig.reason = f"止损距离不足以覆盖约{rt_cost:.1%}往返成本的{hurdle}倍，不作为可执行信号。" + sig.reason
            else:
                size = size_etf(nav, entry_mid, sig.stop, int(etf.get("lot") or 100), float(cfg["max_name_weight"]), float(cfg["risk_fraction_per_name"]))

        row = _row_from_sig(
            market="A股ETF",
            instrument=code,
            name=name,
            theme=theme,
            sig=sig,
            size=size,
            as_of=as_of,
            data_asof=str(df["date"].iloc[-1].date()),
            cost=f"ETF往返成本假设{rt_cost:.1%}（含滑点）",
            horizon="20–60个交易日，每日复评",
            lot=int(etf.get("lot") or 100),
        )
        if skip_cost:
            row["size_note"] = "成本门槛未满足"
        row["_ptp"] = ptp
        row["tick"] = tick
        rows.append(row)

    rows = apply_book_caps(rows, cfg, nav)
    rows = finalize_partial_sizes(rows, cfg)
    return {"ok": True, "rows": rows, "regime": regime, "bars": etf_bars, "index_bars": index_bars, "logs": logs}


def fmt_px(x) -> str:
    if x is None:
        return "—"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    ax = abs(x)
    if ax >= 100:
        return f"{x:.2f}" if x != int(x) else f"{x:.0f}"
    if ax >= 10:
        return f"{x:.2f}"
    if ax >= 1:
        return f"{x:.3f}"
    return f"{x:.4f}".rstrip("0").rstrip(".")


def _row_from_sig(market, instrument, name, theme, sig, size, as_of, data_asof, cost, horizon, lot=100, multiplier=1, extra_note=""):
    zone = "—"
    if sig.status == "持有":
        ep = sig.extra.get("entry_price")
        if ep:
            zone = f"已持有（参考进场{fmt_px(ep)}，现价{fmt_px(sig.close)}）"
        else:
            zone = f"已持有（现价{fmt_px(sig.close)}）"
    elif sig.status == "退出":
        zone = f"已退出（现价{fmt_px(sig.close)}）"
    elif sig.entry_zone_low is None and sig.status == "新开" and sig.state != "FLAT":
        zone = "已远离突破位（超过1.5×ATR），不建议追价"
    elif sig.entry_zone_low is not None:
        hi = sig.entry_zone_high if sig.entry_zone_high is not None else sig.entry_zone_low
        zone = f"{fmt_px(sig.entry_zone_low)}–{fmt_px(hi)}"

    return {
        "as_of": str(as_of.date()),
        "market": market,
        "instrument": instrument,
        "instrument_name": name,
        "theme": theme,
        "direction": sig.direction,
        "status": sig.status,
        "entry_zone": zone,
        "entry_mid": (sig.entry_zone_low + (sig.entry_zone_high or sig.entry_zone_low)) / 2 if sig.entry_zone_low else (sig.close if sig.status == "持有" else None),
        "stop": sig.stop,
        "invalidation": sig.invalidation,
        "units": size.units if size else 0,
        "unit_label": size.unit_label if size else "",
        "suggested_size": (f"{size.units:.0f}{size.unit_label}（风险约{size.risk_fraction:.2%}净值，名义约{size.weight:.1%}）" if size and size.units else (size.note if size else "—")),
        "risk_fraction": size.risk_fraction if size else 0,
        "weight": size.weight if size else 0,
        "notional": size.notional if size else 0,
        "size_note": (size.note if size else "") + (("；" + extra_note) if extra_note else ""),
        "horizon": horizon,
        "reason": sig.reason + (f"；接近突破：{sig.near_breakout}" if sig.near_breakout else ""),
        "strength": sig.strength,
        "realized_vol": sig.realized_vol,
        "tsmom_score": sig.tsmom_score,
        "atr": sig.atr,
        "close": sig.close,
        "cost": cost,
        "data_asof": data_asof,
        "lot": lot,
        "multiplier": multiplier,
        "kill": sig.kill,
        "system": sig.system,
        "near_breakout": sig.near_breakout,
    }
