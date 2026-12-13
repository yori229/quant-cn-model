from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .indicators import atr, donchian_prior, realized_vol, sma, tsmom_signs


@dataclass
class PositionPath:
    state: str = "FLAT"  # LONG / SHORT / FLAT
    system: str | None = None  # "20" or "55"
    entry_date: pd.Timestamp | None = None
    entry_price: float | None = None
    exit_date: pd.Timestamp | None = None
    exit_price: float | None = None
    changed_today: bool = False
    bars_held: int = 0


@dataclass
class InstrumentSignal:
    state: str
    status: str  # 新开 / 持有 / 退出 / 无信号
    direction: str
    system: str | None
    close: float
    entry_zone_low: float | None
    entry_zone_high: float | None
    stop: float | None
    invalidation: str
    atr: float | None
    realized_vol: float | None
    tsmom_score: float | None
    tsmom_windows: int
    donchian_20_high: float | None
    donchian_20_low: float | None
    donchian_55_high: float | None
    donchian_55_low: float | None
    strength: float
    near_breakout: str | None = None
    reason: str = ""
    kill: str = ""
    bars: int = 0
    extra: dict = field(default_factory=dict)


def _tsmom_ok(score: float, used: int, min_score: float, side: str) -> bool:
    if used <= 0 or np.isnan(score):
        return False
    thresh = min_score
    if used == 1:
        thresh = 0.99
    elif used == 2:
        thresh = 0.49
    return score >= thresh if side == "LONG" else score <= -thresh


def walk_channel_state(
    df: pd.DataFrame,
    cfg: dict,
    allow_short: bool,
    long_filter: pd.Series | None = None,
    short_filter: pd.Series | None = None,
    collect_daily: bool = False,
) -> tuple[pd.DataFrame, PositionPath]:
    """用 Turtle 风格 20/55 通道 + 10/20 退出，在历史上走一遍，得到当日状态。"""
    n = len(df)
    fast_e, slow_e = int(cfg["donchian_entry_fast"]), int(cfg["donchian_entry_slow"])
    fast_x, slow_x = int(cfg["donchian_exit_fast"]), int(cfg["donchian_exit_slow"])
    min_score = float(cfg["tsmom_min_score"])
    windows = list(cfg["tsmom_windows"])

    high, low, close = df["high"], df["low"], df["close"]
    d20h = donchian_prior(high, fast_e, "high")
    d20l = donchian_prior(low, fast_e, "low")
    d55h = donchian_prior(high, slow_e, "high")
    d55l = donchian_prior(low, slow_e, "low")
    x10l = donchian_prior(low, fast_x, "low")
    x10h = donchian_prior(high, fast_x, "high")
    x20l = donchian_prior(low, slow_x, "low")
    x20h = donchian_prior(high, slow_x, "high")
    ts = tsmom_signs(close, windows)

    if long_filter is None:
        long_filter = pd.Series(True, index=df.index)
    if short_filter is None:
        short_filter = pd.Series(True, index=df.index)

    state = "FLAT"
    system = None
    entry_date = entry_price = None
    prev_states = []
    held = 0

    for i in range(n):
        prev = state
        c = float(close.iloc[i])
        score = ts["score"].iloc[i]
        used = int(ts["windows_used"].iloc[i]) if not np.isnan(ts["windows_used"].iloc[i]) else 0
        lf = bool(long_filter.iloc[i])
        sf = bool(short_filter.iloc[i])

        if state == "FLAT":
            long_20 = not np.isnan(d20h.iloc[i]) and c >= float(d20h.iloc[i])
            long_55 = not np.isnan(d55h.iloc[i]) and c >= float(d55h.iloc[i])
            short_20 = not np.isnan(d20l.iloc[i]) and c <= float(d20l.iloc[i])
            short_55 = not np.isnan(d55l.iloc[i]) and c <= float(d55l.iloc[i])
            if (long_20 or long_55) and _tsmom_ok(score, used, min_score, "LONG") and lf:
                state = "LONG"
                system = "55" if long_55 else "20"
                entry_date, entry_price = df["date"].iloc[i], c
                held = 1
            elif allow_short and (short_20 or short_55) and _tsmom_ok(score, used, min_score, "SHORT") and sf:
                state = "SHORT"
                system = "55" if short_55 else "20"
                entry_date, entry_price = df["date"].iloc[i], c
                held = 1
        elif state == "LONG":
            exit_lvl = x20l.iloc[i] if system == "55" else x10l.iloc[i]
            if not np.isnan(exit_lvl) and c <= float(exit_lvl):
                state, system = "FLAT", None
                held = 0
            elif not lf and not np.isnan(x10l.iloc[i]) and c <= float(x10l.iloc[i]):
                # 体制转空后加快退出，但仍等 10 日低，避免盘中误杀
                state, system = "FLAT", None
                held = 0
            else:
                held += 1
        elif state == "SHORT":
            exit_lvl = x20h.iloc[i] if system == "55" else x10h.iloc[i]
            if not np.isnan(exit_lvl) and c >= float(exit_lvl):
                state, system = "FLAT", None
                held = 0
            else:
                held += 1
        prev_states.append((prev, state, system, entry_date, entry_price, held))

    path = PositionPath(state=state, system=system, entry_date=entry_date, entry_price=entry_price, bars_held=held)
    if n:
        prev, cur, *_ = prev_states[-1]
        path.changed_today = prev != cur
        if prev != "FLAT" and cur == "FLAT":
            path.exit_date = df["date"].iloc[-1]
            path.exit_price = float(close.iloc[-1])
            path.state = "FLAT"
            # 保留刚退出前的方向信息
            path.system = prev_states[-1][2] or prev
            path.extra_prev = prev  # type: ignore
            path._prev_state = prev
        else:
            path._prev_state = prev
    else:
        path._prev_state = "FLAT"

    aux = df.copy()
    aux["d20h"], aux["d20l"] = d20h, d20l
    aux["d55h"], aux["d55l"] = d55h, d55l
    aux["x10l"], aux["x10h"] = x10l, x10h
    aux["x20l"], aux["x20h"] = x20l, x20h
    aux["tsmom_score"] = ts["score"]
    aux["tsmom_windows"] = ts["windows_used"]
    for w in windows:
        if f"ret_{w}" in ts:
            aux[f"tsmom_ret_{w}"] = ts[f"ret_{w}"]
    aux["atr"] = atr(df, int(cfg["atr_window"]))
    aux["rvol"] = realized_vol(close, int(cfg["realized_vol_window"]), int(cfg["trading_days_per_year"]))
    aux["ma200"] = sma(close, int(cfg["ma_regime"]))
    if collect_daily and prev_states:
        aux["pos_prev"] = [t[0] for t in prev_states]
        aux["pos_state"] = [t[1] for t in prev_states]
        aux["pos_system"] = [t[2] for t in prev_states]
        aux["pos_entry_date"] = [t[3] for t in prev_states]
        aux["pos_entry_price"] = [t[4] for t in prev_states]
        aux["pos_held"] = [t[5] for t in prev_states]
    # 开仓时的初始止损（用于分批止盈的 R，不用后来收紧的移动止损反推）
    path.initial_stop = None
    path.entry_idx = None
    side = path.state if path.state in ("LONG", "SHORT") else getattr(path, "_prev_state", None)
    if path.entry_date is not None and side in ("LONG", "SHORT"):
        hits = aux.index[pd.to_datetime(aux["date"]) == pd.Timestamp(path.entry_date).normalize()]
        if len(hits):
            i = int(hits[0])
            path.entry_idx = i
            path.initial_stop = _initial_stop_at_entry(aux.iloc[i], path.system, side)
    return aux, path


def _initial_stop_at_entry(row, system: str | None, side: str):
    if side == "LONG":
        chan = _f(row, "x20l") if system == "55" else _f(row, "x10l")
        a = _f(row, "atr")
        close = float(row["close"])
        atr_stop = close - 2 * a if a else None
        return _tighter_stop(chan, atr_stop, "LONG")
    chan = _f(row, "x20h") if system == "55" else _f(row, "x10h")
    a = _f(row, "atr")
    close = float(row["close"])
    atr_stop = close + 2 * a if a else None
    return _tighter_stop(chan, atr_stop, "SHORT")


def build_instrument_signal(
    aux: pd.DataFrame,
    path: PositionPath,
    cfg: dict,
    allow_short: bool,
    label_long: str = "做多",
    label_short: str = "做空",
) -> InstrumentSignal:
    row = aux.iloc[-1]
    close = float(row["close"])
    a = float(row["atr"]) if not np.isnan(row["atr"]) else None
    rvol = float(row["rvol"]) if not np.isnan(row["rvol"]) else None
    score = float(row["tsmom_score"]) if not np.isnan(row["tsmom_score"]) else None
    used = int(row["tsmom_windows"]) if not np.isnan(row["tsmom_windows"]) else 0
    d20h = _f(row, "d20h")
    d20l = _f(row, "d20l")
    d55h = _f(row, "d55h")
    d55l = _f(row, "d55l")
    prev = getattr(path, "_prev_state", "FLAT")

    if path.changed_today and prev != "FLAT" and path.state == "FLAT":
        status = "退出"
        direction = "观望"
        state = "FLAT"
        stop = close
        entry_lo = entry_hi = path.entry_price
        invalidation = "通道退出已触发，信号失效"
        strength = 0.0
    elif path.state == "LONG":
        status = "新开" if path.changed_today or path.bars_held <= 1 else "持有"
        direction = label_long
        state = "LONG"
        # 止损：快系统用前 10 日低，慢系统用前 20 日低；并与 2*ATR 止损取更近者（更紧）
        chan = _f(row, "x20l") if path.system == "55" else _f(row, "x10l")
        atr_stop = close - 2 * a if a else None
        stop = _tighter_stop(chan, atr_stop, "LONG")
        # 进场区：突破位附近，不追超过 1.5*ATR
        brk = d55h if path.system == "55" else d20h
        entry_lo, entry_hi = _entry_zone(brk, close, a, "LONG")
        invalidation = f"收盘跌破{path.system and ('20日低' if path.system=='55' else '10日低')}或跌破止损价"
        strength = _strength(path.system, score, used, "LONG")
    elif path.state == "SHORT":
        status = "新开" if path.changed_today or path.bars_held <= 1 else "持有"
        direction = label_short
        state = "SHORT"
        chan = _f(row, "x20h") if path.system == "55" else _f(row, "x10h")
        atr_stop = close + 2 * a if a else None
        stop = _tighter_stop(chan, atr_stop, "SHORT")
        brk = d55l if path.system == "55" else d20l
        entry_lo, entry_hi = _entry_zone(brk, close, a, "SHORT")
        invalidation = f"收盘升破{path.system and ('20日高' if path.system=='55' else '10日高')}或升破止损价"
        strength = _strength(path.system, score, used, "SHORT")
    else:
        status = "无信号"
        direction = "观望"
        state = "FLAT"
        stop = entry_lo = entry_hi = None
        invalidation = "无有效通道突破，或动量/体制过滤未通过"
        strength = 0.0

    near = None
    if state == "FLAT" and a and d20h and d20l:
        if 0 <= d20h - close <= 0.5 * a:
            near = f"接近20日通道上沿{d20h:.4g}"
        elif 0 <= close - d20l <= 0.5 * a and allow_short:
            near = f"接近20日通道下沿{d20l:.4g}"

    reason = _reason(status, path, score, used, close)
    kill = "体制转空且收盘跌破10日低；或通道退出；或时间序列动量翻向后不再新开。默认不加仓摊薄。"
    return InstrumentSignal(
        state=state,
        status=status,
        direction=direction,
        system=path.system,
        close=close,
        entry_zone_low=entry_lo,
        entry_zone_high=entry_hi,
        stop=stop,
        invalidation=invalidation,
        atr=a,
        realized_vol=rvol,
        tsmom_score=score,
        tsmom_windows=used,
        donchian_20_high=d20h,
        donchian_20_low=d20l,
        donchian_55_high=d55h,
        donchian_55_low=d55l,
        strength=strength,
        near_breakout=near,
        reason=reason,
        kill=kill,
        bars=len(aux),
        extra={
            "entry_date": str(path.entry_date.date()) if path.entry_date is not None else None,
            "entry_price": path.entry_price,
            "initial_stop": getattr(path, "initial_stop", None),
            "bars_held": path.bars_held,
            "ma200": _f(row, "ma200"),
        },
    )


def _f(row, col) -> float | None:
    if col not in row.index or pd.isna(row[col]):
        return None
    return float(row[col])


def _tighter_stop(chan, atr_stop, side: str):
    vals = [v for v in (chan, atr_stop) if v is not None]
    if not vals:
        return None
    return max(vals) if side == "LONG" else min(vals)


def _entry_zone(breakout, close, a, side: str):
    if breakout is None:
        return close, close
    if a is None or a <= 0:
        return min(breakout, close), max(breakout, close)
    if side == "LONG":
        lo = breakout
        hi = breakout + 0.5 * a
        if close > breakout + 1.5 * a:
            # 已远离突破位，不再建议追价
            return None, None
        return lo, max(hi, min(close, hi))
    hi = breakout
    lo = breakout - 0.5 * a
    if close < breakout - 1.5 * a:
        return None, None
    return min(close, lo) if close >= lo else lo, hi


def _strength(system, score, used, side) -> float:
    base = 1.0 if system == "55" else 0.75
    if score is None or used <= 0:
        return base * 0.6
    align = min(1.0, abs(score))
    return round(base * (0.6 + 0.4 * align), 3)


def _reason(status, path, score, used, close) -> str:
    sc = f"TSMOM={score:+.2f}({used}窗)" if score is not None else "TSMOM不足"
    if status == "退出":
        return f"通道退出触发，此前{path._prev_state}，{sc}，收盘{close:g}"
    if path.state in ("LONG", "SHORT") and path.system:
        side = "上沿" if path.state == "LONG" else "下沿"
        verb = "突破" if status == "新开" else "仍位于"
        return f"{path.system}日通道{side}{verb}，{sc}，收盘{close:g}"
    return f"无符合规则的方向，{sc}，收盘{close:g}"
