"""分批止盈：按开仓时的初始 R 计算 2R 目标，只减仓一次。不代为下单。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

import pandas as pd

from .signals import _tighter_stop, _f


def _ptp_cfg(cfg: dict) -> dict:
    p = dict(cfg.get("partial_take_profit") or {})
    p.setdefault("enabled", True)
    p.setdefault("r_multiple", 2.0)
    p.setdefault("reduce_fraction", 0.5)
    p.setdefault("once_only", True)
    p.setdefault("same_day_ambiguity", "full_stop")
    p.setdefault("etf_tick", 0.001)
    return p


def round_to_tick(price: float, tick: float | None, side: str) -> float:
    """多头止盈向上取整到最小变动价位，空头止盈向下取整。"""
    if price is None or tick is None or tick <= 0:
        return price
    q = Decimal(str(price)) / Decimal(str(tick))
    mode = ROUND_CEILING if side == "LONG" else ROUND_FLOOR
    q = q.to_integral_value(rounding=mode)
    return float(q * Decimal(str(tick)))


def initial_stop_at(aux: pd.DataFrame, i: int, system: str | None, side: str) -> float | None:
    row = aux.iloc[i]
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


def _day_stop(aux: pd.DataFrame, i: int, system: str | None, side: str) -> tuple[float | None, float | None]:
    """用前一日收盘与前一日 ATR、以及当日可用的通道退出位，得到当日可执行止损。"""
    row = aux.iloc[i]
    if side == "LONG":
        chan = _f(row, "x20l") if system == "55" else _f(row, "x10l")
    else:
        chan = _f(row, "x20h") if system == "55" else _f(row, "x10h")
    if i <= 0:
        return chan, chan
    prev = aux.iloc[i - 1]
    prev_close = float(prev["close"])
    prev_atr = _f(prev, "atr")
    if prev_atr:
        atr_stop = prev_close - 2 * prev_atr if side == "LONG" else prev_close + 2 * prev_atr
    else:
        atr_stop = None
    return _tighter_stop(chan, atr_stop, side), chan


def target_price(entry: float, r: float, multiple: float, side: str, tick: float | None) -> float:
    raw = entry + multiple * r if side == "LONG" else entry - multiple * r
    return round_to_tick(raw, tick, side)


@dataclass
class PartialTP:
    enabled: bool = True
    side: str | None = None
    hist_entry: float | None = None
    hist_initial_stop: float | None = None
    hist_r: float | None = None
    hist_tp: float | None = None
    today_entry: float | None = None
    today_r: float | None = None
    today_tp: float | None = None
    tp_hit: bool = False
    tp_hit_date: str | None = None
    already_reduced: bool = False
    same_day_adverse: bool = False
    adverse_date: str | None = None
    overlay_exited: bool = False
    overlay_exit_date: str | None = None
    overlay_exit_reason: str | None = None
    override_status: str | None = None
    tick: float | None = None
    eligible: bool | None = None
    close_units: float | None = None
    remain_units: float | None = None
    remain_stop: float | None = None
    action: str = ""
    note: str = ""
    extra: dict = field(default_factory=dict)


def evaluate_partial_tp(
    aux: pd.DataFrame,
    path,
    sig,
    cfg: dict,
    tick: float | None,
) -> PartialTP:
    pcfg = _ptp_cfg(cfg)
    out = PartialTP(enabled=bool(pcfg["enabled"]), tick=tick)
    if not out.enabled:
        out.action = "分批止盈已关闭"
        return out

    side = path.state if path.state in ("LONG", "SHORT") else getattr(path, "_prev_state", None)
    if side not in ("LONG", "SHORT"):
        return out
    out.side = side
    entry = path.entry_price
    if entry is None or path.entry_date is None:
        return out

    dates = pd.to_datetime(aux["date"])
    matches = aux.index[dates == pd.Timestamp(path.entry_date).normalize()]
    if len(matches) == 0:
        return out
    entry_idx = int(matches[0])
    system = path.system if path.state in ("LONG", "SHORT") else path.system
    init_stop = getattr(path, "initial_stop", None) or initial_stop_at(aux, entry_idx, system, side)
    if init_stop is None:
        out.note = "缺少开仓时初始止损，无法计算 R"
        return out

    r = abs(float(entry) - float(init_stop))
    if r <= 0:
        out.note = "初始止损距离为 0，无法计算分批目标"
        return out

    multiple = float(pcfg["r_multiple"])
    out.hist_entry = float(entry)
    out.hist_initial_stop = float(init_stop)
    out.hist_r = r
    out.hist_tp = target_price(float(entry), r, multiple, side, tick)

    # 今日中途进场：用当日收盘作参考进场价，R 用当日止损距离（不是用已收紧止损反推历史目标）
    if sig.status in ("新开", "持有") and sig.stop is not None:
        out.today_entry = float(sig.close)
        out.today_r = abs(float(sig.close) - float(sig.stop))
        if out.today_r > 0:
            out.today_tp = target_price(out.today_entry, out.today_r, multiple, side, tick)
    elif sig.status == "退出" and sig.stop is not None:
        # 退出行仍给出历史 2R；若以当日收盘进场则没有继续持有的今日目标
        pass

    n = len(aux)
    reduced = False
    for i in range(entry_idx + 1, n):
        stop_i, chan_i = _day_stop(aux, i, system, side)
        hi = float(aux["high"].iloc[i])
        lo = float(aux["low"].iloc[i])
        cl = float(aux["close"].iloc[i])
        hit_tp = hi >= out.hist_tp if side == "LONG" else lo <= out.hist_tp
        hit_stop = False
        if stop_i is not None:
            hit_stop = lo <= stop_i if side == "LONG" else hi >= stop_i
        if chan_i is not None:
            if side == "LONG" and cl <= chan_i:
                hit_stop = True
            if side == "SHORT" and cl >= chan_i:
                hit_stop = True
        day = str(pd.Timestamp(aux["date"].iloc[i]).date())
        if hit_tp and hit_stop and not reduced:
            out.same_day_adverse = True
            out.adverse_date = day
            out.overlay_exited = True
            out.overlay_exit_date = day
            out.overlay_exit_reason = "same_day_adverse"
            break
        if hit_stop:
            out.overlay_exited = True
            out.overlay_exit_date = day
            out.overlay_exit_reason = "stop" if not reduced else "remain_stop"
            break
        if hit_tp and not reduced:
            reduced = True
            out.tp_hit = True
            out.already_reduced = True
            out.tp_hit_date = day
            if not pcfg.get("once_only", True):
                continue

    last_day = str(pd.Timestamp(aux["date"].iloc[-1]).date()) if n else None
    if out.overlay_exited:
        if out.overlay_exit_date == last_day:
            out.override_status = "退出"
        else:
            out.override_status = "无信号"
    return out


def split_units(units: float, lot: int, fraction: float) -> tuple[bool, float, float, str]:
    """按可交易单位向下取整；至少平 1 个单位且至少剩 1 个单位，否则不分批。"""
    lot = int(lot or 1)
    if units is None or units <= 0:
        return False, 0, 0, "无建议仓位，无法分批"
    n_lots = int(math.floor(float(units) / lot))
    if n_lots < 2:
        return False, 0, float(units), "建议仓位不足 2 个可交易单位，不做分批，整仓只走移动止损"
    close_lots = int(math.floor(n_lots * fraction))
    close_lots = max(close_lots, 1)
    remain_lots = n_lots - close_lots
    if remain_lots < 1:
        close_lots = n_lots - 1
        remain_lots = 1
    return True, float(close_lots * lot), float(remain_lots * lot), ""


def _fmt(x) -> str:
    if x is None:
        return "—"
    ax = abs(float(x))
    if ax >= 100:
        return f"{float(x):.2f}" if float(x) != int(float(x)) else f"{int(round(float(x)))}"
    if ax >= 10:
        return f"{float(x):.2f}"
    if ax >= 1:
        return f"{float(x):.3f}"
    return f"{float(x):.4f}".rstrip("0").rstrip(".")


def describe_targets(ptp: PartialTP, multiple: float | None = None) -> str:
    parts = []
    if ptp.hist_tp is not None:
        parts.append(
            f"按规则历史进场的{int(multiple or 2)}R价{_fmt(ptp.hist_tp)}"
            f"（进场{_fmt(ptp.hist_entry)}，初始止损{_fmt(ptp.hist_initial_stop)}，R={_fmt(ptp.hist_r)}）"
        )
    if ptp.today_tp is not None:
        parts.append(
            f"若今日才进场的{int(multiple or 2)}R价{_fmt(ptp.today_tp)}"
            f"（参考进场{_fmt(ptp.today_entry)}，当日止损距离R={_fmt(ptp.today_r)}）"
        )
    return "；".join(parts)


def finalize_partial_sizes(rows: list[dict], cfg: dict) -> list[dict]:
    pcfg = _ptp_cfg(cfg)
    if not pcfg.get("enabled", True):
        return rows
    multiple = float(pcfg["r_multiple"])
    frac = float(pcfg["reduce_fraction"])
    for r in rows:
        ptp: PartialTP | None = r.get("_ptp")
        if ptp is None or not ptp.enabled or ptp.hist_tp is None:
            if r.get("market") == "场内期权" and not r.get("partial_plan"):
                r["tp_2r_hist"] = "—"
                r["tp_2r_today"] = "—"
                r["partial_plan"] = (
                    "期权限定风险结构按张数取整，净头寸不足 2 张则不分批，整仓只走标的或结构的移动/失效规则；"
                    "达到分批条件时只减仓一次。本报告未给出具体张数，请按账户风险自行换算。"
                )
            continue

        lot = int(r.get("lot") or (1 if r.get("unit_label") == "手" else 100))
        units = r.get("units") or 0
        label = r.get("unit_label") or ""
        remain_stop = r.get("stop")
        ptp.remain_stop = remain_stop
        eligible, close_u, remain_u, why = split_units(units, lot, frac)
        ptp.eligible = eligible
        ptp.close_units = close_u
        ptp.remain_units = remain_u
        targets = describe_targets(ptp, multiple)
        status = r.get("status")

        crossed = bool(ptp.tp_hit)
        px = r.get("close")
        if (not crossed) and ptp.hist_tp is not None and px is not None and ptp.side:
            if ptp.side == "LONG" and float(px) >= ptp.hist_tp:
                crossed = True
            if ptp.side == "SHORT" and float(px) <= ptp.hist_tp:
                crossed = True
        if ptp.same_day_adverse:
            plan = (
                f"日内同时触及{int(multiple)}R与止损（{ptp.adverse_date}），"
                f"按对持仓人不利处理：视为整仓止损退出，不假设已完成止盈。{targets}"
            )
        elif not eligible:
            prefix = ""
            if crossed:
                prefix = f"价格已触及或穿越历史{int(multiple)}R价{_fmt(ptp.hist_tp)}，但"
            plan = f"{prefix}{why}。{targets}。每笔只分批一次，默认不加仓摊薄。"
        elif ptp.already_reduced:
            plan = (
                f"规则显示已于{ptp.tp_hit_date}触及历史{int(multiple)}R价{_fmt(ptp.hist_tp)}。"
                f"若账户仍是整仓，应平{close_u:.0f}{label}，剩余{remain_u:.0f}{label}，"
                f"剩余仓位移动止损{_fmt(remain_stop)}，不再设第二个固定止盈。"
                f"若已减过一次仓，则不再因价格继续有利再平一半。{targets}"
            )
        elif status in ("新开", "持有"):
            plan = (
                f"尚未触及历史{int(multiple)}R价{_fmt(ptp.hist_tp)}。触及后平{close_u:.0f}{label}，"
                f"剩余{remain_u:.0f}{label}只走移动止损（当前止损{_fmt(remain_stop)}），不再设第二个固定止盈。"
                f"{targets}。每笔只分批一次。"
            )
        else:
            plan = targets or why

        ptp.action = plan
        ptp.note = plan
        r["tp_2r_hist"] = _fmt(ptp.hist_tp) if ptp.hist_tp is not None else "—"
        r["tp_2r_today"] = _fmt(ptp.today_tp) if ptp.today_tp is not None else "—"
        r["partial_plan"] = plan
        r["partial_close_units"] = close_u if eligible else 0
        r["partial_remain_units"] = remain_u if eligible else units
        r["hist_r"] = ptp.hist_r
        r["today_r"] = ptp.today_r
        if eligible and ptp.already_reduced and status in ("新开", "持有"):
            base = r.get("suggested_size") or ""
            r["suggested_size"] = (
                f"{base}；已触及{int(multiple)}R，应平{close_u:.0f}{label}，"
                f"剩余{remain_u:.0f}{label}，剩余止损{_fmt(remain_stop)}"
            )
        elif not eligible and units and status in ("新开", "持有"):
            base = r.get("suggested_size") or ""
            if "不足" not in str(base) or units >= 1:
                r["suggested_size"] = f"{base}；不足2个可交易单位，不做分批，整仓只走移动止损"
        if ptp.override_status == "退出" and ptp.same_day_adverse:
            r["invalidation"] = f"日内同时触及{int(multiple)}R与止损，按不利处理视为整仓止损，信号失效"
        r.pop("_ptp", None)
    return rows


def attach_and_maybe_override(sig, ptp: PartialTP, as_of_last: bool) -> None:
    if not ptp or not ptp.enabled:
        return
    if ptp.override_status == "退出":
        sig.status = "退出"
        sig.direction = "观望"
        sig.invalidation = "移动止损或同日2R与止损不利处理，信号失效"
        if ptp.same_day_adverse:
            sig.reason = (
                f"日内同时触及2R与止损（{ptp.adverse_date}），按不利处理视为整仓止损退出，不计入已完成止盈。"
                + (sig.reason or "")
            )
        else:
            sig.reason = f"移动止损于{ptp.overlay_exit_date}触发，视为整仓退出。" + (sig.reason or "")
    elif ptp.override_status == "无信号":
        sig.status = "无信号"
        sig.direction = "观望"
        why = "同日触及2R与止损，已按整仓止损处理" if ptp.same_day_adverse else "移动止损已触发"
        sig.reason = f"分批/止损路径已于{ptp.overlay_exit_date}结束（{why}），今日不再作为持仓。" + (sig.reason or "")
        sig.strength = 0
        sig.entry_zone_low = sig.entry_zone_high = None
