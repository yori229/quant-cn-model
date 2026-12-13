from __future__ import annotations

import time
from typing import Any

import pandas as pd

from ..data.futures import fetch_curve, fetch_main_continuous, term_structure_signal
from ..partial_tp import attach_and_maybe_override, evaluate_partial_tp, finalize_partial_sizes
from ..risk import apply_book_caps, cost_hurdle_ok, futures_round_trip_cost, size_futures
from ..signals import build_instrument_signal, walk_channel_state
from .equity import _row_from_sig


def run_futures(cfg: dict, as_of: pd.Timestamp, nav: float, logs: list[str], equity_regime: dict | None) -> dict[str, Any]:
    start = (as_of - pd.Timedelta(days=int(cfg["lookback_calendar_days"]))).strftime("%Y-%m-%d")
    end = as_of.strftime("%Y-%m-%d")
    min_bars = int(cfg["min_bars"])
    floor_bps = float(cfg["costs"]["futures_round_trip_bps"])
    ticks_ew = int(cfg["costs"]["futures_ticks_each_way"])
    hurdle = float(cfg["costs"]["min_stop_to_cost_multiple"])
    equity_risk_off = bool(equity_regime and equity_regime.get("name", "").startswith("空头"))

    rows = []
    curves_ok = 0
    for spec in cfg["futures_universe"]:
        sina, name, exch = spec["sina"], spec["name"], spec["exchange"]
        theme = spec["theme"]
        try:
            bars = fetch_main_continuous(sina, start.replace("-", ""), end.replace("-", ""))
            bars = bars[bars["date"] <= as_of].reset_index(drop=True)
            last = bars["date"].iloc[-1].date() if len(bars) else None
            logs.append(f"期货 {name} {sina} 至 {last}，共 {len(bars)} 根")
        except Exception as e:
            logs.append(f"期货 {name} {sina} 失败：{e}")
            time.sleep(0.25)
            continue
        time.sleep(0.25)
        if bars is None or len(bars) < min_bars:
            logs.append(f"{name} 样本不足，跳过")
            continue

        # 换月缺口：最近一根相对前收盘超过 3*ATR 则不新开
        from ..indicators import atr as atr_fn
        a_series = atr_fn(bars, int(cfg["atr_window"]))
        roll_gap = False
        if len(bars) >= 2 and not pd.isna(a_series.iloc[-1]):
            gap = abs(float(bars["close"].iloc[-1]) - float(bars["close"].iloc[-2]))
            if gap > 3 * float(a_series.iloc[-1]):
                roll_gap = True

        ts = None
        try:
            curve = fetch_curve(name)
            ts = term_structure_signal(curve)
            if ts and ts.get("available"):
                curves_ok += 1
                logs.append(f"{name} 期限结构：{ts['note']}")
        except Exception as e:
            ts = {"available": False, "note": f"期限结构获取失败：{e}"}
        if ts is None:
            ts = {"available": False, "note": "期限结构数据不可用，仅用趋势确认"}

        # 股指期货在股市空头体制下不新开多
        is_index = exch == "CFFEX" and theme.startswith("equity")
        long_filter = pd.Series(True, index=bars.index)
        short_filter = pd.Series(True, index=bars.index)
        aux, path = walk_channel_state(bars, cfg, allow_short=True, long_filter=long_filter, short_filter=short_filter)
        sig = build_instrument_signal(aux, path, cfg, allow_short=True)

        if roll_gap and sig.status == "新开":
            sig.status, sig.direction = "回避", "回避"
            sig.reason = "连续合约疑似换月跳空（超过3倍ATR），不作为新开依据。" + sig.reason

        if is_index and equity_risk_off and sig.status == "新开" and sig.state == "LONG":
            sig.status, sig.direction, sig.state = "回避", "回避", "FLAT"
            sig.reason = "股票空头体制下不新开股指期货多头。" + sig.reason
            sig.entry_zone_low = sig.entry_zone_high = sig.stop = None

        # 期限结构确认：陡峭升水时不新开多，陡峭贴水时不新开空（阈值 1%）
        if ts.get("available") and sig.status == "新开":
            ry = ts.get("roll_yield") or 0
            if sig.state == "LONG" and ry < -0.01:
                sig.status, sig.direction = "回避", "回避"
                sig.reason = f"近远月升水（contango，{ry:+.2%}）与做多方向冲突，等待更好结构。" + sig.reason
            elif sig.state == "SHORT" and ry > 0.01:
                sig.status, sig.direction = "回避", "回避"
                sig.reason = f"近远月贴水（backwardation，{ry:+.2%}）与做空方向冲突，等待更好结构。" + sig.reason

        session = spec.get("session_note") or ""
        night = spec.get("night")
        if night:
            session += f" 夜盘{night}（以交易所最新公告为准）。"

        tick = float(spec["tick"])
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

        rt_cost = futures_round_trip_cost(sig.close, float(spec["tick"]), ticks_ew, floor_bps)
        size = None
        if sig.status in ("新开", "持有") and sig.state in ("LONG", "SHORT") and entry_mid and sig.stop:
            if not cost_hurdle_ok(entry_mid, sig.stop, rt_cost, hurdle):
                sig.status, sig.direction = "回避", "回避"
                sig.reason = f"止损距离不足以覆盖约{rt_cost:.2%}往返成本的{hurdle}倍。" + sig.reason
            else:
                size = size_futures(nav, entry_mid, sig.stop, float(spec["multiplier"]), float(cfg["max_name_weight"]), float(cfg["risk_fraction_per_name"]))

        extra = f"{exch}；{session} {ts.get('note') or ''} 移仓：{cfg['futures_roll']['note']}"
        row = _row_from_sig(
            market="国内期货",
            instrument=sina,
            name=name,
            theme=theme,
            sig=sig,
            size=size,
            as_of=as_of,
            data_asof=str(bars["date"].iloc[-1].date()),
            cost=f"期货往返成本假设{rt_cost:.2%}（至少{ticks_ew}跳×2＋费用下限）",
            horizon="20–60个交易日，每日复评；注意换月与该品种交易时段",
            lot=1,
            multiplier=float(spec["multiplier"]),
            extra_note=extra.strip(),
        )
        row["exchange"] = exch
        row["night_session"] = night or "无夜盘"
        row["term_structure"] = ts.get("shape")
        row["_ptp"] = ptp
        row["tick"] = tick
        rows.append(row)

    rows = apply_book_caps(rows, cfg, nav)
    rows = finalize_partial_sizes(rows, cfg)
    if curves_ok == 0:
        logs.append("全部品种未能取得可靠期限结构，期货信号仅用通道与动量确认。")
    return {"ok": True, "rows": rows, "logs": logs, "curves_ok": curves_ok}
