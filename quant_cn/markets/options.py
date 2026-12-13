from __future__ import annotations

import time
from typing import Any

import pandas as pd

from ..data.options import atm_iv, fetch_chain, fetch_codes, fetch_months, pick_expiry_month
from ..indicators import fourth_wednesday


def _find_equity_row(equity_rows: list[dict], code: str) -> dict | None:
    for r in equity_rows:
        if r.get("instrument") == code:
            return r
    return None


def _pick_strikes(chain: pd.DataFrame, spot: float, width: float, side: str) -> dict | None:
    """side: bull_call / bear_put / covered_call / protective_put。"""
    if chain is None or chain.empty:
        return None
    work = chain.dropna(subset=["strike", "last"]).copy()
    work = work[work["last"] > 0]
    calls = work[work["name"].astype(str).str.contains("购", na=False)].sort_values("strike")
    puts = work[work["name"].astype(str).str.contains("沽", na=False)].sort_values("strike")
    if side in ("bull_call", "covered_call") and calls.empty:
        return None
    if side in ("bear_put", "protective_put") and puts.empty:
        return None

    def nearest(df, k):
        return df.iloc[(df["strike"] - k).abs().argsort().iloc[0]]

    if side == "bull_call":
        buy = nearest(calls, spot)
        sell_k = float(buy["strike"]) + width
        farther = calls[calls["strike"] >= sell_k - 1e-9]
        if farther.empty:
            return None
        sell = farther.iloc[0]
        debit = float(buy["last"]) - float(sell["last"])
        width_px = float(sell["strike"]) - float(buy["strike"])
        if debit <= 0 or width_px <= 0:
            return None
        return {
            "structure": "看涨垂直价差（买入低行权价认购，卖出高行权价认购）",
            "buy": _leg(buy),
            "sell": _leg(sell),
            "net": debit,
            "max_loss": debit,
            "max_gain": width_px - debit,
            "kind": "debit_spread",
        }
    if side == "bear_put":
        buy = nearest(puts, spot)
        sell_k = float(buy["strike"]) - width
        farther = puts[puts["strike"] <= sell_k + 1e-9]
        if farther.empty:
            return None
        sell = farther.iloc[-1]
        debit = float(buy["last"]) - float(sell["last"])
        width_px = float(buy["strike"]) - float(sell["strike"])
        if debit <= 0 or width_px <= 0:
            return None
        return {
            "structure": "看跌垂直价差（买入高行权价认沽，卖出低行权价认沽）",
            "buy": _leg(buy),
            "sell": _leg(sell),
            "net": debit,
            "max_loss": debit,
            "max_gain": width_px - debit,
            "kind": "debit_spread",
        }
    if side == "covered_call":
        target = spot + width
        farther = calls[calls["strike"] >= target - 1e-9]
        if farther.empty:
            return None
        sell = farther.iloc[0]
        return {
            "structure": "备兑看涨（须已持有或同步买入标的ETF，卖出虚值认购）",
            "buy": None,
            "sell": _leg(sell),
            "net": -float(sell["last"]),
            "max_loss": "标的下跌风险仍在，仅权利金缓冲",
            "max_gain": f"上行至行权价附近的涨幅＋权利金{float(sell['last']):g}",
            "kind": "overlay",
        }
    if side == "protective_put":
        target = spot - width
        farther = puts[puts["strike"] <= target + 1e-9]
        if farther.empty:
            farther = puts
        sell = None
        buy = farther.iloc[-1] if target < spot else nearest(puts, target)
        return {
            "structure": "保护性认沽（须已持有标的，买入虚值或平值认沽）",
            "buy": _leg(buy),
            "sell": None,
            "net": float(buy["last"]),
            "max_loss": f"约为标的跌至行权价的亏损＋权利金{float(buy['last']):g}（再往下由期权对冲）",
            "max_gain": "标的上涨空间仍在，减去权利金",
            "kind": "overlay",
        }
    return None


def _leg(row) -> dict:
    return {
        "code": row.get("code"),
        "trade_code": row.get("trade_code"),
        "name": row.get("name"),
        "strike": float(row["strike"]),
        "last": float(row["last"]),
        "iv": row.get("iv"),
        "delta": row.get("delta"),
        "volume": row.get("volume"),
    }


def run_options(
    cfg: dict,
    as_of: pd.Timestamp,
    nav: float,
    logs: list[str],
    equity_rows: list[dict],
    etf_bars: dict[str, pd.DataFrame] | None,
    iv_overrides: dict[str, float] | None = None,
) -> dict[str, Any]:
    iv_overrides = iv_overrides or {}
    opt_cfg = cfg["options"]
    min_dte = int(opt_cfg["min_dte_new"])
    haircut = float(cfg["costs"]["options_premium_haircut"])
    rows = []
    missing = []
    for und in opt_cfg["underlyings"]:
        code, name, sina_list = und["code"], und["name"], und["sina_list"]
        eq = _find_equity_row(equity_rows, code)
        bars = (etf_bars or {}).get(code)
        spot = None
        hv = None
        atr = None
        if eq and eq.get("close"):
            spot = float(eq["close"])
            hv = eq.get("realized_vol")
            atr = eq.get("atr")
        elif bars is not None and len(bars):
            spot = float(bars["close"].iloc[-1])
        if not spot:
            logs.append(f"期权标的 {name} 缺少现价，进入手工规则说明")
            missing.append(code)
            rows.append(_manual_fallback(code, name, as_of, eq, "缺少标的现价"))
            continue

        width = (atr * float(opt_cfg["spread_width_atr_mult"])) if atr else spot * 0.05
        if width <= 0:
            width = spot * 0.05

        try:
            months = fetch_months(sina_list)
            month = pick_expiry_month(months, as_of, min_dte)
            logs.append(f"{name} 可到期月份 {months}，选用 {month}")
            if not month:
                raise RuntimeError("没有满足最少到期日的月份")
            expiry = fourth_wednesday(int(month[:4]), int(month[4:]))
            calls, puts = fetch_codes(code, month)
            time.sleep(0.15)
            chain = fetch_chain(calls + puts, pause=0.12)
            if chain is None or chain.empty:
                raise RuntimeError("期权链为空")
        except Exception as e:
            logs.append(f"{name} 期权链获取失败：{e}，改用规则+手工输入")
            missing.append(code)
            rows.append(_manual_fallback(code, name, as_of, eq, f"期权链不可用（{e}）"))
            continue

        iv_info = atm_iv(chain, spot)
        iv_rank = iv_overrides.get(code)
        iv_note = iv_info["note"]
        if iv_rank is not None:
            iv_note += f"；手工IV分位={iv_rank:.0f}"
        else:
            iv_note += "；无一年IV分位历史，不以分位做硬条件，改用IV/已实现波动"

        iv_rv = None
        if iv_info.get("atm_iv") and hv and hv > 0:
            # hv 已是年化，atm_iv 若为 0.15 表示 15%
            iv_rv = iv_info["atm_iv"] / hv

        side = _structure_side(eq, iv_rv, opt_cfg)
        suggestion = None
        if side:
            suggestion = _pick_strikes(chain, spot, width, side)
        if suggestion is None and side:
            logs.append(f"{name} 未能在链上匹配到合适行权价，保留规则说明")

        row = _option_row(code, name, as_of, eq, spot, month, expiry, iv_info, iv_rv, iv_rank, suggestion, side, haircut, nav, iv_note)
        rows.append(row)
        time.sleep(0.2)

    return {"ok": True, "rows": rows, "logs": logs, "missing": missing}


def _structure_side(eq: dict | None, iv_rv: float | None, opt_cfg: dict) -> str | None:
    if not eq:
        return None
    status = eq.get("status")
    state_dir = eq.get("direction")
    is_long = state_dir in ("做多",) and status in ("新开", "持有")
    is_exit = status == "退出"
    is_flat = status in ("无信号", "回避") or state_dir in ("观望", "回避")
    rich = iv_rv is not None and iv_rv >= float(opt_cfg["iv_rich_threshold"])
    cheap = iv_rv is not None and iv_rv <= float(opt_cfg["iv_cheap_threshold"])
    if is_long and rich:
        return "covered_call"
    if is_long:
        return "bull_call"
    # 标的无空头开仓（ETF默认只做多），但若通道向下退出或空头体制回避，可用看跌价差表达或保护
    if is_exit or (is_flat and eq.get("tsmom_score") is not None and eq.get("tsmom_score") <= -0.34):
        return "bear_put"
    if is_flat:
        return None
    if cheap and is_long:
        return "bull_call"
    return None


def _option_row(code, name, as_of, eq, spot, month, expiry, iv_info, iv_rv, iv_rank, suggestion, side, haircut, nav, iv_note):
    if suggestion:
        buy = suggestion.get("buy")
        sell = suggestion.get("sell")
        legs = []
        if buy:
            legs.append(f"买入{buy.get('trade_code') or buy.get('name')}（最新{buy['last']:g}）")
        if sell:
            legs.append(f"卖出{sell.get('trade_code') or sell.get('name')}（最新{sell['last']:g}）")
        instrument = " / ".join(legs) if legs else suggestion["structure"]
        net = suggestion.get("net")
        # 权利金滑点折让
        if isinstance(net, (int, float)) and suggestion.get("kind") == "debit_spread":
            adj = net * (1 + haircut)
            max_loss = adj
            raw_gain = suggestion["max_gain"]
            max_gain = raw_gain - net * haircut if isinstance(raw_gain, (int, float)) else raw_gain
            size = "以期权净支出为最大亏损，建议单笔不超过净值的 0.75%；默认不加仓"
            entry = f"净权利金约{net:g}，计入{haircut:.0%}滑点后按{adj:.4g}预算"
            stop = f"标的触及对应ETF通道止损，或结构剩余到期不足7天仍明显亏损，则失效；最大亏损约{max_loss:g}"
        else:
            entry = "见结构说明，按盘口价加滑点"
            stop = str(suggestion.get("max_loss"))
            size = "对冲或备兑仓位与标的持仓匹配，不额外裸卖波动率"
            max_gain = suggestion.get("max_gain")
        reason = f"{suggestion['structure']}。标的状态{eq['status'] if eq else '未知'}/{eq['direction'] if eq else '—'}，{iv_note}"
        if iv_rv:
            reason += f"，IV/已实现波动={iv_rv:.2f}"
        if eq and eq.get("status") not in ("新开", "持有", "退出") and side == "bear_put":
            reason += "。标的通道未开空（ETF默认只做多），此为体制或动量为负时的限定风险备选，不是已确认的空头通道信号"
        direction = "限定风险结构"
        status = "建议结构" if eq and eq.get("status") in ("新开", "持有", "退出") else "备选结构"
    else:
        instrument = f"{code}期权（无现成腿，按规则手工选价）"
        entry = "待手工填入买卖价与隐含波动率"
        stop = "标的信号失效或到期不足7天"
        size = "限定风险，单笔最大亏损不超过净值 0.75%"
        reason = "未能自动匹配行权价或标的无明确方向，不推荐裸卖波动率。" + iv_note
        direction = "观望"
        status = "无信号"
        max_gain = "—"

    return {
        "as_of": str(as_of.date()),
        "market": "场内期权",
        "instrument": instrument,
        "instrument_name": name,
        "theme": "options",
        "direction": direction,
        "status": status,
        "entry_zone": entry if suggestion else "手工输入买卖价",
        "stop": None,
        "invalidation": stop,
        "suggested_size": size,
        "horizon": f"{month}合约，到期约{expiry.date() if month else '未知'}，新开要求剩余不少于7天",
        "reason": reason,
        "strength": (eq or {}).get("strength") or 0,
        "realized_vol": (eq or {}).get("realized_vol"),
        "close": spot,
        "cost": f"期权权利金滑点假设{haircut:.0%}，以净支出为最大亏损",
        "data_asof": str(as_of.date()),
        "size_note": "默认不做裸卖波动率（无保护短跨、裸卖认购/认沽）",
        "units": 0,
        "weight": 0,
        "notional": 0,
        "risk_fraction": 0,
        "iv_note": iv_note,
        "iv_rv": iv_rv,
        "iv_rank": iv_rank,
        "kill": "标的通道退出、体制转空且失去对冲意义、或临近到期仍深度虚值。",
        "max_gain": max_gain if suggestion else "—",
        "tp_2r_hist": "—",
        "tp_2r_today": "—",
        "partial_plan": "期权限定风险结构按张数取整，净头寸不足 2 张则不分批，整仓只走标的或结构的失效规则；若张数≥2 且浮盈达到开仓时初始风险的 2 倍，只减仓一次。本报告未给出具体张数，请按账户风险自行换算，不要虚构张数。",
    }


def _manual_fallback(code, name, as_of, eq, why):
    dir_hint = "观望"
    rule = "若标的为做多且IV偏低或中性：用看涨垂直价差；IV偏高且已持有标的：仅备兑看涨。若标的转弱：用看跌垂直价差或保护性认沽。不要裸卖波动率。"
    if eq and eq.get("direction") == "做多" and eq.get("status") in ("新开", "持有"):
        dir_hint = "限定风险结构（规则待手工填价）"
    return {
        "as_of": str(as_of.date()),
        "market": "场内期权",
        "instrument": f"{code}（手工）",
        "instrument_name": name,
        "theme": "options",
        "direction": dir_hint,
        "status": "待手工",
        "entry_zone": "待填入买卖价与IV",
        "stop": None,
        "invalidation": "标的信号失效或到期不足7天",
        "suggested_size": "限定风险，单笔最大亏损不超过净值 0.75%",
        "horizon": "优先次月或剩余不少于7天的月份",
        "reason": f"{why}。{rule} 标的状态：{eq['status'] if eq else '未知'} / {eq['direction'] if eq else '—'}。",
        "strength": (eq or {}).get("strength") or 0,
        "close": (eq or {}).get("close"),
        "cost": "期权权利金滑点假设8%",
        "data_asof": str(as_of.date()),
        "size_note": "数据不足，仅输出决策规则",
        "units": 0,
        "weight": 0,
        "notional": 0,
        "risk_fraction": 0,
        "kill": "同标的通道退出规则。",
        "tp_2r_hist": "—",
        "tp_2r_today": "—",
        "partial_plan": "期权限定风险结构按张数取整，净头寸不足 2 张则不分批，整仓只走标的或结构的失效规则；若张数≥2 且浮盈达到开仓时初始风险的 2 倍，只减仓一次。本报告未给出具体张数，请按账户风险自行换算，不要虚构张数。",
    }
