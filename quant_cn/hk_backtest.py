"""港股账本可复现历史回测（含成本、2022年熊市、尽量留出样本外）。不用当前毕业档位缩放，评估的是满仓规则。"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .data.hk import fx_on_or_before
from .indicators import sma, tsmom_signs
from .risk import apply_book_caps, cost_hurdle_ok, last_amount_average, size_hk_stock
from .signals import _initial_stop_at_entry, walk_channel_state


def hsi_risk_off_series(hsi: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    close = hsi["close"]
    ma = sma(close, int(cfg["ma_regime"]))
    ts = tsmom_signs(close, list(cfg["tsmom_windows"]))
    hist = hsi[["date"]].copy()
    hist["ma200"] = ma
    hist["ret_252"] = ts["ret_252"] if "ret_252" in ts.columns else pd.NA
    hist["risk_off"] = (hsi["close"] < hist["ma200"]) & (hist["ret_252"] < 0)
    return hist[["date", "risk_off"]]


def _row_on(df: pd.DataFrame, day: pd.Timestamp):
    hit = df.index[pd.to_datetime(df["date"]) == pd.Timestamp(day).normalize()]
    if not len(hit):
        return None, None
    i = int(hit[0])
    return df.iloc[i], i


def run_hk_backtest(
    cfg: dict,
    nav0: float,
    as_of: pd.Timestamp,
    hsi: pd.DataFrame,
    stock_bars: dict[str, pd.DataFrame],
    meta: dict[str, dict],
    fx: pd.DataFrame,
    logs: list[str] | None = None,
) -> dict[str, Any]:
    logs = logs if logs is not None else []
    hk = cfg.get("hk_equity") or {}
    rt_cost = float((hk.get("costs") or {}).get("stock_round_trip") or cfg["costs"].get("stock_round_trip") or 0.0055)
    hurdle = float(cfg["costs"]["min_stop_to_cost_multiple"])
    min_bars = int(cfg["min_bars"])
    min_adv = float(hk.get("min_adv_hkd") or 80_000_000)
    start = pd.Timestamp(hk.get("backtest_start") or "2021-01-01")
    oos_start = pd.Timestamp(hk.get("backtest_oos_start") or "2024-01-01")
    as_of = pd.Timestamp(as_of).normalize()

    if hsi is None or hsi.empty:
        return {"ok": False, "reason": "缺少恒生指数日线，无法回测", "graduation_scale": 0, "status": "观察/研究"}

    risk_off = hsi_risk_off_series(hsi, cfg)
    calendar = [
        pd.Timestamp(d).normalize()
        for d in hsi["date"]
        if start <= pd.Timestamp(d).normalize() <= as_of
    ]
    if not calendar:
        return {"ok": False, "reason": "回测区间内没有恒生指数交易日", "graduation_scale": 0, "status": "观察/研究"}

    walked: dict[str, pd.DataFrame] = {}
    coverage_2022 = 0
    for code, df in stock_bars.items():
        if df is None or len(df) < min_bars:
            continue
        merged = df.merge(risk_off, on="date", how="left")
        long_filter = ~merged["risk_off"].fillna(False)
        try:
            aux, _path = walk_channel_state(df, cfg, allow_short=False, long_filter=long_filter, collect_daily=True)
        except Exception as e:
            logs.append(f"回测走通道失败 {code}: {e}")
            continue
        walked[code] = aux
        if ((aux["date"] >= "2022-01-01") & (aux["date"] <= "2022-12-31")).any():
            coverage_2022 += 1

    if not walked:
        return {"ok": False, "reason": "没有足够的个股日线用于回测", "graduation_scale": 0, "status": "观察/研究"}

    holdings: dict[str, dict] = {}
    equity = float(nav0)
    peak = equity
    daily = []
    trades: list[dict] = []
    max_dd = 0.0

    ptp = cfg.get("partial_take_profit") or {}
    ptp_on = bool(ptp.get("enabled", True))
    r_mult = float(ptp.get("r_multiple", 2.0))
    reduce_frac = float(ptp.get("reduce_fraction", 0.5))

    for day in calendar:
        fx_rate, _fxd = fx_on_or_before(fx, day)
        if not fx_rate:
            continue
        # 先处理退出与分批
        for code in list(holdings):
            pos = holdings[code]
            aux = walked.get(code)
            if aux is None:
                continue
            row, _ = _row_on(aux, day)
            if row is None:
                continue
            close = float(row["close"])
            high = float(row["high"])
            state = row.get("pos_state")
            prev = row.get("pos_prev")
            # 2R 分批（用当日最高价判定，成交价用目标价，偏研究假设）
            if ptp_on and not pos.get("reduced") and pos.get("tp") and pos["shares"] > 0:
                lot = int(pos["lot"] or 1)
                if high >= pos["tp"] and pos["shares"] >= 2 * lot:
                    close_shares = int(math.floor(pos["shares"] * reduce_frac / lot) * lot)
                    remain = pos["shares"] - close_shares
                    if close_shares >= lot and remain >= lot:
                        pnl = close_shares * (pos["tp"] - pos["entry"]) * fx_rate
                        cost = close_shares * pos["tp"] * fx_rate * (rt_cost / 2)
                        equity += pnl - cost
                        trades.append({"code": code, "date": day, "kind": "partial", "pnl_cny": pnl - cost})
                        pos["shares"] = remain
                        pos["reduced"] = True
            # 通道退出
            if prev != "FLAT" and state == "FLAT" and prev == "LONG":
                pnl = pos["shares"] * (close - pos["entry"]) * fx_rate
                # 若已分批，entry 仍用原进场价计算剩余段
                cost = pos["shares"] * close * fx_rate * (rt_cost / 2)
                equity += pnl - cost
                trades.append({
                    "code": code, "date": day, "kind": "exit",
                    "entry": pos["entry"], "exit": close, "pnl_cny": pnl - cost,
                    "entry_date": pos["entry_date"],
                })
                del holdings[code]

        # 用含浮盈亏的净值做新开仓位，而不是只用已实现权益
        mtm_now = 0.0
        for code, pos in holdings.items():
            aux = walked.get(code)
            row, _ = _row_on(aux, day) if aux is not None else (None, None)
            px = float(row["close"]) if row is not None else pos["entry"]
            mtm_now += pos["shares"] * (px - pos["entry"]) * fx_rate
        nav_now = equity + mtm_now

        # 新开
        candidates = []
        for code, aux in walked.items():
            if code in holdings:
                continue
            row, idx = _row_on(aux, day)
            if row is None or idx is None or idx < min_bars:
                continue
            if row.get("pos_prev") != "FLAT" or row.get("pos_state") != "LONG":
                continue
            info = meta.get(code) or {}
            adv = last_amount_average(aux.iloc[: idx + 1], 20)
            if adv is not None and adv < min_adv:
                continue
            entry = float(row["close"])
            system = row.get("pos_system")
            stop = _initial_stop_at_entry(row, system, "LONG")
            if stop is None or not cost_hurdle_ok(entry, stop, rt_cost, hurdle):
                continue
            lot = int(info.get("lot") or 0)
            if lot <= 0:
                continue
            size = size_hk_stock(
                nav_now, entry, float(stop), lot, fx_rate,
                float(cfg["max_name_weight"]), float(cfg["risk_fraction_per_name"]), scale=1.0,
            )
            if size.units <= 0:
                continue
            rvol = float(row["rvol"]) if "rvol" in row.index and not pd.isna(row["rvol"]) else 0.2
            score = float(row["tsmom_score"]) if "tsmom_score" in row.index and not pd.isna(row["tsmom_score"]) else 0
            candidates.append({
                "instrument": code,
                "theme": info.get("theme") or "hk_other",
                "status": "新开",
                "direction": "做多",
                "units": size.units,
                "unit_label": "股",
                "notional": size.notional,
                "weight": size.weight,
                "risk_fraction": size.risk_fraction,
                "strength": 1.0 if system == "55" else 0.75,
                "realized_vol": rvol,
                "lot": lot,
                "entry": entry,
                "stop": float(stop),
                "system": system,
                "tsmom": score,
            })

        if candidates:
            # 与现有持仓一起受只数/主题上限约束：把持仓当作已占用
            held_rows = []
            for code, pos in holdings.items():
                held_rows.append({
                    "instrument": code,
                    "theme": pos["theme"],
                    "status": "持有",
                    "direction": "做多",
                    "units": pos["shares"],
                    "unit_label": "股",
                    "notional": pos["shares"] * pos["entry"] * fx_rate,
                    "weight": (pos["shares"] * pos["entry"] * fx_rate) / nav_now if nav_now else 0,
                    "strength": 1.0,
                    "realized_vol": 0.2,
                    "lot": pos["lot"],
                    "_held": True,
                })
            capped = apply_book_caps(held_rows + candidates, cfg, nav_now)
            for r in capped:
                if r.get("_held") or r.get("status") != "新开" or not r.get("units"):
                    continue
                code = r["instrument"]
                entry = r["entry"]
                cost = r["units"] * entry * fx_rate * (rt_cost / 2)
                equity -= cost
                init_r = abs(entry - r["stop"])
                holdings[code] = {
                    "shares": r["units"],
                    "entry": entry,
                    "entry_date": day,
                    "stop": r["stop"],
                    "tp": entry + r_mult * init_r if init_r else None,
                    "lot": r["lot"],
                    "theme": r["theme"],
                    "reduced": False,
                }
                trades.append({"code": code, "date": day, "kind": "entry", "entry": entry, "units": r["units"], "cost": cost})

        # 盯市
        mtm = 0.0
        for code, pos in holdings.items():
            aux = walked.get(code)
            row, _ = _row_on(aux, day) if aux is not None else (None, None)
            px = float(row["close"]) if row is not None else pos["entry"]
            mtm += pos["shares"] * (px - pos["entry"]) * fx_rate
        nav = equity + mtm
        peak = max(peak, nav)
        dd = (nav / peak - 1.0) if peak else 0.0
        max_dd = min(max_dd, dd)
        daily.append({"date": day, "nav": nav, "dd": dd, "n_holds": len(holdings)})

    if not daily:
        return {"ok": False, "reason": "回测没有生成资金曲线", "graduation_scale": 0, "status": "观察/研究"}

    curve = pd.DataFrame(daily)
    curve["ret"] = curve["nav"].pct_change().fillna(0)
    total_ret = float(curve["nav"].iloc[-1] / nav0 - 1)
    years = max((curve["date"].iloc[-1] - curve["date"].iloc[0]).days / 365.25, 1 / 365.25)
    cagr = (1 + total_ret) ** (1 / years) - 1 if years > 0 and (1 + total_ret) > 0 else float("nan")
    vol = float(curve["ret"].std(ddof=1) * math.sqrt(247)) if len(curve) > 5 else float("nan")
    calmar = (cagr / abs(max_dd)) if max_dd < 0 and not np.isnan(cagr) else float("nan")
    sharpe = (cagr / vol) if vol and vol > 0 and not np.isnan(cagr) else float("nan")
    n_entry = sum(1 for t in trades if t["kind"] == "entry")

    def period_stats(lo, hi):
        sub = curve[(curve["date"] >= pd.Timestamp(lo)) & (curve["date"] <= pd.Timestamp(hi))]
        if len(sub) < 5:
            return None
        # 区间收益用该段期初净值
        ret = float(sub["nav"].iloc[-1] / sub["nav"].iloc[0] - 1)
        peak_s = sub["nav"].iloc[0]
        maxdd = 0.0
        for v in sub["nav"]:
            peak_s = max(peak_s, v)
            maxdd = min(maxdd, v / peak_s - 1)
        return {"return": ret, "max_dd": maxdd, "n_days": int(len(sub))}

    y2022 = period_stats("2022-01-01", "2022-12-31")
    oos = period_stats(oos_start, as_of)
    has_2022_index = bool(((hsi["date"] >= "2022-01-01") & (hsi["date"] <= "2022-12-31")).any())

    missing = []
    if not has_2022_index or coverage_2022 < max(10, int(0.5 * len(walked))):
        missing.append("2022年熊市样本不足（指数或个股日线覆盖不够）")
    if n_entry < 20:
        missing.append(f"交易次数偏少（{n_entry}次开仓，低于20次稳定性门槛）")
    if oos is None:
        missing.append(f"缺少{oos_start.date()}之后的样本外区间")
    if coverage_2022 < len(walked):
        # 记录但不一定否决
        pass

    solid = has_2022_index and y2022 is not None and n_entry >= 20 and oos is not None
    if solid:
        status = "25%"
        scale = 0.25
        reason = "回测已覆盖2022年、计入成本、并留出样本外区间，规则完整，新港股账本按25%起步。成分股用当前官方名单回测存在存活者偏差，成绩不能当成已验证的未来收益。"
    else:
        status = "观察/研究"
        scale = 0.0
        reason = "回测尚不满足起步条件：" + ("；".join(missing) if missing else "数据或稳定性不足") + "。不给出满仓可执行手数。"

    logs.append(f"港股回测 {curve['date'].iloc[0].date()} 至 {curve['date'].iloc[-1].date()}，开仓{n_entry}次，满仓规则总收益{total_ret:+.1%}，最大回撤{max_dd:.1%}，判定为{status}")

    return {
        "ok": True,
        "graduation_scale": scale,
        "status": status,
        "reason": reason,
        "missing": missing,
        "start": str(curve["date"].iloc[0].date()),
        "end": str(curve["date"].iloc[-1].date()),
        "nav0": nav0,
        "nav_end": float(curve["nav"].iloc[-1]),
        "total_return": total_ret,
        "cagr": cagr,
        "max_dd": max_dd,
        "vol": vol,
        "calmar": calmar,
        "sharpe": sharpe,
        "n_trades": n_entry,
        "n_names_used": len(walked),
        "n_names_2022": coverage_2022,
        "y2022": y2022,
        "oos": oos,
        "oos_start": str(oos_start.date()),
        "rt_cost": rt_cost,
        "survivorship_note": "标的池为回测结束时的恒生指数+恒生科技指数成分股（再加流动性过滤），不是逐季历史成分。存在存活者偏差，2022年成绩可能偏乐观。",
        "curve": curve,
        "trades": trades,
    }
