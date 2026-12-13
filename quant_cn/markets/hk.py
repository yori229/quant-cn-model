from __future__ import annotations

import time
from typing import Any

import pandas as pd

from ..data.hk import (
    enrich_with_hq,
    fetch_hk_hq,
    fetch_hk_index_history,
    fetch_hk_stock_history,
    fetch_hkd_cny_safe,
    fetch_hkex_securities,
    fx_on_or_before,
    is_hk_halted,
    load_universe_snapshot,
    normalize_hk_code,
    select_universe,
)
from ..hk_backtest import run_hk_backtest
from ..indicators import sma, tsmom_signs
from ..markets.equity import _row_from_sig, fmt_px
from ..partial_tp import attach_and_maybe_override, evaluate_partial_tp, finalize_partial_sizes
from ..risk import (
    apply_book_caps,
    cost_hurdle_ok,
    hk_tick_size,
    last_amount_average,
    scale_row_units,
    size_hk_stock,
)
from ..signals import build_instrument_signal, walk_channel_state


def _asof_start(as_of: pd.Timestamp, lookback_days: int) -> str:
    return (as_of - pd.Timedelta(days=lookback_days)).strftime("%Y%m%d")


def hk_section(cfg: dict) -> dict:
    return dict(cfg.get("hk_equity") or {})


def hk_round_trip_cost(cfg: dict) -> float:
    hk = hk_section(cfg)
    costs = dict(hk.get("costs") or {})
    if costs.get("stock_round_trip") is not None:
        return float(costs["stock_round_trip"])
    # 保守汇总：印花税双向 20bp + 交易所/征费约 2.5bp + 结算约 0.8bp + 佣金 16bp + 滑点 15bp
    return 0.0055


def cost_assumption_text(cfg: dict, rt: float) -> str:
    return (
        f"港股往返成本假设{rt:.2%}（偏保守，含滑点）。"
        "法定与交易所费用取自港交所《证券交易费用》（查阅日2026-11-30）："
        "股票印花税买卖双方各0.1%，证监会交易征费各0.0027%，会财局交易征费各0.00015%，交易费各0.00565%；"
        "投资者赔偿征费仍暂停。"
        "中央结算费按经纪商公示自2025-06-30起约0.0042%单向计入。"
        "佣金由经纪商议，本假设各8bp；另加约15bp往返滑点。"
        "合计约55bp，实盘以券商结算单为准。"
    )


def compute_hk_regime(index_bars: pd.DataFrame, sample_bars: dict[str, pd.DataFrame], cfg: dict, as_of: pd.Timestamp) -> dict[str, Any]:
    if index_bars is None or index_bars.empty:
        return {"name": "未知", "reason": "缺少恒生指数日线，无法判断港股体制", "long_ok": False, "series": None}
    close = index_bars["close"]
    ma = sma(close, int(cfg["ma_regime"]))
    ts = tsmom_signs(close, list(cfg["tsmom_windows"]))
    last = index_bars.iloc[-1]
    last_close = float(last["close"])
    last_ma = float(ma.iloc[-1]) if not pd.isna(ma.iloc[-1]) else None
    ret_252 = float(ts["ret_252"].iloc[-1]) if "ret_252" in ts.columns and not pd.isna(ts["ret_252"].iloc[-1]) else None
    score = float(ts["score"].iloc[-1]) if not pd.isna(ts["score"].iloc[-1]) else None
    win = int(cfg["breadth_window"])
    signs = []
    for _code, df in sample_bars.items():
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
        name, long_ok = "多头体制", True
    elif (not above_ma) and mom_neg:
        name, long_ok = "空头体制", False
    else:
        name, long_ok = "混合体制", True
        if above_ma and mom_pos and breadth is not None and not breadth_ok:
            name = "混合体制（指数偏多但广度不足）"
    hist = index_bars[["date", "close"]].copy()
    hist["ma200"] = ma
    hist["ret_252"] = ts["ret_252"] if "ret_252" in ts.columns else pd.NA
    hist["risk_off"] = (hist["close"] < hist["ma200"]) & (hist["ret_252"] < 0)
    reason = (
        f"恒生指数收{last_close:.2f}，"
        + (f"MA200={last_ma:.2f}，" if last_ma else "MA200不足，")
        + (f"12个月动量{ret_252:+.1%}，" if ret_252 is not None else "12个月动量不足，")
        + (f"港股样本中{breadth:.0%}近{win}日收正。" if breadth is not None else "广度不足。")
        + f"当前判定为{name}。此体制只约束港股账本，不影响A股/ETF信号。"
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
        "index": "HSI",
    }


def _is_hk_holiday(as_of: pd.Timestamp, hsi: pd.DataFrame, now: pd.Timestamp | None, hq_hsi: dict | None) -> tuple[bool, str]:
    as_of = pd.Timestamp(as_of).normalize()
    if as_of.weekday() >= 5:
        return True, f"{as_of.date()}为周末，港股休市。"
    trading = set(pd.to_datetime(hsi["date"]).dt.normalize()) if hsi is not None and len(hsi) else set()
    if as_of in trading:
        return False, ""
    hq_date = None
    if hq_hsi and hq_hsi.get("date"):
        try:
            hq_date = pd.Timestamp(hq_hsi["date"]).normalize()
        except Exception:
            hq_date = None
    if hq_date == as_of:
        return False, ""
    last = max(trading) if trading else None
    if now is not None:
        now_naive = now.tz_localize(None) if getattr(now, "tzinfo", None) else pd.Timestamp(now)
        # 统一用墙钟小时（Asia/Shanghai 与港市收市均为16:00）
        now_d = now_naive.normalize()
        if as_of == now_d:
            hour = now_naive.hour
            if hour < 16:
                return False, "开盘前或日线尚未更新，港股信号基于上一交易日收盘。"
            return True, (
                f"{as_of.date()}收市后仍未取得当日恒生指数行情，按休市或数据不可用处理，"
                f"不把{(last.date() if last is not None else '此前')}的信号当作当日可执行。"
            )
    return True, (
        f"{as_of.date()}不在已取得的恒生指数交易日中"
        + (f"（最近一根为{last.date()}）" if last is not None else "")
        + "，按港股休市处理，不把过期信号当作当日可执行。"
    )


def run_hk(cfg: dict, as_of: pd.Timestamp, nav: float, logs: list[str], now: pd.Timestamp | None = None) -> dict[str, Any]:
    hk = hk_section(cfg)
    if not hk.get("enabled", True):
        logs.append("配置关闭港股模块")
        return {"ok": True, "skipped": True, "rows": [], "regime": None, "meta": {"enabled": False}}

    # 港股年化交易日仅用于本账本波动，不改全局配置
    cfg_hk = dict(cfg)
    if hk.get("trading_days_per_year"):
        cfg_hk["trading_days_per_year"] = int(hk["trading_days_per_year"])

    lookback = int(hk.get("lookback_calendar_days") or 2500)
    start = _asof_start(as_of, lookback)
    end = as_of.strftime("%Y%m%d")
    min_bars = int(cfg["min_bars"])
    rt_cost = hk_round_trip_cost(cfg)
    hurdle = float(cfg["costs"]["min_stop_to_cost_multiple"])
    min_adv = float(hk.get("min_adv_hkd") or 80_000_000)
    snap = load_universe_snapshot()
    universe = select_universe(as_of, snap)

    meta: dict[str, Any] = {
        "enabled": True,
        "universe_source": snap.get("source"),
        "universe_source_url": snap.get("source_url"),
        "universe_as_of": snap.get("as_of"),
        "min_adv_hkd": min_adv,
        "rt_cost": rt_cost,
        "cost_text": cost_assumption_text(cfg, rt_cost),
        "n_universe": len(universe),
        "hstech_expand": "2026-12-07",
        "holiday": False,
        "holiday_note": "",
        "fx": None,
        "fx_date": None,
        "fx_source": "国家外汇管理局人民币汇率中间价（港元栏为人民币/100港元）",
        "graduation_scale": 0.0,
        "graduation_status": "观察/研究",
    }

    logs.append(f"拉取港股数据（新浪日线/快照，外汇局中间价，港交所每手），标的{len(universe)}只…")
    try:
        fx = fetch_hkd_cny_safe(end=end)
        fx_rate, fx_date = fx_on_or_before(fx, as_of)
        meta["fx"] = fx_rate
        meta["fx_date"] = str(fx_date.date()) if fx_date is not None else None
        logs.append(f"港币兑人民币中间价 {fx_rate:.4f}（外汇局，{meta['fx_date']}）" if fx_rate else "未取得港币兑人民币汇率")
    except Exception as e:
        fx = pd.DataFrame()
        fx_rate, fx_date = None, None
        logs.append(f"汇率获取失败：{e}")

    try:
        lot_df = fetch_hkex_securities()
        lot_map = {r["code"]: r.to_dict() for _, r in lot_df.iterrows()}
        meta["lot_source"] = "港交所 List of Securities"
        if "source_note" in lot_df.columns and len(lot_df):
            meta["lot_note"] = str(lot_df["source_note"].iloc[0])
        logs.append(f"港交所证券名单 {len(lot_df)} 条，已用于每手股数")
    except Exception as e:
        lot_map = {}
        logs.append(f"港交所证券名单失败，仓位可能无法按每手取整：{e}")

    index_bars: dict[str, pd.DataFrame] = {}
    try:
        hq = fetch_hk_hq([m["code"] for m in universe])
        logs.append(f"港股快照成功 {len(hq)} 只")
    except Exception as e:
        hq = {}
        logs.append(f"港股快照失败，将仅用日线：{e}")

    hq_hsi = None
    try:
        import requests
        from ..data.hk import HEADERS, _parse_hk_hq
        url = "https://hq.sinajs.cn/list=rt_hkHSI"
        r = requests.get(url, headers=HEADERS, timeout=20)
        r.encoding = "gbk"
        r.raise_for_status()
        for line in r.text.splitlines():
            if "rt_hkHSI" in line and "=" in line:
                raw = line.split("=", 1)[1].strip().strip(";").strip().strip('"')
                # 指数解析与个股相同字段顺序
                parts = raw.split(",")
                if len(parts) >= 7:
                    hq_hsi = {
                        "name": parts[1] if len(parts) > 1 else "恒生指数",
                        "open": float(parts[2]) if parts[2] else None,
                        "preclose": float(parts[3]) if parts[3] else None,
                        "high": float(parts[4]) if parts[4] else None,
                        "low": float(parts[5]) if parts[5] else None,
                        "close": float(parts[6]) if parts[6] else None,
                        "date": parts[17].replace("/", "-") if len(parts) > 17 else None,
                        "time": parts[18] if len(parts) > 18 else None,
                        "volume": float(parts[12]) if len(parts) > 12 and parts[12] else 0,
                    }
    except Exception as e:
        logs.append(f"恒生指数快照失败：{e}")

    try:
        hsi = fetch_hk_index_history("HSI", start, end)
        hsi = enrich_with_hq(hsi, hq_hsi)
        hsi = hsi[hsi["date"] <= as_of].reset_index(drop=True)
        index_bars["HSI"] = hsi
        last = hsi["date"].iloc[-1].date() if len(hsi) else None
        logs.append(f"指数 恒生指数 HSI 至 {last}，共 {len(hsi)} 根")
    except Exception as e:
        hsi = pd.DataFrame()
        logs.append(f"恒生指数日线失败：{e}")

    holiday, holiday_note = _is_hk_holiday(as_of, hsi, now, hq_hsi)
    meta["holiday"] = bool(holiday)
    meta["holiday_note"] = holiday_note
    if holiday:
        logs.append(holiday_note)
        regime = compute_hk_regime(hsi, {}, cfg_hk, as_of) if len(hsi) else {"name": "休市", "reason": holiday_note, "long_ok": False}
        return {
            "ok": True,
            "rows": [],
            "regime": regime,
            "meta": meta,
            "bars": {},
            "backtest": None,
            "closed": True,
        }

    if not fx_rate:
        logs.append("没有可用的港币兑人民币汇率，港股节仅作观察，不给可执行仓位。")
        meta["graduation_status"] = "观察/研究"
        meta["observation_reason"] = "缺少可核验汇率"
        # 仍尝试出信号方向，但不给仓位

    stock_bars: dict[str, pd.DataFrame] = {}
    name_map: dict[str, str] = {}
    member_meta: dict[str, dict] = {}
    for i, m in enumerate(universe):
        code = normalize_hk_code(m["code"])
        lot_row = lot_map.get(code) or {}
        ccy = str(lot_row.get("currency") or "HKD").upper()
        lot = int(lot_row["lot"]) if lot_row.get("lot") and not pd.isna(lot_row.get("lot")) else None
        # 只要港元柜台股票
        if ccy and ccy not in ("HKD", "NAN"):
            logs.append(f"{code} 交易货币为{ccy}，跳过非港元柜台")
            continue
        member_meta[code] = {
            **m,
            "lot": lot,
            "vcm_eligible": bool(lot_row.get("vcm_eligible")) if lot_row else False,
            "stamp_duty": bool(lot_row.get("stamp_duty")) if lot_row else True,
            "currency": "HKD",
        }
        try:
            bars = fetch_hk_stock_history(code, start, end, adjust="qfq")
            snap_hq = hq.get(code)
            bars = enrich_with_hq(bars, snap_hq)
            bars = bars[bars["date"] <= as_of].reset_index(drop=True)
            stock_bars[code] = bars
            if snap_hq and snap_hq.get("name"):
                name_map[code] = snap_hq["name"]
            last = bars["date"].iloc[-1].date() if len(bars) else None
            logs.append(f"港股 {name_map.get(code) or m.get('name_en') or code} {code} 至 {last}，共 {len(bars)} 根")
        except Exception as e:
            logs.append(f"港股 {code} {m.get('name_en')} 失败：{e}")
        if i % 10 == 9:
            time.sleep(0.15)
        else:
            time.sleep(0.08)

    if not index_bars and not stock_bars:
        return {"ok": False, "error": "港股日线全部不可用", "rows": [], "regime": None, "meta": meta}

    regime = compute_hk_regime(hsi, stock_bars, cfg_hk, as_of)
    logs.append(regime["reason"])
    risk_off = regime.get("risk_off_series")
    hsi_traded_today = bool(len(hsi) and pd.Timestamp(hsi["date"].iloc[-1]).normalize() == as_of)

    # 回测（用已拉取的长历史），只约束港股账本毕业档位
    backtest = None
    try:
        backtest = run_hk_backtest(cfg_hk, nav, as_of, hsi, stock_bars, member_meta, fx, logs)
        meta["graduation_scale"] = float(backtest.get("graduation_scale") or 0)
        meta["graduation_status"] = backtest.get("status") or "观察/研究"
        meta["backtest_reason"] = backtest.get("reason")
    except Exception as e:
        logs.append(f"港股回测异常：{e}")
        backtest = {"ok": False, "reason": f"回测异常：{e}", "graduation_scale": 0, "status": "观察/研究"}
        meta["graduation_scale"] = 0.0
        meta["graduation_status"] = "观察/研究"
        meta["backtest_reason"] = str(e)

    observe_only = (meta["graduation_scale"] <= 0) or (not fx_rate)
    rows = []
    for m in universe:
        code = normalize_hk_code(m["code"])
        info = member_meta.get(code) or m
        df = stock_bars.get(code)
        name = name_map.get(code) or m.get("name_en") or code
        theme = info.get("theme") or "hk_other"
        lot = int(info["lot"]) if info.get("lot") else 0
        snap_hq = hq.get(code)
        if df is None or len(df) < min_bars:
            logs.append(f"{name} {code} 样本不足（需至少 {min_bars} 根），跳过")
            continue
        adv = last_amount_average(df, 20)
        if adv is not None and adv < min_adv:
            logs.append(f"{name} {code} 20日均成交额 {adv/1e8:.2f} 亿港元，低于门槛{min_adv/1e8:.1f}亿港元，跳过")
            continue
        if snap_hq and is_hk_halted(snap_hq, hsi_traded_today):
            logs.append(f"{name} {code} 疑似停牌，跳过")
            continue

        if risk_off is not None:
            merged = df.merge(risk_off, on="date", how="left")
            long_filter = ~merged["risk_off"].fillna(False)
        else:
            long_filter = pd.Series(True, index=df.index)

        aux, path = walk_channel_state(df, cfg_hk, allow_short=False, long_filter=long_filter)
        sig = build_instrument_signal(aux, path, cfg_hk, allow_short=False)
        if (not regime["long_ok"]) and sig.status == "新开" and sig.state == "LONG":
            sig.status, sig.direction, sig.state = "回避", "回避", "FLAT"
            sig.reason = "港股空头体制下不新开港股多头。" + sig.reason
            sig.entry_zone_low = sig.entry_zone_high = sig.stop = None
            sig.strength = 0

        tick = hk_tick_size(sig.close or 1)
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
        extra_note = ""
        if (not observe_only) and fx_rate and lot and sig.status in ("新开", "持有") and sig.state == "LONG" and entry_mid and sig.stop:
            if not cost_hurdle_ok(entry_mid, sig.stop, rt_cost, hurdle):
                skip_cost = True
                sig.status, sig.direction = "回避", "回避"
                sig.reason = f"止损距离不足以覆盖约{rt_cost:.2%}往返成本的{hurdle}倍，不作为可执行信号。" + sig.reason
            else:
                size = size_hk_stock(
                    nav, entry_mid, sig.stop, lot, fx_rate,
                    float(cfg["max_name_weight"]), float(cfg["risk_fraction_per_name"]),
                    scale=1.0,
                )

        if observe_only and sig.status in ("新开", "持有") and sig.state == "LONG":
            extra_note = "港股账本目前为观察/研究，不给出可执行手数。" + (meta.get("backtest_reason") or meta.get("observation_reason") or "")
            # 仍可给出理论仓位供对照，但不作为 suggested 可执行
            if fx_rate and lot and entry_mid and sig.stop and cost_hurdle_ok(entry_mid, sig.stop, rt_cost, hurdle):
                theo = size_hk_stock(nav, entry_mid, sig.stop, lot, fx_rate, float(cfg["max_name_weight"]), float(cfg["risk_fraction_per_name"]))
                extra_note += f" 满仓规则理论仓位约{int(theo.units)//lot if lot else 0}手（{theo.units:.0f}股），仅供对照。"

        fx_txt = f"1港元={fx_rate:.4f}人民币（外汇局中间价，{meta.get('fx_date')}）" if fx_rate else "汇率缺失"
        row = _row_from_sig(
            market="港股",
            instrument=code,
            name=name,
            theme=theme,
            sig=sig,
            size=None if observe_only else size,
            as_of=as_of,
            data_asof=str(df["date"].iloc[-1].date()),
            cost=cost_assumption_text(cfg, rt_cost) + " " + fx_txt,
            horizon="20–60个交易日，每日复评（港股交易日）",
            lot=lot or 100,
            extra_note=extra_note,
        )
        if observe_only and sig.status in ("新开", "持有"):
            row["suggested_size"] = "观察/研究，不给出可执行手数"
            row["units"] = 0
            row["notional"] = 0
            row["weight"] = 0
            row["risk_fraction"] = 0
            row["status_note"] = "观察"
        if skip_cost:
            row["size_note"] = "成本门槛未满足"
        if not lot:
            row["size_note"] = (row.get("size_note") or "") + " 缺少港交所每手股数，不能给出可执行仓位"
        row["_ptp"] = ptp
        row["tick"] = tick
        row["fx_hkd_cny"] = fx_rate or 1
        row["fx_date"] = meta.get("fx_date")
        row["lot"] = lot or 0
        row["adv_hkd"] = adv
        row["vcm_eligible"] = info.get("vcm_eligible")
        row["currency"] = "HKD"
        rows.append(row)

    # 独立账本施加上限，不与 A 股混用 8 只额度
    if not observe_only:
        rows = apply_book_caps(rows, cfg, nav)
        scale = float(meta["graduation_scale"] or 0)
        if 0 < scale < 1:
            rows = [scale_row_units(r, scale, nav) if r.get("status") in ("新开", "持有") else r for r in rows]
        rows = finalize_partial_sizes(rows, cfg)
        # 建议仓位文案补上手和汇率
        for r in rows:
            if r.get("status") in ("新开", "持有") and r.get("units") and fx_rate:
                lot = int(r.get("lot") or 0) or 1
                lots = int(r["units"] // lot)
                r["suggested_size"] = (
                    f"{lots}手（每手{lot}股，共{r['units']:.0f}股；毕业档位{meta['graduation_scale']:.0%}；"
                    f"风险约{r.get('risk_fraction') or 0:.2%}净值，名义约{r.get('weight') or 0:.1%}；"
                    f"1港元={fx_rate:.4f}人民币，汇率日期{meta.get('fx_date')}）"
                )
    else:
        # 观察模式也走主题只数标记，但不输出可执行仓位
        tagged = apply_book_caps(rows, cfg, nav)
        for r in tagged:
            if r.get("status") in ("新开", "持有"):
                r["units"] = 0
                r["notional"] = 0
                r["weight"] = 0
                r["risk_fraction"] = 0
                r["suggested_size"] = "观察/研究，不给出可执行手数"
        rows = finalize_partial_sizes(tagged, cfg)

    meta["n_rows"] = len(rows)
    return {
        "ok": True,
        "rows": rows,
        "regime": regime,
        "bars": stock_bars,
        "index_bars": index_bars,
        "meta": meta,
        "backtest": backtest,
        "logs": logs,
        "closed": False,
    }
