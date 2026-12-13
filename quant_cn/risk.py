from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd


@dataclass
class SizeResult:
    units: float  # 股数或手数
    unit_label: str
    notional: float
    risk_fraction: float
    weight: float
    scaled: bool
    note: str


def cost_hurdle_ok(entry: float, stop: float, rt_cost: float, multiple: float) -> bool:
    if entry is None or stop is None or entry <= 0:
        return False
    stop_pct = abs(entry - stop) / entry
    return stop_pct >= multiple * rt_cost


def futures_round_trip_cost(price: float, tick: float, ticks_each_way: int, floor_bps: float) -> float:
    if price <= 0:
        return floor_bps
    tick_cost = (2 * ticks_each_way * tick) / price
    return max(floor_bps, tick_cost)


def size_etf(nav: float, entry: float, stop: float, lot: int, max_weight: float, risk_frac: float) -> SizeResult:
    if entry is None or stop is None or entry <= 0 or abs(entry - stop) <= 0:
        return SizeResult(0, "股", 0, 0, 0, False, "缺少进场或止损价，无法计算仓位")
    risk_yuan = nav * risk_frac
    raw_shares = risk_yuan / abs(entry - stop)
    shares = math.floor(raw_shares / lot) * lot
    cap_shares = math.floor((nav * max_weight) / entry / lot) * lot
    scaled = shares > cap_shares
    shares = max(0, min(shares, cap_shares))
    notional = shares * entry
    note = "按止损距离计风险，并受单名名义上限约束"
    if shares <= 0:
        if cap_shares <= 0:
            note = f"一手名义约{lot*entry:,.0f}元，已超过单名{max_weight:.0%}上限，当前净值假设下不足一手"
        else:
            note = "按风险预算不足一手（100股），可降低该品种或提高账户规模"
    return SizeResult(shares, "股", notional, (shares * abs(entry - stop) / nav) if nav else 0, notional / nav if nav else 0, scaled, note)


def size_futures(nav: float, entry: float, stop: float, multiplier: float, max_weight: float, risk_frac: float) -> SizeResult:
    if entry is None or stop is None or entry <= 0 or multiplier <= 0 or abs(entry - stop) <= 0:
        return SizeResult(0, "手", 0, 0, 0, False, "缺少进场、止损或合约乘数，无法计算仓位")
    loss_per_lot = abs(entry - stop) * multiplier
    raw_lots = (nav * risk_frac) / loss_per_lot
    lots = math.floor(raw_lots)
    cap_lots = math.floor((nav * max_weight) / (entry * multiplier))
    scaled = lots > cap_lots
    lots = max(0, min(lots, cap_lots))
    notional = lots * entry * multiplier
    note = "按止损距离×合约乘数计风险，并受单名名义上限约束；下单当前主力合约"
    if lots <= 0:
        notional_one = entry * multiplier
        if cap_lots <= 0:
            note = f"单手名义约{notional_one:,.0f}元，已超过单名{max_weight:.0%}上限，当前净值假设下不足一手"
        else:
            note = "按风险预算不足一手，可降低该品种或提高账户规模"
    return SizeResult(lots, "手", notional, (lots * loss_per_lot / nav) if nav else 0, notional / nav if nav else 0, scaled, note)


def apply_book_caps(rows: list[dict], cfg: dict, nav: float) -> list[dict]:
    """按强度排序，施加单组数量、主题敞口、最大只数，并按账面波动目标等比缩放。"""
    max_names = int(cfg["max_names_per_book"])
    max_per_group = int(cfg["max_names_per_group"])
    max_theme = float(cfg["max_theme_weight"])
    target_vol = float(cfg["book_vol_target"])

    actionable = [r for r in rows if r.get("status") in ("新开", "持有") and r.get("direction") not in ("观望", "回避")]
    others = [r for r in rows if r not in actionable]
    actionable.sort(key=lambda r: (r.get("strength") or 0) / max(r.get("realized_vol") or 0.2, 0.05), reverse=True)

    selected = []
    group_count: dict[str, int] = {}
    theme_notional: dict[str, float] = {}
    for r in actionable:
        theme = r.get("theme") or "other"
        if group_count.get(theme, 0) >= max_per_group:
            r = dict(r)
            r["status"] = "回避"
            r["direction"] = "回避"
            r["size_note"] = (r.get("size_note") or "") + f" 超过同主题{theme}只数上限，未纳入建议仓位"
            r["reason"] = (r.get("reason") or "") + f"；因同主题{theme}只数上限回避"
            others.append(r)
            continue
        tentative = r.get("notional") or 0
        if theme_notional.get(theme, 0) + tentative > max_theme * nav + 1e-6:
            r = dict(r)
            r["status"] = "回避"
            r["direction"] = "回避"
            r["size_note"] = (r.get("size_note") or "") + f" 超过主题{theme}名义敞口上限，未纳入建议仓位"
            r["reason"] = (r.get("reason") or "") + f"；因主题{theme}名义敞口上限回避"
            others.append(r)
            continue
        if len(selected) >= max_names:
            r = dict(r)
            r["status"] = "回避"
            r["direction"] = "回避"
            r["size_note"] = (r.get("size_note") or "") + " 超过单本最大只数，未纳入建议仓位"
            r["reason"] = (r.get("reason") or "") + "；因单本最多8个品种回避"
            others.append(r)
            continue
        selected.append(r)
        group_count[theme] = group_count.get(theme, 0) + 1
        theme_notional[theme] = theme_notional.get(theme, 0) + tentative

    # 简单账面波动：各名 realized_vol * weight，假设组内相关 0.5
    if selected:
        contrib = []
        for r in selected:
            w = (r.get("weight") or 0)
            v = r.get("realized_vol") or 0
            contrib.append(w * v)
        # var ≈ sum(c_i^2) + 0.5 * sum_{i!=j} c_i c_j
        var = 0.0
        for i, ci in enumerate(contrib):
            for j, cj in enumerate(contrib):
                rho = 1.0 if i == j else 0.5
                var += rho * ci * cj
        book_vol = math.sqrt(max(var, 0.0))
        if book_vol > target_vol and book_vol > 0:
            scale = target_vol / book_vol
            for r in selected:
                r["units"] = math.floor((r.get("units") or 0) * scale)
                if r.get("unit_label") == "股":
                    lot = int(r.get("lot") or 100)
                    r["units"] = math.floor(r["units"] / lot) * lot
                entry = r.get("entry_mid") or r.get("close") or 0
                mult = r.get("multiplier") or 1
                r["notional"] = r["units"] * entry * (mult if r.get("unit_label") == "手" else 1)
                r["weight"] = r["notional"] / nav if nav else 0
                r["size_note"] = (r.get("size_note") or "") + f" 已按账面{book_vol:.1%}波动高于目标{target_vol:.0%}缩放至{scale:.2f}"
                r["scaled_for_book_vol"] = True
        else:
            for r in selected:
                r["scaled_for_book_vol"] = False
                r["book_vol_est"] = book_vol
    return selected + others


def last_amount_average(df: pd.DataFrame, window: int = 20) -> float | None:
    if df is None or df.empty:
        return None
    if "amount" in df.columns and df["amount"].notna().any():
        return float(df["amount"].tail(window).mean())
    if "volume" in df.columns and "close" in df.columns:
        return float((df["volume"] * df["close"]).tail(window).mean())
    return None


def hk_tick_size(price: float) -> float:
    """港交所主板证券价差表 Part A（常见股票）。用于分批止盈取整。"""
    p = abs(float(price))
    if p < 0.25:
        return 0.001
    if p < 0.50:
        return 0.005
    if p < 10:
        return 0.01
    if p < 20:
        return 0.02
    if p < 100:
        return 0.05
    if p < 200:
        return 0.10
    if p < 500:
        return 0.20
    if p < 1000:
        return 0.50
    if p < 2000:
        return 1.00
    if p < 5000:
        return 2.00
    return 5.00


def size_hk_stock(
    nav_cny: float,
    entry_hkd: float,
    stop_hkd: float,
    lot: int,
    fx_hkd_cny: float,
    max_weight: float,
    risk_frac: float,
    scale: float = 1.0,
) -> SizeResult:
    """按港元价格与每手股数计仓，风险和名义均折成人民币后与净值比较。"""
    if (
        entry_hkd is None
        or stop_hkd is None
        or entry_hkd <= 0
        or abs(entry_hkd - stop_hkd) <= 0
        or not fx_hkd_cny
        or fx_hkd_cny <= 0
        or not lot
        or lot <= 0
    ):
        return SizeResult(0, "股", 0, 0, 0, False, "缺少进场、止损、每手或汇率，无法计算仓位")
    risk_cny = nav_cny * risk_frac * scale
    stop_dist_hkd = abs(entry_hkd - stop_hkd)
    risk_per_share_cny = stop_dist_hkd * fx_hkd_cny
    raw_shares = risk_cny / risk_per_share_cny
    shares = math.floor(raw_shares / lot) * lot
    px_cny = entry_hkd * fx_hkd_cny
    cap_shares = math.floor((nav_cny * max_weight * scale) / px_cny / lot) * lot
    scaled = shares > cap_shares
    shares = max(0, min(shares, cap_shares))
    notional_cny = shares * px_cny
    note = f"按止损距离计风险，价格为港元，已用汇率{fx_hkd_cny:.4f}折人民币，并按每手{int(lot)}股取整，受单名名义上限约束"
    if scale < 1:
        note += f"；已按毕业档位{scale:.0%}缩放"
    if shares <= 0:
        one_lot_cny = lot * px_cny
        if cap_shares <= 0:
            note = f"一手名义约{one_lot_cny:,.0f}元人民币，已超过单名{max_weight:.0%}上限（含毕业缩放），当前净值假设下不足一手"
        else:
            note = f"按风险预算不足一手（每手{int(lot)}股），可降低该品种或提高账户规模"
    return SizeResult(
        shares,
        "股",
        notional_cny,
        (shares * stop_dist_hkd * fx_hkd_cny / nav_cny) if nav_cny else 0,
        notional_cny / nav_cny if nav_cny else 0,
        scaled,
        note,
    )


def scale_row_units(row: dict, scale: float, nav: float) -> dict:
    """按毕业档位缩放已计算仓位，并再按每手取整。不改变 A 股/期货既有仓位规则，只用于新账本。"""
    r = dict(row)
    if scale >= 1:
        return r
    lot = int(r.get("lot") or 1)
    units = float(r.get("units") or 0)
    new_units = math.floor(units * scale / lot) * lot if lot else math.floor(units * scale)
    r["units"] = max(0, new_units)
    r["graduation_scale"] = scale
    entry = r.get("entry_mid") or r.get("close") or 0
    fx = r.get("fx_hkd_cny") or 1
    if r.get("unit_label") == "手":
        mult = r.get("multiplier") or 1
        r["notional"] = r["units"] * entry * mult
    else:
        r["notional"] = r["units"] * entry * fx
    r["weight"] = r["notional"] / nav if nav else 0
    # 风险按仓位比例缩放
    if units > 0 and r.get("risk_fraction"):
        r["risk_fraction"] = (r.get("risk_fraction") or 0) * (r["units"] / units)
    if r["units"] <= 0 and units > 0:
        r["suggested_size"] = f"毕业档位{scale:.0%}后不足一手（满仓规则约{units:.0f}{r.get('unit_label') or '股'}），本档不给出可执行仓位"
        r["size_note"] = (r.get("size_note") or "") + f" 满仓约{units:.0f}，{scale:.0%}档不足一手"
    elif r["units"] > 0:
        lot = int(r.get("lot") or 1)
        lots = int(r["units"] // lot) if lot else 0
        r["suggested_size"] = (
            f"{lots}手（每手{lot}股，共{r['units']:.0f}股；已按毕业档位{scale:.0%}缩放；"
            f"风险约{r['risk_fraction']:.2%}净值，名义约{r['weight']:.1%}）"
        )
        r["size_note"] = (r.get("size_note") or "") + f" 已按毕业档位{scale:.0%}缩放"
    return r
