"""可移植的上线纪律：报告层提示，不是自动下单或停机。"""
from __future__ import annotations

from typing import Any

import pandas as pd


DEFAULT_DAILY_LOSS_ALERT = -0.03
DEFAULT_DRAWDOWN_ALERT = -0.15


def discipline_cfg(cfg: dict | None) -> dict:
    d = dict((cfg or {}).get("discipline") or {})
    d.setdefault("daily_loss_alert", DEFAULT_DAILY_LOSS_ALERT)
    d.setdefault("drawdown_alert", DEFAULT_DRAWDOWN_ALERT)
    return d


def _book_label(market: str) -> str:
    return {
        "A股ETF": "A股/ETF 账本",
        "港股": "港股账本",
        "国内期货": "国内期货账本",
        "场内期权": "场内期权账本",
    }.get(market, market or "未分账本")


def risk_snapshot(rows: list[dict], nav: float, cfg: dict, extra: dict | None = None) -> dict[str, Any]:
    """汇总建议仓位的单笔风险与未平仓风险。不读取券商账户，故当日亏损/回撤通常无法自动填写。"""
    disc = discipline_cfg(cfg)
    per_name_cap = float(cfg.get("risk_fraction_per_name") or 0.0075)
    max_names = int(cfg.get("max_names_per_book") or 8)
    open_cap = per_name_cap * max_names  # 仅作报告对照，不是新的下单硬上限
    daily_alert = float(disc["daily_loss_alert"])
    dd_alert = float(disc["drawdown_alert"])
    books = {}
    alerts = []
    actionable = [r for r in rows if r.get("status") in ("新开", "持有", "建议结构") and r.get("direction") not in ("观望", "回避")]
    for r in actionable:
        m = r.get("market") or "其他"
        b = books.setdefault(m, {"names": 0, "open_risk": 0.0, "notional": 0.0, "items": []})
        rf = float(r.get("risk_fraction") or 0)
        nt = float(r.get("notional") or 0)
        b["names"] += 1
        b["open_risk"] += rf
        b["notional"] += nt
        over_name = rf - per_name_cap > 1e-6
        b["items"].append({
            "name": r.get("instrument_name") or r.get("instrument"),
            "code": r.get("instrument"),
            "risk": rf,
            "weight": float(r.get("weight") or 0),
            "over_name": over_name,
        })
        if over_name:
            alerts.append(f"{_book_label(m)} {r.get('instrument_name')} 单笔风险{rf:.2%}超过单名上限{per_name_cap:.2%}（报告提示，不是自动撤单）。")
    for m, b in books.items():
        if b["open_risk"] > open_cap + 1e-6:
            alerts.append(
                f"{_book_label(m)} 未平仓风险合计{b['open_risk']:.2%}，高于对照上限{open_cap:.2%}（单名{per_name_cap:.2%}×最多{max_names}只；此为报告提示，未改写仓位规则）。"
            )
    return {
        "books": books,
        "per_name_cap": per_name_cap,
        "open_risk_cap": open_cap,
        "max_names": max_names,
        "daily_loss_alert": daily_alert,
        "drawdown_alert": dd_alert,
        "daily_loss": (extra or {}).get("daily_loss"),
        "drawdown": (extra or {}).get("drawdown"),
        "alerts": alerts,
        "nav": nav,
    }


def render_discipline_markdown(payload: dict, cfg: dict | None = None) -> list[str]:
    rows = payload.get("rows") or []
    nav = float(payload.get("nav") or 0)
    cfg = cfg or payload.get("cfg") or {}
    snap = payload.get("risk_snapshot") or risk_snapshot(rows, nav, cfg, payload.get("account_pnl"))
    lines = [
        "## 风险快照与上线纪律",
        "",
        "以下为流程纪律，**不是自动下单、自动停机或对券商账户的实时监控**。禁止马丁、禁止摊平亏损、禁止把止损挪远或取消；通道与 2×ATR 止损只允许收紧，不允许放宽。引擎默认 `no_average_down: true`。",
        "",
        f"- 单名风险上限（既有规则）：净值的 {snap['per_name_cap']:.2%}（按止损距离计）",
        f"- 未平仓风险对照上限（报告层）：{snap['open_risk_cap']:.2%}（单名上限×每本最多{snap['max_names']}只，不是新的下单硬上限）",
        f"- 单日亏损提示线：{snap['daily_loss_alert']:.1%}（可在 `discipline.daily_loss_alert` 配置）",
        f"- 相对高点回撤提示线：{snap['drawdown_alert']:.1%}（可在 `discipline.drawdown_alert` 配置）",
        "",
    ]
    if snap["books"]:
        for m, b in snap["books"].items():
            lines.append(
                f"- **{_book_label(m)}**：建议未平仓 {b['names']} 只，"
                f"合计风险 {b['open_risk']:.2%}（对照上限 {snap['open_risk_cap']:.2%}），"
                f"合计名义约 {b['notional']:,.0f} 元（相对净值 {b['notional']/nav:.1%}）" if nav else
                f"- **{_book_label(m)}**：建议未平仓 {b['names']} 只，合计风险 {b['open_risk']:.2%}"
            )
            for it in b["items"]:
                flag = " **（超过单名上限）**" if it["over_name"] else ""
                lines.append(f"  - {it['name']} {it['code']}：单笔风险 {it['risk']:.2%}，名义 {it['weight']:.1%}{flag}")
        lines.append("")
    else:
        lines.append("- 本次没有计入风险快照的建议持仓或新开仓位。")
        lines.append("")

    daily = snap.get("daily_loss")
    dd = snap.get("drawdown")
    if daily is None and dd is None:
        lines += [
            "- **当日亏损与相对高点回撤**：本工具不连接交易账户，无法自动填写实盘盈亏。请对照券商/期货公司持仓自行计算，并与上述提示线比较。",
            "",
        ]
    else:
        if daily is not None:
            hit = daily <= snap["daily_loss_alert"] + 1e-12
            near = daily <= snap["daily_loss_alert"] * 0.7
            tag = " **已触及或低于单日提示线**" if hit else (" **接近单日提示线**" if near else "")
            lines.append(f"- 当日亏损：{daily:.2%}{tag}")
        if dd is not None:
            hit = dd <= snap["drawdown_alert"] + 1e-12
            near = dd <= snap["drawdown_alert"] * 0.8
            tag = " **已触及或低于回撤提示线**" if hit else (" **接近回撤提示线**" if near else "")
            lines.append(f"- 相对高点回撤：{dd:.2%}{tag}")
        lines.append("")

    if snap["alerts"]:
        lines.append("**纪律提示：**")
        for a in snap["alerts"]:
            lines.append(f"- {a}")
        lines.append("")

    lines += [
        "### 亏损四分类（复盘清单）",
        "",
        "没有足够的成交记录时，**不要假装已经自动给每一笔亏钱的交易分类**。有实盘记录后再按下列四类手工勾选：",
        "",
        "- **A 正常波动**：规则内的止损或回撤，优势假设仍在。多数亏损属于这一类，不要为了「消化亏损」去改参数。",
        "- **B 执行问题**：滑点、下错合约、未按每手取整、本该止损却挪走或取消、或在已远离突破位时追价。",
        "- **C 市况用错**：例如空头体制下仍新开股票类多头，或在港股休市日把过期信号当成当日可执行。",
        "- **D 优势失效**：样本外表现持续差于回测，或规则前提（流动性、成本、体制）已变。需要走下面的验收清单，而不是加马丁或摊平。",
        "",
        "### 实盘对回测记分卡",
        "",
    ]
    score = payload.get("live_scorecard")
    if not score or not score.get("ready"):
        lines += [
            "目前还不能评分：缺少与规则一致的实盘成交与持仓路径（本工具不连接券商，也不会根据邮件记录自动配对）。建议在积累足够样本后再按同一口径填写：",
            "",
            "- 期间与账户净值",
            "- 实盘收益率、最大回撤、收益/风险（如年化收益/最大回撤）",
            "- 同期回测或纸面规则路径的同一组指标",
            "- 交易次数、成交滑点相对成本假设的偏差",
            "- 是否出现挪止损、摊平或偏离规则的执行",
            "",
        ]
    else:
        lines.append("（已提供记分卡数据时在此列出。）")
        lines.append("")

    lines += [
        "### 策略变更或新市场验收清单",
        "",
        "新市场（例如本次港股账本）或每周策略规则变更，上真钱或提高毕业档位前应逐条核对：",
        "",
        "1. **道理清楚**：规则、标的、成本、仓位和失效条件写明，而不是口头感觉。",
        "2. **成本加倍仍应在研究上站得住**：用偏保守成本（必要时按假设的两倍再看一遍）检验，不只看未计成本的毛收益。",
        "3. **样本外**：尽量留出未用于定规则的区间，不要用同一段数据反复调参后再宣称验证。",
        "4. **压力市**：至少包含一段真正的压力期（港股账本须看 2022 年）。",
        "5. **不要用猜测填缺数据**：行情、每手、汇率或假期缺失时，标记观察，而不是编造可执行手数。",
        "",
        "港股账本的毕业档位只约束该新账本，**不得把已在运行的 A 股/ETF 或期货建议仓位突然削到 25%。**",
        "",
    ]
    return lines


def render_hk_backtest_markdown(bt: dict | None, meta: dict | None) -> list[str]:
    lines = ["### 港股账本回测与毕业档位", ""]
    meta = meta or {}
    if not bt:
        lines += ["尚未生成可复现回测，港股按观察/研究处理，不给出满仓可执行手数。", ""]
        return lines

    def fmt_pct(x, signed=True):
        if x is None or (isinstance(x, float) and pd.isna(x)):
            return "—"
        return f"{x:+.1%}" if signed else f"{x:.1%}"

    def fmt_num(x, nd=2):
        if x is None or (isinstance(x, float) and pd.isna(x)):
            return "—"
        return f"{x:.{nd}f}"

    status = meta.get("graduation_status") or bt.get("status") or "观察/研究"
    lines.append(f"- **毕业档位：{status}**")
    if bt.get("reason"):
        lines.append(f"- {bt['reason']}")
    if bt.get("ok"):
        vol = bt.get("vol")
        vol_txt = fmt_pct(vol, signed=False) if vol is not None else "—"
        lines.append(
            f"- 区间：{bt.get('start')} 至 {bt.get('end')}（满仓规则纸面路径，**未**按 25% 缩放；"
            f"计入往返成本假设 {float(bt.get('rt_cost') or 0):.2%}）"
        )
        lines.append(
            f"- 总收益 {fmt_pct(bt.get('total_return'))}，年化 {fmt_pct(bt.get('cagr'))}，"
            f"最大回撤 {fmt_pct(bt.get('max_dd'), signed=False)}，年化波动 {vol_txt}"
        )
        lines.append(
            f"- 收益/风险（年化收益÷最大回撤绝对值）{fmt_num(bt.get('calmar'))}，"
            f"年化收益/波动 {fmt_num(bt.get('sharpe'))}，开仓次数 {bt.get('n_trades')}"
        )
        if bt.get("y2022"):
            y = bt["y2022"]
            lines.append(
                f"- 2022年（压力市）：收益 {fmt_pct(y['return'])}，最大回撤 {fmt_pct(y['max_dd'], signed=False)}，交易日 {y['n_days']}"
            )
        else:
            lines.append("- 2022年：未能计算该年资金曲线。")
        if bt.get("oos"):
            o = bt["oos"]
            lines.append(
                f"- 样本外（{bt.get('oos_start')}起）：收益 {fmt_pct(o['return'])}，最大回撤 {fmt_pct(o['max_dd'], signed=False)}，交易日 {o['n_days']}"
            )
        else:
            lines.append("- 样本外区间不足，未计算。")
        lines.append(f"- 参与回测的股票 {bt.get('n_names_used')} 只，其中 {bt.get('n_names_2022')} 只有2022年行情。")
        if bt.get("survivorship_note"):
            lines.append(f"- {bt['survivorship_note']}")
    else:
        lines.append(f"- 回测未完成：{bt.get('reason') or '未知原因'}。不编造成绩。")
    lines.append("")
    return lines
