from __future__ import annotations

from pathlib import Path

import pandas as pd

REPORT_COLS = [
    "as_of",
    "market",
    "instrument",
    "instrument_name",
    "direction",
    "status",
    "entry_zone",
    "stop",
    "invalidation",
    "suggested_size",
    "horizon",
    "reason",
    "data_asof",
    "cost",
    "tp_2r_hist",
    "tp_2r_today",
]


def _fmt_stop(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    ax = abs(x)
    if ax >= 100:
        return f"{x:.2f}" if x != int(x) else f"{x:.0f}"
    if ax >= 10:
        return f"{x:.2f}"
    if ax >= 1:
        return f"{x:.3f}"
    return f"{x:.4f}".rstrip("0").rstrip(".")


def rows_to_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=REPORT_COLS)
    df = pd.DataFrame(rows)
    for c in REPORT_COLS:
        if c not in df.columns:
            df[c] = ""
    df["stop"] = df["stop"].map(_fmt_stop)
    return df[REPORT_COLS + [c for c in df.columns if c not in REPORT_COLS]]


def write_reports(path_md: Path, path_csv: Path, payload: dict) -> None:
    path_md.parent.mkdir(parents=True, exist_ok=True)
    all_rows = payload.get("rows") or []
    df = rows_to_frame(all_rows)
    csv_cols = list(REPORT_COLS)
    for extra in ("partial_plan", "partial_close_units", "partial_remain_units"):
        if extra in df.columns and extra not in csv_cols:
            csv_cols.append(extra)
    df[csv_cols].to_csv(path_csv, index=False, encoding="utf-8-sig")
    md = render_markdown(payload, df)
    path_md.write_text(md, encoding="utf-8")


def render_markdown(payload: dict, df: pd.DataFrame) -> str:
    from .discipline import render_discipline_markdown, render_hk_backtest_markdown

    as_of = payload.get("as_of")
    nav = payload.get("nav")
    lines = [
        f"# 量化信号报告（{as_of}，Asia/Shanghai）",
        "",
        "本报告只提供规则化信号、进场区、止损/失效条件与建议仓位规则，**不构成收益承诺，也不代为下单或路由订单**。是否交易、如何下单由使用者自行决定。",
        "",
        f"- 账户规模假设：{nav:,.0f} 元（仅用于仓位换算，可在命令行改 `--nav`）",
        f"- 账面波动目标：{payload.get('book_vol_target', 0.10):.0%}（A股/ETF本、港股本与期货本分别计算）",
        f"- 单名风险：净值的 {payload.get('risk_fraction_per_name', 0.0075):.2%}，按止损距离计；单名名义上限 15%，主题上限 30%，单本最多 8 个品种",
        "- 默认不加仓摊薄亏损；禁止马丁、禁止把止损挪远或取消",
        "- 分批止盈：默认按开仓时初始止损距离的 2 倍（2R）先平一半，剩余只走移动止损；不足 2 个可交易单位则不分批；同日同时触及 2R 与止损且无法判定先后时，视为整仓止损",
        "",
    ]
    if payload.get("warnings"):
        lines.append("## 数据与限制")
        for w in payload["warnings"]:
            lines.append(f"- {w}")
        lines.append("")

    regime = payload.get("regime")
    if regime:
        lines += ["## 市场体制（A股/ETF）", "", regime.get("reason") or "", ""]
        if not regime.get("long_ok"):
            lines.append("当前为空头体制：**不新开**股票、风格、行业ETF及股指期货多头。黄金与利率债ETF仍可按其自身信号评估。该判定**不**用于封锁港股新开多。")
            lines.append("")

    hk_regime = payload.get("hk_regime")
    hk_meta = payload.get("hk_meta") or {}
    if hk_regime or hk_meta:
        lines += ["## 市场体制（港股）", ""]
        if hk_meta.get("holiday"):
            lines.append(f"**港股休市或当日行情不可用：** {hk_meta.get('holiday_note') or '不把过期信号当作当日可执行。'}")
            lines.append("")
        if hk_regime and hk_regime.get("reason"):
            lines.append(hk_regime["reason"])
            lines.append("")
        if hk_regime and not hk_regime.get("long_ok") and not hk_meta.get("holiday"):
            lines.append("当前为港股空头体制：**不新开**港股多头。该判定只约束港股账本，不改变 A 股/ETF 信号。")
            lines.append("")
        if hk_meta.get("fx"):
            lines.append(
                f"- 汇率：1 港元 = {hk_meta['fx']:.4f} 人民币（{hk_meta.get('fx_source') or '国家外汇管理局人民币汇率中间价'}，日期 {hk_meta.get('fx_date') or '—'}）。仓位与名义均按此折算，不假设 1 港元 = 1 人民币。"
            )
        if hk_meta.get("min_adv_hkd"):
            lines.append(
                f"- 流动性门槛：20 日均成交额不低于 {hk_meta['min_adv_hkd']/1e4:,.0f} 万港元（港元计）。默认标的为恒生指数成分股与恒生科技指数成分股去重后再过滤。"
            )
        if hk_meta.get("universe_source"):
            lines.append(f"- 成分股来源：{hk_meta['universe_source']}（快照日期 {hk_meta.get('universe_as_of') or '—'}）。")
        if hk_meta.get("graduation_status"):
            lines.append(f"- **毕业档位：{hk_meta['graduation_status']}**。该档位只缩放新港股账本，不改变已在运行的 A 股/ETF 或期货建议仓位。")
        if hk_meta.get("cost_text"):
            lines.append(f"- 成本：{hk_meta['cost_text']}")
        lines.append("- 港股没有 A 股那样的日常涨跌停，故不套用涨跌停锁定过滤。部分股票适用港交所波动调节机制（VCM，盘中短暂冷却），日线无法可靠识别是否正在冷却，报告只标注是否为 VCM 适用证券。")
        lines.append("")

    action_status = {"新开", "持有", "退出", "建议结构", "备选结构", "待手工"}
    market_order = (("A股ETF", "A股/ETF"), ("港股", "港股"), ("国内期货", "国内期货"), ("场内期权", "场内期权"))

    lines += ["## 可执行或需关注的信号", ""]
    any_action = False
    if df is not None and not df.empty:
        for market, title in market_order:
            sub = df[df["market"] == market] if "market" in df.columns else df.iloc[0:0]
            act = sub[sub["status"].isin(action_status)] if not sub.empty else sub
            if act is None or act.empty:
                continue
            any_action = True
            lines.append(f"### {title}")
            lines.append("")
            if market == "港股" and hk_meta.get("holiday"):
                lines.append(hk_meta.get("holiday_note") or "港股休市，不列出可执行信号。")
                lines.append("")
                continue
            if market == "港股" and hk_meta.get("graduation_status") == "观察/研究":
                lines.append("港股账本当前为**观察/研究**，下表若出现方向，仅供对照，建议仓位栏不给出可执行手数。")
                lines.append("")
            lines.append(_table(act[REPORT_COLS]))
            lines.append("")
    if not any_action:
        lines.append("今日各市场均无符合规则的可执行信号（或数据不足、休市）。")
        lines.append("")

    # 分市场补充说明
    for market, title in (("A股ETF", "A股/ETF 说明"), ("港股", "港股说明"), ("国内期货", "国内期货说明"), ("场内期权", "场内期权说明")):
        sub = df[df["market"] == market] if (df is not None and not df.empty and "market" in df.columns) else None
        ran = True
        ran_markets = payload.get("ran_markets")
        if ran_markets is not None and market not in ran_markets and (sub is None or sub.empty):
            # 被跳过的市场仍给一句说明
            lines += [f"## {title}", "", "本市场本次未运行或未产出行。", ""]
            continue
        if sub is None or sub.empty:
            lines += [f"## {title}", "", "本市场本次未产出行（数据不可用、被跳过或休市）。", ""]
            if market == "港股" and hk_meta.get("holiday_note"):
                lines.append(hk_meta["holiday_note"])
                lines.append("")
            if market == "港股":
                lines += render_hk_backtest_markdown(payload.get("hk_backtest"), hk_meta)
            continue
        lines += [f"## {title}", ""]
        if market == "国内期货":
            lines.append("信号来自主力连续合约，实盘请交易**当前主力**并按规则换月。黄金、白银、原油夜盘至凌晨，日K可能含夜盘，15:00 后仍可能触及止损。时段以交易所最新公告为准。")
            lines.append("")
        if market == "场内期权":
            lines.append("默认只给限定风险结构（垂直价差，或在标的方向明确时的保护性认沽/备兑看涨）。**默认不做裸卖波动率**。ETF期权到期一般为到期月第四个星期三，新开要求剩余不少于 7 天。")
            lines.append("")
        if market == "港股":
            lines.append("港股以港元报价，建议手数按每只股票自己的每手股数取整，并用可核验汇率折到人民币净值。信号使用港股交易日；若当日港股休市而 A 股交易，本节只说明休市，不会把上一交易日信号标成当日可执行。")
            lines.append("")
            lines += render_hk_backtest_markdown(payload.get("hk_backtest"), hk_meta)
        notes = []
        if "near_breakout" in sub.columns:
            for _, r in sub.iterrows():
                if pd.notna(r.get("near_breakout")) and r.get("near_breakout"):
                    notes.append(f"- {r['instrument_name']} {r['instrument']}：{r['near_breakout']}")
        if notes:
            lines.append("接近通道、但尚未满足开仓条件：")
            lines += notes
            lines.append("")
        skipped = sub[sub["status"].isin(["回避", "无信号"])]
        if len(skipped):
            lines.append(f"同市场其余品种为观望或回避，共 {len(skipped)} 条，详见 CSV。")
            lines.append("")

    # 分批止盈专节，避免主表过宽
    if not df.empty and "partial_plan" in df.columns:
        psub = df[df["partial_plan"].notna() & (df["partial_plan"].astype(str).str.len() > 0)]
        holdish = psub[psub["status"].isin(["新开", "持有", "退出", "建议结构", "备选结构", "回避"])] if len(psub) else psub
        lines += [
            "## 分批止盈",
            "",
            "R 定义为开仓时的初始止损距离，不用后来收紧的移动止损反推目标。报告同时给出「按规则历史进场的 2R 价」和「若今日才进场的 2R 价」。多头止盈向上取整到最小变动价位，空头向下取整。触及后只减仓一次，剩余仓位不再设第二个固定止盈。程序只出信号，不代为下单。",
            "",
        ]
        if holdish is None or holdish.empty:
            lines.append("本次没有需要单独说明的分批计划。")
            lines.append("")
        else:
            for _, r in holdish.iterrows():
                hist = r.get("tp_2r_hist") or "—"
                today = r.get("tp_2r_today") or "—"
                plan = str(r.get("partial_plan") or "").replace("\n", " ")
                lines.append(
                    f"- **{r['instrument_name']} {r['instrument']}**（{r['status']}/{r['direction']}）："
                    f"历史进场2R {hist}；若今日进场2R {today}。{plan}"
                )
            lines.append("")

    lines += render_discipline_markdown(payload, payload.get("cfg") or {})

    lines += [
        "## 如何读一行",
        "",
        "- **方向 / 状态**：做多、做空、观望、回避；状态为新开、持有、退出或期权结构建议。",
        "- **进场区**：建议等待的价格区间。若注明已远离突破位，则不要追价。",
        "- **止损 / 失效**：收盘价或结构条件触发后，该信号不再成立。不是经纪商保证止损。",
        "- **建议仓位**：按账户规模与止损距离换算，并受只数、主题与波动目标约束。不足一手会标明。港股按每手取整，并注明毕业档位与汇率。",
        "- **期限**：波段持仓，默认按日复评，不是日内剥头皮。港股按港股交易日复评。",
        "- **理由**：一句话说明通道、动量与过滤条件。",
        "- **历史进场2R / 若今日进场2R**：分批止盈目标价。前者用规则历史进场价与开仓时初始止损；后者假设今日才按收盘进场，R 用当日止损距离。不要用已收紧的移动止损去反推历史目标。",
        "- **分批计划**：触及 2R 后平一半还是因不足 2 个可交易单位整仓只走移动止损；同日触及止盈与止损时按整仓止损处理。",
        "",
        "## 免责声明",
        "",
        "历史规则在样本外可能失效。公开行情可能延迟、缺根或在换月时产生连续合约缺口。成本与滑点为保守假设，实盘以券商成交为准。本工具不连接任何交易账户。",
        "",
    ]
    if payload.get("logs"):
        lines += ["## 运行日志（摘要）", ""]
        for item in payload["logs"][-80:]:
            lines.append(f"- {item}")
        lines.append("")
    return "\n".join(lines)



def _table(df: pd.DataFrame) -> str:
    cols = list(REPORT_COLS)
    header = "| " + " | ".join(_col_zh(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r.get(c, "")
            if v is None or (isinstance(v, float) and pd.isna(v)):
                v = "—"
            s = str(v).replace("|", "/").replace("\n", " ")
            if len(s) > 120:
                s = s[:117] + "..."
            cells.append(s)
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + rows)


def _col_zh(c: str) -> str:
    return {
        "as_of": "日期",
        "market": "市场",
        "instrument": "合约/代码",
        "instrument_name": "名称",
        "direction": "方向",
        "status": "状态",
        "entry_zone": "进场区",
        "stop": "止损",
        "invalidation": "失效条件",
        "suggested_size": "建议仓位",
        "horizon": "期限",
        "reason": "理由",
        "data_asof": "数据截至",
        "cost": "成本假设",
        "tp_2r_hist": "历史进场2R",
        "tp_2r_today": "若今日进场2R",
        "partial_plan": "分批计划",
    }.get(c, c)
