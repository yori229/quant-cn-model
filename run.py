#!/usr/bin/env python3
"""生成当日（Asia/Shanghai）三市场规则化信号报告。不代为下单。"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_cn.config import load_config
from quant_cn.markets.equity import run_equity
from quant_cn.markets.futures import run_futures
from quant_cn.markets.hk import run_hk
from quant_cn.markets.options import run_options
from quant_cn.discipline import risk_snapshot
from quant_cn.partial_tp import finalize_partial_sizes
from quant_cn.report import write_reports


def parse_iv_rank(items: list[str] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for raw in items or []:
        if "=" not in raw:
            raise SystemExit(f"--iv-rank 格式应为 代码=分位，例如 510300=65，收到：{raw}")
        k, v = raw.split("=", 1)
        out[k.strip()] = float(v)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="中国市场规则化量化信号（不代为下单）")
    p.add_argument("--markets", default="all", help="all 或逗号分隔：equity,futures,options")
    p.add_argument("--as-of", default="", help="YYYY-MM-DD，默认今天（Asia/Shanghai）")
    p.add_argument("--nav", type=float, default=None, help="账户规模（元），默认读取配置")
    p.add_argument("--config", default="", help="配置文件路径")
    p.add_argument("--iv-rank", action="append", default=[], help="手工IV分位，可重复，如 510300=65")
    p.add_argument("--out-dir", default="", help="报告输出目录，默认 reports/")
    p.add_argument("--out-name", default="", help="报告文件名（不含扩展名），默认 signals_YYYY-MM-DD")
    args = p.parse_args(argv)

    cfg = load_config(args.config or None)
    tz = cfg.get("timezone") or "Asia/Shanghai"
    now = pd.Timestamp.now(tz=tz)
    as_of = pd.Timestamp(args.as_of, tz=tz).tz_localize(None).normalize() if args.as_of else now.tz_localize(None).normalize()
    nav = float(args.nav if args.nav is not None else cfg["default_nav_cny"])
    markets = {m.strip().lower() for m in (args.markets or "all").split(",")}
    if "all" in markets:
        markets = {"equity", "futures", "options"}

    logs: list[str] = [f"运行时间 {now.strftime('%Y-%m-%d %H:%M:%S %Z')}，信号日期 {as_of.date()}"]
    warnings: list[str] = []
    rows: list[dict] = []
    regime = None
    hk_regime = None
    hk_meta = None
    hk_backtest = None
    etf_bars = None
    equity_rows: list[dict] = []
    ran_markets: set[str] = set()

    if "equity" in markets:
        try:
            eq = run_equity(cfg, as_of, nav, logs)
            if not eq.get("ok"):
                warnings.append(eq.get("error") or "A股/ETF 模块失败")
            else:
                equity_rows = eq["rows"]
                rows.extend(eq["rows"])
                regime = eq.get("regime")
                etf_bars = eq.get("bars")
                ran_markets.add("A股ETF")
        except Exception as e:
            warnings.append(f"A股/ETF 模块异常：{e}")
            logs.append(traceback.format_exc())
        # 港股在同一 --markets equity 批次，但是独立账本与独立章节
        if (cfg.get("hk_equity") or {}).get("enabled", True):
            try:
                hk = run_hk(cfg, as_of, nav, logs, now=now)
                if not hk.get("ok"):
                    warnings.append(hk.get("error") or "港股模块失败")
                else:
                    if hk.get("skipped"):
                        logs.append("已跳过港股模块（配置关闭）")
                    else:
                        rows.extend(hk.get("rows") or [])
                        hk_regime = hk.get("regime")
                        hk_meta = hk.get("meta")
                        hk_backtest = hk.get("backtest")
                        ran_markets.add("港股")
                        if hk.get("closed"):
                            warnings.append(hk_meta.get("holiday_note") or "港股休市或当日行情不可用，不把过期信号当作当日可执行。")
                        elif (hk_meta or {}).get("graduation_status") == "观察/研究":
                            warnings.append("港股账本目前为观察/研究，不给出满仓可执行手数。详见报告港股节。")
            except Exception as e:
                warnings.append(f"港股模块异常：{e}")
                logs.append(traceback.format_exc())
        else:
            logs.append("已跳过港股模块（配置关闭）")
    else:
        logs.append("已跳过 A股/ETF 与港股模块")

    if "futures" in markets:
        try:
            fu = run_futures(cfg, as_of, nav, logs, regime)
            if fu.get("ok"):
                rows.extend(fu["rows"])
                ran_markets.add("国内期货")
                if fu.get("curves_ok") == 0:
                    warnings.append("期货期限结构未能可靠获取，期货信号仅依据通道与时间序列动量。")
            else:
                warnings.append("期货模块未成功")
        except Exception as e:
            warnings.append(f"国内期货模块异常：{e}")
            logs.append(traceback.format_exc())
    else:
        logs.append("已跳过国内期货模块")

    if "options" in markets:
        if "equity" not in markets and etf_bars is None:
            warnings.append("期权模块建议先运行股票ETF以获得标的信号；本次将尽量独立拉取规则，但可能更多依赖手工输入。")
        try:
            op = run_options(cfg, as_of, nav, logs, equity_rows, etf_bars, parse_iv_rank(args.iv_rank))
            if op.get("ok"):
                rows.extend(op["rows"])
                ran_markets.add("场内期权")
                if op.get("missing"):
                    warnings.append("部分期权标的链数据缺失，已输出手工输入规则：" + "、".join(op["missing"]))
            else:
                warnings.append("期权模块未成功")
        except Exception as e:
            warnings.append(f"场内期权模块异常：{e}。决策规则仍见文档，可用 --iv-rank 手工输入分位。")
            logs.append(traceback.format_exc())
    else:
        logs.append("已跳过场内期权模块")

    if not rows and not warnings:
        warnings.append("三个市场均无输出行，请检查网络与 cache/ 中是否已有缓存日线。")

    # 11 月期权到期提示：第四个星期三
    if as_of.month == 11 and as_of.day >= 20:
        warnings.append("若当日为 ETF 期权到期月的第四个星期三，近月合约可能正在到期，新开结构应使用次月或剩余不少于 7 天的合约。")

    warnings.append("公开行情可能较交易所官方结算延迟或缺当日K。黄金/白银/原油在夜盘仍会交易，本报告使用的日K在夜盘开始后可能被改写。")
    ptp = cfg.get("partial_take_profit") or {}
    if ptp.get("enabled", True):
        warnings.append(
            f"分批止盈默认开启：按开仓初始止损距离计算{float(ptp.get('r_multiple', 2)):.0f}R，触及后平{float(ptp.get('reduce_fraction', 0.5)):.0%}；不足2个可交易单位不分批；同日触及止盈与止损且无法判定先后时视为整仓止损。报告同时给出历史进场2R与若今日才进场的2R。"
        )
    warnings.append("使用者自行下单。本程序不会登录券商或路由订单。过往规则表现不代表未来收益。")

    rows = finalize_partial_sizes(rows, cfg)

    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "reports"
    day = as_of.strftime("%Y-%m-%d")
    stem = args.out_name.strip() if args.out_name else f"signals_{day}"
    path_md = out_dir / f"{stem}.md"
    path_csv = out_dir / f"{stem}.csv"
    payload = {
        "as_of": day,
        "nav": nav,
        "book_vol_target": cfg["book_vol_target"],
        "risk_fraction_per_name": cfg["risk_fraction_per_name"],
        "rows": rows,
        "regime": regime,
        "hk_regime": hk_regime,
        "hk_meta": hk_meta,
        "hk_backtest": {k: v for k, v in (hk_backtest or {}).items() if k not in ("curve", "trades")} if hk_backtest else None,
        "warnings": warnings,
        "logs": logs,
        "cfg": cfg,
        "ran_markets": ran_markets,
        "risk_snapshot": risk_snapshot(rows, nav, cfg),
    }
    write_reports(path_md, path_csv, payload)
    print(f"报告已写入 {path_md}")
    print(f"表格已写入 {path_csv}")
    print(f"信号行数：{len(rows)}；警告：{len(warnings)}")
    for w in warnings:
        print(" -", w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
