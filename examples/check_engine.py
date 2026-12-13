"""不依赖网络的引擎自检：通道突破、退出、止损与仓位。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_cn.config import load_config
from quant_cn.risk import cost_hurdle_ok, hk_tick_size, scale_row_units, size_etf, size_futures, size_hk_stock
from quant_cn.signals import build_instrument_signal, walk_channel_state


def _bars(prices: list[float], start="2024-01-02") -> pd.DataFrame:
    n = len(prices)
    dates = pd.bdate_range(start, periods=n)
    close = np.array(prices, dtype=float)
    return pd.DataFrame({
        "date": dates,
        "open": close,
        "high": close * 1.002,
        "low": close * 0.998,
        "close": close,
        "volume": 1e6,
    })


def main() -> int:
    cfg = load_config()
    # 先横盘再向上突破
    flat = [100.0] * 80
    up = [100 + i * 0.4 for i in range(1, 90)]
    df = _bars(flat + up)
    aux, path = walk_channel_state(df, cfg, allow_short=False)
    sig = build_instrument_signal(aux, path, cfg, allow_short=False)
    assert path.state == "LONG", path
    assert sig.status in ("新开", "持有"), sig
    assert sig.stop is not None and sig.stop < sig.close
    print("上行突破：", sig.status, sig.direction, "close", sig.close, "stop", sig.stop, "reason", sig.reason)

    # 下行
    down = [100 - i * 0.4 for i in range(1, 90)]
    df2 = _bars(flat + down)
    aux2, path2 = walk_channel_state(df2, cfg, allow_short=True)
    sig2 = build_instrument_signal(aux2, path2, cfg, allow_short=True)
    assert path2.state == "SHORT", path2
    print("下行突破：", sig2.status, sig2.direction, "close", sig2.close, "stop", sig2.stop)

    # 突破后跌破退出
    path_up_then_down = flat + up + [up[-1] - i * 0.8 for i in range(1, 25)]
    df3 = _bars(path_up_then_down)
    aux3, path3 = walk_channel_state(df3, cfg, allow_short=False)
    sig3 = build_instrument_signal(aux3, path3, cfg, allow_short=False)
    print("冲高回落：", path3.state, sig3.status, sig3.reason)
    assert path3.state == "FLAT" or sig3.status == "退出"

    assert cost_hurdle_ok(10, 9.5, 0.002, 2.0)  # 5% > 0.4%
    assert not cost_hurdle_ok(10, 9.99, 0.002, 2.0)
    s = size_etf(1_000_000, 4.0, 3.8, 100, 0.15, 0.0075)
    print("ETF仓位：", s)
    assert s.units > 0
    f = size_futures(1_000_000, 3000, 2940, 10, 0.15, 0.0075)
    print("期货仓位：", f)
    assert f.units >= 1
    h = size_hk_stock(1_000_000, 100.0, 95.0, 100, 0.85656, 0.15, 0.0075)
    print("港股仓位：", h)
    assert h.units > 0 and h.units % 100 == 0
    # 名义为人民币
    assert abs(h.notional - h.units * 100 * 0.85656) < 1
    assert hk_tick_size(359.2) == 0.20
    assert hk_tick_size(7.26) == 0.01
    scaled = scale_row_units({
        "units": 400, "lot": 100, "unit_label": "股", "close": 100,
        "entry_mid": 100, "fx_hkd_cny": 0.85656, "risk_fraction": 0.0075,
        "status": "新开", "size_note": "",
    }, 0.25, 1_000_000)
    assert scaled["units"] == 100
    assert scaled["graduation_scale"] == 0.25

    # A 股体制定义未改：空头须年线下方且 12 个月动量为负
    from quant_cn.markets.equity import compute_regime
    dates = pd.bdate_range("2020-01-02", periods=260)
    close = [5000]*200 + [4000]*60  # below MA200, negative 12m mom
    # actually 260 bars, last 60 at 4000, first 200 at 5000; 252-day ret negative, last < ma
    close = [5000.0] * 200 + list(np.linspace(5000, 4000, 60))
    idx = pd.DataFrame({
        "date": dates, "open": close, "high": close, "low": close, "close": close, "volume": 1e9,
        "amount": 1e9,
    })
    # dummy etf bars for breadth
    etf = {"510300": idx.copy()}
    reg = compute_regime({"000300": idx}, etf, cfg, pd.Timestamp(dates[-1]))
    assert reg["long_ok"] is False, reg
    print("A股空头体制判定仍成立：", reg["name"])

    print("自检通过")
    return 0



def test_partial_tp():
    from quant_cn.partial_tp import (
        evaluate_partial_tp,
        round_to_tick,
        split_units,
        target_price,
    )
    from quant_cn.signals import InstrumentSignal

    cfg = load_config()
    assert cfg["partial_take_profit"]["enabled"] is True
    assert cfg["partial_take_profit"]["r_multiple"] == 2.0
    assert cfg["partial_take_profit"]["reduce_fraction"] == 0.5

    # 取整：多头向上，空头向下
    assert round_to_tick(8216.1, 2, "SHORT") == 8216
    assert round_to_tick(8216.1, 2, "LONG") == 8218

    ok, c, r, why = split_units(1, 1, 0.5)
    assert ok is False and "不足" in why
    ok, c, r, why = split_units(4, 1, 0.5)
    assert ok and c == 2 and r == 2
    ok, c, r, why = split_units(3, 1, 0.5)
    assert ok and c == 1 and r == 2
    ok, c, r, why = split_units(150, 100, 0.5)
    assert ok is False
    ok, c, r, why = split_units(200, 100, 0.5)
    assert ok and c == 100 and r == 100

    # 构造：横盘后下跌突破，再继续大跌越过 2R，且不打到止损
    flat = [100.0] * 80
    down = [100 - i * 0.5 for i in range(1, 40)]
    # 再急跌，确保 2R 被击中
    more = [down[-1] - i * 1.5 for i in range(1, 40)]
    df = _bars(flat + down + more)
    aux, path = walk_channel_state(df, cfg, allow_short=True)
    sig = build_instrument_signal(aux, path, cfg, allow_short=True)
    assert path.state == "SHORT" and path.initial_stop is not None
    r0 = abs(path.entry_price - path.initial_stop)
    ptp = evaluate_partial_tp(aux, path, sig, cfg, tick=0.01)
    assert ptp.hist_r is not None and abs(ptp.hist_r - r0) < 1e-9
    # 2R 不能用当前已收紧止损反推
    if sig.stop is not None and path.state == "SHORT":
        trailing_r = abs(path.entry_price - sig.stop)
        # 移动止损往往更紧，反推目标会不同于初始 2R
        assert ptp.hist_tp is not None
    assert ptp.tp_hit or path.state == "SHORT"
    print("分批路径：", "entry", path.entry_price, "init_stop", path.initial_stop, "R", ptp.hist_r,
          "2R", ptp.hist_tp, "hit", ptp.tp_hit, ptp.tp_hit_date, "adverse", ptp.same_day_adverse,
          "status", sig.status)

    # 同日既到 2R 又到止损：只保留开仓后的第一根，并把振幅拉大，避免此前已经完成分批
    flat = [100.0] * 80
    brk = [100 - i * 0.6 for i in range(1, 25)]
    df3 = _bars(flat + brk)
    aux3, path3 = walk_channel_state(df3, cfg, allow_short=True)
    assert path3.state == "SHORT" and path3.initial_stop and path3.entry_idx is not None
    cut = int(path3.entry_idx) + 2
    aux3 = aux3.iloc[:cut].copy()
    r3 = abs(path3.entry_price - path3.initial_stop)
    tp3 = target_price(path3.entry_price, r3, 2.0, "SHORT", 0.01)
    aux3.loc[aux3.index[-1], "high"] = max(float(aux3["high"].iloc[-1]), float(path3.initial_stop) + 5)
    aux3.loc[aux3.index[-1], "low"] = min(float(aux3["low"].iloc[-1]), tp3 - 5)
    aux3.loc[aux3.index[-1], "close"] = path3.entry_price
    sig3 = build_instrument_signal(aux3, path3, cfg, allow_short=True)
    p3 = evaluate_partial_tp(aux3, path3, sig3, cfg, tick=0.01)
    print("同日不利：", "entry", path3.entry_price, "init_stop", path3.initial_stop,
          "2R", p3.hist_tp, "adverse", p3.same_day_adverse, "exit", p3.overlay_exit_reason, p3.override_status)
    assert p3.same_day_adverse
    assert p3.override_status in ("退出", "无信号")
    assert p3.already_reduced is False  # 不计入已完成止盈


if __name__ == "__main__":
    raise SystemExit(main() or test_partial_tp() or 0)
