import numpy as np
import pandas as pd
import pytest

from backtest.engine import Costs, simulate
from risk.trailing import trail_stop
from strategy.base import FLAT, LONG, SHORT
from strategy.trend_breakout import TrendBreakoutStrategy
from tests.test_backtest_engine import CONFIG, _Scripted, bars

CH = {"type": "chandelier", "atr_mult": 3.0}
DC = {"type": "donchian", "lookback": 10}


class TestTrailStop:
    def test_chandelier_long_ratchets_up_only(self) -> None:
        assert trail_stop(1, 90, extreme=110, atr=2, channel=0, trailing_cfg=CH) == 104
        assert trail_stop(1, 104, extreme=105, atr=2, channel=0, trailing_cfg=CH) == 104

    def test_chandelier_short(self) -> None:
        assert trail_stop(-1, 110, extreme=90, atr=2, channel=0, trailing_cfg=CH) == 96

    def test_donchian_uses_channel(self) -> None:
        assert trail_stop(1, 90, extreme=0, atr=0, channel=95, trailing_cfg=DC) == 95
        assert trail_stop(-1, 110, extreme=0, atr=0, channel=105, trailing_cfg=DC) == 105

    def test_none_and_unknown(self) -> None:
        assert trail_stop(1, 90, 110, 2, 95, {"type": "none"}) == 90
        with pytest.raises(ValueError):
            trail_stop(1, 90, 110, 2, 95, {"type": "bogus"})


def test_engine_trailing_lets_winner_run_past_2r_then_exits_on_trail() -> None:
    cfg = {**CONFIG, "risk": {**CONFIG["risk"], "trailing": {"type": "chandelier", "atr_mult": 1.0}}}
    # entry 100, initial SL 99 (atr 1). Rally to 106 (> 2R TP of 102, ignored), trail → 105, then drop.
    rows = [
        (100, 100, 100, 100),
        (100, 101, 99.5, 101),   # trail → 100
        (101, 104, 100.5, 104),  # trail → 103
        (104, 106, 103.5, 106),  # trail → 105
        (106, 106, 104, 104.5),  # low 104 ≤ 105 → exit at 105
    ]
    t = simulate(bars(rows), _Scripted([LONG] + [FLAT] * 4), cfg, Costs(0, 0, 0), 1000.0).trades.iloc[0]
    assert (t.reason, t.exit, t.final_stop, t.sl) == ("SL", 105, 105, 99)
    assert t.r_multiple == pytest.approx(5.0)
    assert np.isnan(t.tp)


def test_engine_trail_applies_from_next_bar_only() -> None:
    cfg = {**CONFIG, "risk": {**CONFIG["risk"], "trailing": {"type": "chandelier", "atr_mult": 1.0}}}
    # bar 1 high 105 and low 99.5 in same bar: stop still 99 during bar 1 → no exit
    rows = [(100, 100, 100, 100), (100, 105, 99.5, 104), (104.3, 104.5, 103.9, 104)]
    t = simulate(bars(rows), _Scripted([LONG, FLAT, FLAT]), cfg, Costs(0, 0, 0), 1000.0).trades.iloc[0]
    assert (t.reason, t.exit) == ("SL", 104)  # bar 2 low 103.9 ≤ trailed 104


def test_breakout_signals_and_live_parity() -> None:
    rng = np.random.default_rng(3)
    n = 400
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    df = pd.DataFrame(
        {
            "open_time": pd.date_range("2025-01-01", periods=n, freq="4h", tz="UTC"),
            "close": close,
            "high": close + rng.uniform(0, 1, n),
            "low": close - rng.uniform(0, 1, n),
            "ema_slow": pd.Series(close).ewm(span=50).mean(),
        }
    )
    cfg = {"donchian_lookback": 20}
    s = TrendBreakoutStrategy()
    series = s.signals(df, cfg)
    assert {LONG, SHORT} <= set(series.unique())
    upper = df["high"].rolling(20).max().shift(1)
    assert ((series == LONG) <= (df["close"] > upper)).all()
    names = {LONG: "long", SHORT: "short", FLAT: None}
    assert [s.generate_signal(df.iloc[: k + 1], cfg) for k in range(n)] == [names[int(v)] for v in series]


def test_next_live_stop_uses_bars_since_entry_extreme() -> None:
    from risk.trailing import next_live_stop

    bars_all = pd.DataFrame({"high": [200, 105, 110], "low": [95, 100, 104], "atr": [2, 2, 2]})
    since_entry = bars_all.iloc[1:]  # the 200 high was before entry and must be ignored
    assert next_live_stop(1, 99, since_entry, bars_all, CH) == 104  # 110 - 3*2
    assert next_live_stop(1, 99, since_entry.iloc[0:0], bars_all, CH) == 99


def test_risk_manager_tp_is_cap_when_trailing() -> None:
    from risk.manager import RiskManager

    cfg = {**CONFIG, "risk": {**CONFIG["risk"], "trailing": {"type": "chandelier", "atr_mult": 3.0, "tp_cap_r": 10.0}}}
    spec = RiskManager().approve_signal("long", 100.0, 1.0, 1000.0, 1000.0, cfg, 0.0, 0.0)
    assert spec is not None and (spec.sl, spec.tp) == (99, 110)
    plain = RiskManager().approve_signal("long", 100.0, 1.0, 1000.0, 1000.0, CONFIG, 0.0, 0.0)
    assert plain is not None and plain.tp == 102
