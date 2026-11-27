"""Engine fill rules, fees, gate, and live/backtest signal parity."""

import numpy as np
import pandas as pd
import pytest

from backtest.engine import Costs, simulate
from strategy.base import FLAT, LONG, SHORT, Strategy

ZERO = Costs(0.0, 0.0, 0.0)
CONFIG = {
    "exchange": {"timeframe": "5m"},
    "strategy": {"signal_cooldown_bars": 0},
    "risk": {
        "risk_per_trade": 0.01,
        "max_daily_drawdown": 0.04,
        "leverage": 5,
        "max_leverage": 125,
        "atr_sl_multiplier": 1.0,
        "min_sl_pct": 0.0,
        "reward_risk_ratio": 2.0,
    },
}


class _Scripted(Strategy):
    def __init__(self, sig: list[int]) -> None:
        self._sig = sig

    def signals(self, df: pd.DataFrame, config: dict) -> pd.Series:
        return pd.Series(self._sig[: len(df)], index=df.index, dtype="int8")


def bars(rows: list[tuple[float, float, float, float]], atr: float = 1.0) -> pd.DataFrame:
    """rows: (open, high, low, close). ATR fixed so SL distance = atr * 1.0."""
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["atr"] = atr
    df["open_time"] = pd.date_range("2025-01-01", periods=len(df), freq="5min", tz="UTC")
    return df


def run(rows: list[tuple[float, float, float, float]], sig: list[int], costs: Costs = ZERO, cfg: dict = CONFIG):  # type: ignore[no-untyped-def]
    return simulate(bars(rows), _Scripted(sig), cfg, costs, initial_equity=1000.0)


def test_long_hits_tp_at_plus_2r() -> None:
    # signal at close 100 → SL 99, TP 102; enter next open 100; bar 2 reaches 102
    r = run([(100, 100, 100, 100), (100, 100.5, 99.5, 100), (100, 102.5, 99.5, 102)], [LONG, FLAT, FLAT])
    t = r.trades.iloc[0]
    assert (t.reason, t.exit) == ("TP", 102)
    assert t.r_multiple == pytest.approx(2.0)
    assert r.equity.iloc[-1] == pytest.approx(1020.0)


def test_sl_assumed_first_when_both_hit_same_bar() -> None:
    r = run([(100, 100, 100, 100), (100, 103, 98, 100)], [LONG, FLAT])
    t = r.trades.iloc[0]
    assert (t.reason, t.exit) == ("SL", 99)
    assert t.r_multiple == pytest.approx(-1.0)


def test_gap_through_stop_fills_at_open() -> None:
    r = run([(100, 100, 100, 100), (100, 100, 100, 100), (97, 97, 96, 96)], [LONG, FLAT, FLAT])
    t = r.trades.iloc[0]
    assert (t.reason, t.exit) == ("SL_GAP", 97)
    assert t.r_multiple == pytest.approx(-3.0)


def test_short_tp() -> None:
    r = run([(100, 100, 100, 100), (100, 100.5, 97.5, 98)], [SHORT, FLAT])
    t = r.trades.iloc[0]
    assert (t.side, t.reason, t.exit) == ("short", "TP", 98)
    assert t.r_multiple == pytest.approx(2.0)


def test_entry_is_next_bar_open_not_signal_close() -> None:
    r = run([(100, 100, 100, 100), (100.4, 100.6, 100.2, 100.5), (100.5, 100.5, 100.5, 100.5)], [LONG, FLAT, FLAT])
    t = r.trades.iloc[0]
    assert t.entry == 100.4
    assert (t.sl, t.tp) == (99, 102)  # levels fixed from signal close, like live


def test_fees_and_slippage_reduce_pnl() -> None:
    rows = [(100, 100, 100, 100), (100, 100.5, 99.5, 100), (100, 102.5, 99.5, 102)]
    costs = Costs(entry_fee=0.0006, exit_fee=0.0006, slippage=0.0002)
    t = run(rows, [LONG, FLAT, FLAT], costs).trades.iloc[0]
    qty = 10.0  # 1% of 1000 / SL distance 1
    entry, exit_ = 100 * 1.0002, 102 * 0.9998
    expected = (exit_ - entry) * qty - (entry + exit_) * qty * 0.0006
    assert t.pnl == pytest.approx(expected)
    assert t.r_multiple < 2.0


def test_open_position_closed_at_end() -> None:
    r = run([(100, 100, 100, 100), (100, 100.5, 99.5, 100.5)], [LONG, FLAT])
    assert r.trades.iloc[0].reason == "END"


def test_no_entry_on_last_bar() -> None:
    assert run([(100, 100, 100, 100)], [LONG]).trades.empty


def test_cooldown_blocks_reentry() -> None:
    # bar 1 stops out; signal persists. Without cooldown → re-enter; with 6 bars → no.
    rows = [(100, 100, 100, 100), (100, 100, 98, 99)] + [(100, 100, 100, 100)] * 4
    sig = [LONG] * 5 + [FLAT]
    assert len(run(rows, sig).trades) == 2
    assert len(run(rows, sig, cfg={**CONFIG, "strategy": {"signal_cooldown_bars": 6}}).trades) == 1


def test_daily_drawdown_gate_stops_entries() -> None:
    # each trade loses 1R = 1% → after 4 losses equity is -3.94%, 5th loss → -4.9%; then gated
    rows = [(100, 100, 100, 100)]
    for _ in range(8):
        rows += [(100, 100, 98, 100)]
    r = run(rows, [LONG] * len(rows))
    assert len(r.trades) == 5


def test_summary_fields() -> None:
    r = run([(100, 100, 100, 100), (100, 102.5, 99.5, 102)], [LONG, FLAT])
    s = r.summary()
    assert s["n_trades"] == 1 and s["win_rate_pct"] == 100.0 and s["avg_r"] == pytest.approx(2.0)
    assert s["avg_r_by_year"] == {2025: 2.0}


def test_live_generate_signal_matches_backtest_series() -> None:
    """Parity: live (last bar of a growing window) == backtest (full vectorized series)."""
    from strategy.rule_based import RuleBasedStrategy

    rng = np.random.default_rng(7)
    n = 300
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    df = pd.DataFrame(
        {
            "open_time": pd.date_range("2025-01-01", periods=n, freq="5min", tz="UTC"),
            "close": close,
            "volume": rng.uniform(1, 10, n),
            "ema_fast": pd.Series(close).ewm(span=5).mean(),
            "ema_slow": pd.Series(close).ewm(span=20).mean(),
            "rsi": rng.uniform(20, 80, n),
            "macd_hist": rng.normal(0, 1, n),
            "htf_trend": rng.choice([-1, 0, 1], n),
            "adx": rng.uniform(10, 40, n),
        }
    )
    for mode in ("trend_align", "fresh_cross"):
        cfg = {"mode": mode, "rsi_overbought": 68, "rsi_oversold": 32, "volume_ma_period": 20, "adx_threshold": 20}
        strat = RuleBasedStrategy()
        series = strat.signals(df, cfg)
        names = {LONG: "long", SHORT: "short", FLAT: None}
        live = [strat.generate_signal(df.iloc[: k + 1], cfg) for k in range(n)]
        assert live == [names[int(v)] for v in series], mode
        assert (series != 0).sum() > 0, mode
