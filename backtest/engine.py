"""
Event-driven bracket backtest. Layer: backtest. No DB/Redis/exchange access.

Runs the SAME code the live bot runs for each decision:
  strategy.signals()          → entry direction (live takes the last bar)
  EntryCooldown               → per-symbol throttle, recorded only on entry
  RiskManager.approve_signal  → sizing, SL/TP, daily drawdown gate, margin check

Fill model (mirrors live market entry + Bitget preset SL/TP trigger→market):
  - signal on bar i close → market entry at bar i+1 open, adverse slippage
  - SL/TP are the absolute prices the risk manager computed from bar i close
  - bar opens beyond SL/TP (gap) → filled at that open
  - SL and TP both inside one bar → SL assumed first (pessimistic)
  - risk.trailing enabled → TP only if trailing.tp_cap_r is set (entry ± cap × initial
    risk distance, same as live bracket); after each bar closes the stop is ratcheted
    via risk/trailing.trail_stop (new level applies from the NEXT bar)
  - exits fill with adverse slippage; fees charged on entry and exit notional
Not modelled: funding payments, liquidation, partial fills, multi-symbol caps.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from risk.cooldown import EntryCooldown
from risk.manager import RiskManager, TradeSpec
from risk.trailing import trail_stop, trailing_enabled
from strategy.base import LONG, SHORT, Strategy

_SIGNAL_NAMES = {LONG: "long", SHORT: "short"}


@dataclass(frozen=True)
class Costs:
    entry_fee: float  # fraction of notional
    exit_fee: float
    slippage: float  # adverse fraction of price, every market fill

    @classmethod
    def from_config(cls, config: dict) -> "Costs":
        bt = config["backtest"]
        return cls(float(bt["entry_fee"]), float(bt["exit_fee"]), float(bt["slippage"]))


@dataclass
class BacktestResult:
    trades: pd.DataFrame  # one row per closed trade
    equity: pd.Series  # mark-to-market equity at each bar close, indexed by open_time
    initial_equity: float

    def summary(self) -> dict:
        t, eq = self.trades, self.equity
        n = len(t)
        wins = t["pnl"][t["pnl"] > 0].sum() if n else 0.0
        losses = -t["pnl"][t["pnl"] < 0].sum() if n else 0.0
        daily = eq.resample("1D").last().dropna().pct_change().dropna() if len(eq) else pd.Series(dtype=float)
        sharpe = float(daily.mean() / daily.std() * np.sqrt(365)) if len(daily) > 1 and daily.std() > 0 else 0.0
        max_dd = float(((eq.cummax() - eq) / eq.cummax()).max() * 100) if len(eq) else 0.0
        final = float(eq.iloc[-1]) if len(eq) else self.initial_equity
        return {
            "n_trades": n,
            "win_rate_pct": round(float((t["pnl"] > 0).mean() * 100), 2) if n else 0.0,
            "avg_r": round(float(t["r_multiple"].mean()), 4) if n else 0.0,
            "profit_factor": round(float(wins / losses), 3) if losses > 0 else (float("inf") if wins > 0 else 0.0),
            "total_return_pct": round((final / self.initial_equity - 1) * 100, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "sharpe": round(sharpe, 3),
            "fees_paid": round(float(t["fees"].sum()), 2) if n else 0.0,
            "avg_r_by_year": (
                {int(y): round(float(v), 3) for y, v in t.groupby(t["entry_time"].dt.year)["r_multiple"].mean().items()}
                if n
                else {}
            ),
        }


def simulate(
    features: pd.DataFrame,
    strategy: Strategy,
    config: dict,
    costs: Costs,
    initial_equity: float,
    symbol: str = "BACKTEST",
) -> BacktestResult:
    """
    Args:
        features: compute_features() output, sorted ascending, with open_time.
        config:   full config dict (strategy, risk, exchange sections used).
    """
    f = features.reset_index(drop=True)
    n = len(f)
    if n == 0:
        return BacktestResult(_empty_trades(), pd.Series(dtype=float), initial_equity)

    sig = strategy.signals(f, config["strategy"]).to_numpy()
    o, h, lo, c, atr = (f[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close", "atr"))
    ts = pd.DatetimeIndex(pd.to_datetime(f["open_time"], utc=True))
    days = ts.normalize()

    timeframe: str = config["exchange"]["timeframe"]
    cooldown_bars = int(config["strategy"].get("signal_cooldown_bars", 0))
    risk = RiskManager()
    cooldown = EntryCooldown()
    trailing_cfg: dict = config["risk"].get("trailing") or {}
    trailing = trailing_enabled(trailing_cfg)
    lookback = int(trailing_cfg.get("lookback", 1)) if trailing else 1
    chan_low = pd.Series(lo).rolling(lookback, min_periods=1).min().to_numpy()
    chan_high = pd.Series(h).rolling(lookback, min_periods=1).max().to_numpy()

    cash = initial_equity
    day_start = initial_equity
    pos: Optional[_Position] = None
    pending: Optional[tuple[TradeSpec, int]] = None  # (spec, signal bar index)
    trades: list[dict] = []
    equity = np.empty(n)

    for j in range(n):
        if j == 0 or days[j] != days[j - 1]:
            day_start = cash + (pos.unrealized(o[j]) if pos else 0.0)

        if pending is not None:
            spec, i_sig = pending
            pending = None
            side = 1 if spec.side == "buy" else -1
            fill = o[j] * (1 + side * costs.slippage)
            # trailing without tp_cap_r → research mode, no TP; otherwise the risk manager's bracket TP
            tp: Optional[float] = None if trailing and not trailing_cfg.get("tp_cap_r") else spec.tp
            pos = _Position(side, fill, spec.qty, spec.sl, tp, spec.risk_usd, ts[j], i_sig, spec.sl, fill)
            cash -= fill * spec.qty * costs.entry_fee
            pos.fees += fill * spec.qty * costs.entry_fee

        if pos is not None:
            exit_px, reason = pos.check_exit(o[j], h[j], lo[j])
            if exit_px is not None:
                fill = exit_px * (1 - pos.side * costs.slippage)
                cash += _close(pos, fill, reason or "", ts[j], costs, trades)
                pos = None
            elif trailing:
                if pos.side == LONG:
                    pos.extreme = max(pos.extreme, h[j])
                    channel = chan_low[j]
                else:
                    pos.extreme = min(pos.extreme, lo[j])
                    channel = chan_high[j]
                pos.sl = trail_stop(pos.side, pos.sl, pos.extreme, atr[j], channel, trailing_cfg)

        eq_now = cash + (pos.unrealized(c[j]) if pos else 0.0)
        equity[j] = eq_now

        if pos is None and sig[j] in _SIGNAL_NAMES and j + 1 < n:
            if not cooldown.ready(symbol, ts[j], cooldown_bars, timeframe):
                continue
            spec = risk.approve_signal(
                signal=_SIGNAL_NAMES[int(sig[j])],
                price=c[j],
                atr=atr[j],
                balance=eq_now,
                day_start_balance=day_start,
                config=config,
                min_qty=0.0,
                min_notional=0.0,
                available_margin=eq_now,
            )
            if spec is not None:
                pending = (spec, j)
                cooldown.record(symbol, ts[j])

    if pos is not None:
        cash += _close(pos, c[-1], "END", ts[-1], costs, trades)
        equity[-1] = cash

    trade_df = pd.DataFrame(trades) if trades else _empty_trades()
    return BacktestResult(trade_df, pd.Series(equity, index=ts), initial_equity)


@dataclass
class _Position:
    side: int
    entry: float
    qty: float
    sl: float
    tp: Optional[float]  # None → trailing exit only
    risk_usd: float
    entry_time: pd.Timestamp
    signal_bar: int
    initial_sl: float
    extreme: float  # best price since entry (high for long, low for short)
    fees: float = 0.0

    def unrealized(self, price: float) -> float:
        return self.side * (price - self.entry) * self.qty

    def check_exit(self, op: float, hi: float, lo: float) -> tuple[Optional[float], Optional[str]]:
        if self.side == LONG:
            if op <= self.sl:
                return op, "SL_GAP"
            if self.tp is not None and op >= self.tp:
                return op, "TP_GAP"
            if lo <= self.sl:
                return self.sl, "SL"
            if self.tp is not None and hi >= self.tp:
                return self.tp, "TP"
        else:
            if op >= self.sl:
                return op, "SL_GAP"
            if self.tp is not None and op <= self.tp:
                return op, "TP_GAP"
            if hi >= self.sl:
                return self.sl, "SL"
            if self.tp is not None and lo <= self.tp:
                return self.tp, "TP"
        return None, None


def _close(pos: _Position, fill: float, reason: str, when: pd.Timestamp, costs: Costs, trades: list[dict]) -> float:
    """Record the trade; return cash delta (gross PnL minus exit fee)."""
    exit_fee = fill * pos.qty * costs.exit_fee
    gross = pos.unrealized(fill)
    fees = pos.fees + exit_fee
    pnl = gross - fees
    trades.append(
        {
            "entry_time": pos.entry_time,
            "exit_time": when,
            "side": "long" if pos.side == LONG else "short",
            "entry": pos.entry,
            "exit": fill,
            "qty": pos.qty,
            "sl": pos.initial_sl,
            "final_stop": pos.sl,
            "tp": pos.tp if pos.tp is not None else float("nan"),
            "reason": reason,
            "fees": fees,
            "pnl": pnl,
            "r_multiple": pnl / pos.risk_usd if pos.risk_usd > 0 else 0.0,
        }
    )
    return gross - exit_fee


def _empty_trades() -> pd.DataFrame:
    cols = ["entry_time", "exit_time", "side", "entry", "exit", "qty", "sl", "final_stop", "tp", "reason", "fees", "pnl", "r_multiple"]
    return pd.DataFrame({k: pd.Series(dtype="datetime64[ns, UTC]" if "time" in k else float) for k in cols})
