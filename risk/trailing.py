"""
Trailing stop rules. Layer: risk. Pure functions — usable by backtest and,
later, by live order management.

Config (risk.trailing):
  type: none | chandelier | donchian
  atr_mult: float   # chandelier: stop = extreme since entry -/+ atr_mult * ATR
  lookback: int     # donchian:   stop = lowest low / highest high of last N bars

The stop only ever moves in the trade's favour.
"""

import pandas as pd


def next_live_stop(
    side: int,
    current_stop: float,
    bars_since_entry: pd.DataFrame,
    recent_bars: pd.DataFrame,
    trailing_cfg: dict,
) -> float:
    """
    Live helper: stop for the next bar from closed bars (columns high/low/atr).
    bars_since_entry: closed bars from the entry bar onward (for the extreme).
    recent_bars:      the latest closed bars (for donchian channel / current ATR).
    """
    if bars_since_entry.empty or recent_bars.empty:
        return current_stop
    lookback = int(trailing_cfg.get("lookback", 1))
    if side == 1:
        extreme = float(bars_since_entry["high"].max())
        channel = float(recent_bars["low"].tail(lookback).min())
    else:
        extreme = float(bars_since_entry["low"].min())
        channel = float(recent_bars["high"].tail(lookback).max())
    return trail_stop(side, current_stop, extreme, float(recent_bars["atr"].iloc[-1]), channel, trailing_cfg)


def trailing_enabled(trailing_cfg: dict | None) -> bool:
    return bool(trailing_cfg) and trailing_cfg.get("type", "none") != "none"


def trail_stop(
    side: int,
    stop: float,
    extreme: float,
    atr: float,
    channel: float,
    trailing_cfg: dict,
) -> float:
    """
    Args:
        side:    1 long, -1 short
        stop:    current stop price
        extreme: highest high (long) / lowest low (short) since entry, incl. this bar
        atr:     ATR at this bar
        channel: lowest low (long) / highest high (short) of the last `lookback` bars, incl. this bar
    Returns:
        new stop price (never looser than `stop`)
    """
    kind = trailing_cfg.get("type", "none")
    if kind == "chandelier":
        candidate = extreme - side * float(trailing_cfg["atr_mult"]) * atr
    elif kind == "donchian":
        candidate = channel
    elif kind == "none":
        return stop
    else:
        raise ValueError(f"unknown trailing type: {kind}")
    return max(stop, candidate) if side == 1 else min(stop, candidate)
