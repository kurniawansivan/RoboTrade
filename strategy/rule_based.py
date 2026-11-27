"""
Rule-based strategy with two modes.
Layer: strategy. No DB/Redis/order imports.

mode: fresh_cross   — only on a fresh EMA fast/slow crossover (rare, ~1/month)
mode: trend_align   — trades while trend aligned: EMA aligned + MACD momentum + RSI band
                      + 1h trend + ADX. Fires far more often (~1-3 signals/day/symbol).

Stateless and vectorized: the same bars always give the same signal. Entry
throttling (signal_cooldown_bars) lives in risk/cooldown.py.
"""

import numpy as np
import pandas as pd

from strategy.base import FLAT, LONG, SHORT, Strategy


class RuleBasedStrategy(Strategy):

    def signals(self, df: pd.DataFrame, config: dict) -> pd.Series:
        if df.empty:
            return pd.Series(dtype="int8")

        rsi_ob: float = config["rsi_overbought"]
        rsi_os: float = config["rsi_oversold"]

        ema_f = df["ema_fast"]
        ema_s = df["ema_slow"]
        rsi = df["rsi"]
        macd_hist = df["macd_hist"] if "macd_hist" in df else pd.Series(0.0, index=df.index)
        htf = df["htf_trend"] if "htf_trend" in df else pd.Series(0, index=df.index)
        vol_ok = df["volume"] > df["volume"].rolling(config["volume_ma_period"]).mean()

        if config.get("mode", "trend_align") == "fresh_cross":
            cross_up = (ema_f.shift(1) <= ema_s.shift(1)) & (ema_f > ema_s)
            cross_dn = (ema_f.shift(1) >= ema_s.shift(1)) & (ema_f < ema_s)
            long_ok = cross_up & (macd_hist > 0) & (rsi < rsi_ob) & vol_ok & (htf >= 0)
            short_ok = cross_dn & (macd_hist < 0) & (rsi > rsi_os) & vol_ok & (htf <= 0)
        else:
            adx = df["adx"] if "adx" in df else pd.Series(0.0, index=df.index)
            trending = adx >= float(config.get("adx_threshold", 0))
            vol_pass = vol_ok if bool(config.get("require_volume", False)) else True
            # Long: 5m trend up + 1h not bearish + positive momentum + not overbought
            # (no lower RSI bound — a pullback to low RSI in an uptrend is a good entry)
            long_ok = (ema_f > ema_s) & (htf >= 0) & (macd_hist > 0) & (rsi < rsi_ob) & trending & vol_pass
            short_ok = (ema_f < ema_s) & (htf <= 0) & (macd_hist < 0) & (rsi > rsi_os) & trending & vol_pass

        out = np.where(long_ok, LONG, np.where(short_ok, SHORT, FLAT))
        return pd.Series(out, index=df.index, dtype="int8")
