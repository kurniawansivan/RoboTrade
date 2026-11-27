"""
Donchian breakout trend strategy.
Layer: strategy. No DB/Redis/order imports.

Long when the bar closes above the highest high of the previous `donchian_lookback`
bars AND above the slow EMA (trend filter); short is the mirror image.
Intended for higher timeframes (1h/4h) paired with a trailing exit
(risk.trailing), where profit comes from a few long trends.
"""

import numpy as np
import pandas as pd

from strategy.base import FLAT, LONG, SHORT, Strategy


class TrendBreakoutStrategy(Strategy):

    def signals(self, df: pd.DataFrame, config: dict) -> pd.Series:
        if df.empty:
            return pd.Series(dtype="int8")
        n = int(config["donchian_lookback"])
        upper = df["high"].rolling(n).max().shift(1)
        lower = df["low"].rolling(n).min().shift(1)
        close, trend = df["close"], df["ema_slow"]
        long_ok = (close > upper) & (close > trend)
        short_ok = (close < lower) & (close < trend)
        out = np.where(long_ok, LONG, np.where(short_ok, SHORT, FLAT))
        return pd.Series(out, index=df.index, dtype="int8")
