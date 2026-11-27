"""
Abstract base class for all strategies.
Layer: strategy. No DB/Redis/order imports.

One signal path for live and backtest: subclasses implement `signals()` over the
whole feature frame; live trading takes the last bar via `generate_signal()`,
the backtest engine consumes the full series.
"""

import logging
from abc import ABC, abstractmethod

import pandas as pd

logger = logging.getLogger(__name__)

LONG = 1
SHORT = -1
FLAT = 0
_NAMES = {LONG: "long", SHORT: "short"}


class Strategy(ABC):
    """
    Strategies are stateless: the signal for bar i depends only on rows <= i.
    Config is passed fresh each call so hot-reload works.
    """

    @abstractmethod
    def signals(self, df: pd.DataFrame, config: dict) -> pd.Series:
        """
        Args:
            df: Feature DataFrame sorted ascending, all indicators computed.
            config: strategy section from config.yaml.

        Returns:
            int Series aligned to df.index: 1 = long, -1 = short, 0 = no signal.
        """
        ...

    def generate_signal(self, df: pd.DataFrame, config: dict, symbol: str | None = None) -> str | None:
        """Signal for the last (most recent closed) bar: 'long' | 'short' | None."""
        if df.empty:
            return None
        signal = _NAMES.get(int(self.signals(df, config).iloc[-1]))
        if signal is not None:
            logger.info(
                "signal generated",
                extra={"symbol": symbol, "signal": signal, "bar_ts": str(df.iloc[-1].get("open_time", ""))},
            )
        return signal
