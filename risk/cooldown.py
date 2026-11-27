"""
Per-symbol entry cooldown.
Layer: risk. Pure in-memory state — no DB/Redis/exchange.

Recorded only when an entry order is actually submitted, so a signal rejected
by the position cap, halt flag or risk manager does not silence the symbol.
"""

import pandas as pd


class EntryCooldown:
    def __init__(self) -> None:
        self._last_entry: dict[str, pd.Timestamp] = {}

    def ready(self, symbol: str, bar_ts: pd.Timestamp, cooldown_bars: int, timeframe: str) -> bool:
        if cooldown_bars <= 0:
            return True
        prev = self._last_entry.get(symbol)
        if prev is None:
            return True
        return pd.Timestamp(bar_ts) - prev >= pd.Timedelta(timeframe.replace("m", "min")) * cooldown_bars

    def record(self, symbol: str, bar_ts: pd.Timestamp) -> None:
        self._last_entry[symbol] = pd.Timestamp(bar_ts)
