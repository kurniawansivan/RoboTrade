import pandas as pd

from data.ingestion import advance_bar_state
from risk.cooldown import EntryCooldown

T0, T1, T2 = 0, 300_000, 600_000


def c(ts: int, close: float) -> list[float]:
    return [ts, close, close, close, close, 1.0]


class TestAdvanceBarState:
    def test_single_update_same_bar_closes_nothing(self) -> None:
        forming, closed = advance_bar_state(c(T0, 1), [c(T0, 2)])
        assert forming == c(T0, 2)
        assert closed == []

    def test_single_new_bar_closes_previous_with_last_seen_values(self) -> None:
        forming, closed = advance_bar_state(c(T0, 2), [c(T1, 3)])
        assert forming == c(T1, 3)
        assert closed == [c(T0, 2)]

    def test_multi_bar_update_closes_each_once(self) -> None:
        forming, closed = advance_bar_state(c(T0, 1), [c(T1, 2), c(T2, 3), c(T0, 9)])
        assert forming == c(T2, 3)
        assert [b[0] for b in closed] == [T0, T1]

    def test_stale_update_ignored(self) -> None:
        forming, closed = advance_bar_state(c(T1, 5), [c(T0, 9)])
        assert forming == c(T1, 5)
        assert closed == []

    def test_no_prior_state(self) -> None:
        forming, closed = advance_bar_state(None, [c(T0, 1)])
        assert forming == c(T0, 1)
        assert closed == []


class TestEntryCooldown:
    ts = pd.Timestamp("2026-01-01T00:00:00Z")

    def test_ready_before_any_entry(self) -> None:
        assert EntryCooldown().ready("BTC", self.ts, 6, "5m")

    def test_blocks_within_window_then_releases(self) -> None:
        cd = EntryCooldown()
        cd.record("BTC", self.ts)
        assert not cd.ready("BTC", self.ts + pd.Timedelta("25min"), 6, "5m")
        assert cd.ready("BTC", self.ts + pd.Timedelta("30min"), 6, "5m")

    def test_per_symbol(self) -> None:
        cd = EntryCooldown()
        cd.record("BTC", self.ts)
        assert cd.ready("ETH", self.ts, 6, "5m")

    def test_zero_disables(self) -> None:
        cd = EntryCooldown()
        cd.record("BTC", self.ts)
        assert cd.ready("BTC", self.ts, 0, "5m")


class _Done(Exception):
    pass


class _FakeExchange:
    """
    Mimics ccxt.pro with newUpdates=True: each watch_ohlcv returns only the
    changed candle. REST answers come from `rest_snapshots`, one per call.
    """

    def __init__(self, ws_updates: list[list[list[float]]], rest_snapshots: list[list[list[float]]]) -> None:
        self._ws = iter(ws_updates)
        self._rest = rest_snapshots
        self._rest_calls = 0

    async def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int) -> list[list[float]]:
        snap = self._rest[min(self._rest_calls, len(self._rest) - 1)]
        self._rest_calls += 1
        return snap[-limit:]

    async def watch_ohlcv(self, symbol: str, timeframe: str) -> list[list[float]]:
        try:
            return next(self._ws)
        except StopIteration:
            raise _Done

    async def close(self) -> None:
        pass


class _FakeRedis:
    async def set(self, *_: object) -> None:
        pass


def test_ws_loop_calls_on_candle_once_per_closed_bar(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import asyncio

    import data.ingestion as ing

    step = 300_000
    hist = [c(i * step, 100 + i) for i in range(10)]  # last row (i=9) is forming
    ws = [[c(9 * step, 110)], [c(9 * step, 111)], [c(10 * step, 112)], [c(10 * step, 113)], [c(11 * step, 114)]]
    rest_after = hist[:9] + [c(9 * step, 111.5), c(10 * step, 113.5), c(11 * step, 114)]
    fake = _FakeExchange(ws, [hist, rest_after])
    monkeypatch.setattr(ing, "_build_exchange", lambda cfg, sb: fake)
    monkeypatch.setattr(ing, "upsert_candles", lambda *a, **k: None)
    monkeypatch.setattr(ing, "compute_features", lambda df, cfg: df)

    seen: list[tuple[int, float]] = []

    async def on_candle(sym: str, df: pd.DataFrame) -> None:
        seen.append((df["open_time"].iloc[-1].value // 1_000_000, float(df["close"].iloc[-1])))

    cfg = {"exchange": {"symbol": "X", "timeframe": "5m"}, "data": {"candle_cache_size": 50}}
    try:
        asyncio.run(ing.run_ws_loop(None, _FakeRedis(), cfg, {}, on_candle))  # type: ignore[arg-type]
    except _Done:
        pass

    # one call per closed bar, with REST-final values (not last WS tick)
    assert seen == [(9 * step, 111.5), (10 * step, 113.5)]
