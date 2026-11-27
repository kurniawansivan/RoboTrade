"""
WebSocket + REST data fetcher via ccxt.pro.
Layer: data. Pushes candles to TimescaleDB + Redis cache.
"""

import asyncio
import json
import logging
import os
from typing import Awaitable, Callable, Optional

import ccxt.pro as ccxtpro
import pandas as pd
import redis.asyncio as aioredis
from dotenv import load_dotenv
from sqlalchemy.engine import Engine

from data.features import compute_features
from data.storage import upsert_candles

load_dotenv(dotenv_path="config/.env")
logger = logging.getLogger(__name__)

# Closed bars refetched via REST on each bar close (covers short WS gaps).
_CLOSE_REFETCH_BARS = 5


def _build_exchange(config: dict, sandbox: bool) -> ccxtpro.Exchange:
    exchange_cls = getattr(ccxtpro, config["exchange"]["name"])
    exchange = exchange_cls(
        {
            "apiKey": os.environ["BITGET_API_KEY"],
            "secret": os.environ["BITGET_API_SECRET"],
            "password": os.environ["BITGET_API_PASSPHRASE"],
        }
    )
    exchange.set_sandbox_mode(sandbox)
    return exchange


async def fetch_historical(
    exchange: ccxtpro.Exchange,
    symbol: str,
    timeframe: str,
    limit: int = 1000,
) -> pd.DataFrame:
    """
    Fetch historical OHLCV via REST. Returns DataFrame sorted ascending.
    """
    logger.info("fetching historical OHLCV", extra={"symbol": symbol, "limit": limit})
    raw = await exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume"])
    df["open_time"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.drop(columns=["ts"]).sort_values("open_time").reset_index(drop=True)
    return df


async def _push_to_redis(
    redis_client: aioredis.Redis,
    symbol: str,
    timeframe: str,
    df: pd.DataFrame,
    cache_size: int,
) -> None:
    """Overwrite Redis cache with latest `cache_size` candles as JSON list."""
    key = f"candles:{symbol}:{timeframe}"
    rows = df.tail(cache_size).copy()
    rows["open_time"] = rows["open_time"].astype(str)
    payload = rows.to_dict(orient="records")
    await redis_client.set(key, json.dumps(payload))
    logger.debug("redis cache updated", extra={"key": key, "rows": len(payload)})


Candle = list[float]  # [ts_ms, open, high, low, close, volume]


def advance_bar_state(
    forming: Candle | None, updates: list[Candle]
) -> tuple[Candle | None, list[Candle]]:
    """
    Fold WebSocket candle updates into (forming_bar, newly_closed_bars).

    ccxt.pro returns only the candles updated since the previous call (often 1),
    so a bar is known to be closed only when a candle with a later timestamp
    arrives. Updates older than the forming bar are ignored.
    """
    closed: list[Candle] = []
    for c in sorted(updates, key=lambda x: x[0]):
        if forming is None or c[0] == forming[0]:
            forming = list(c)
        elif c[0] > forming[0]:
            closed.append(forming)
            forming = list(c)
    return forming, closed


def _candles_to_df(candles: list[Candle]) -> pd.DataFrame:
    df = pd.DataFrame(candles, columns=["ts", "open", "high", "low", "close", "volume"])
    df["open_time"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df.drop(columns=["ts"])


async def _closed_bars_df(
    exchange: ccxtpro.Exchange,
    symbol: str,
    timeframe: str,
    ws_closed: list[Candle],
    forming_ts_ms: int,
) -> pd.DataFrame:
    """
    Final values for just-closed bars. Prefer exchange REST (authoritative final
    OHLCV, also back-fills small gaps); fall back to last WebSocket values.
    """
    try:
        rest = await fetch_historical(exchange, symbol, timeframe, limit=_CLOSE_REFETCH_BARS)
        cutoff = pd.Timestamp(forming_ts_ms, unit="ms", tz="UTC")
        rest = rest[rest["open_time"] < cutoff]
        if not rest.empty:
            return rest.reset_index(drop=True)
        logger.error("REST close refetch returned no closed bars", extra={"symbol": symbol})
    except (ccxtpro.NetworkError, ccxtpro.ExchangeError) as exc:
        logger.error("REST close refetch failed, using WS values", exc_info=exc, extra={"symbol": symbol})
    return _candles_to_df(ws_closed)


async def run_ws_loop(
    engine: Engine,
    redis_client: aioredis.Redis,
    config: dict,
    strategy_config: dict,
    on_candle: Optional[Callable[[str, pd.DataFrame], Awaitable[None]]] = None,
    symbol_override: Optional[str] = None,
) -> None:
    """
    Main WebSocket loop. Calls on_candle(symbol, df_with_features) exactly once
    per closed bar, after persisting it to DB + Redis.

    symbol_override: use this symbol instead of config["exchange"]["symbol"].
    Runs indefinitely. Caller should wrap in asyncio.run() + signal handling.
    """
    cfg = config["exchange"]
    data_cfg = config["data"]
    symbol: str = symbol_override or cfg["symbol"]
    timeframe: str = cfg["timeframe"]
    sandbox: bool = cfg.get("sandbox", True)
    cache_size: int = data_cfg["candle_cache_size"]

    exchange = _build_exchange(config, sandbox)
    logger.info(
        "WebSocket loop starting",
        extra={"symbol": symbol, "timeframe": timeframe, "sandbox": sandbox},
    )

    try:
        # Warm up from REST. Last REST row is the still-forming bar: keep it as
        # WS state, never persist it as closed.
        hist_df = await fetch_historical(exchange, symbol, timeframe, limit=cache_size + 1)
        forming: Candle | None = None
        if not hist_df.empty:
            last = hist_df.iloc[-1]
            forming = [
                float(last["open_time"].value // 1_000_000),
                float(last["open"]), float(last["high"]), float(last["low"]),
                float(last["close"]), float(last["volume"]),
            ]
            hist_df = hist_df.iloc[:-1]
        upsert_candles(engine, hist_df, symbol, timeframe)
        await _push_to_redis(redis_client, symbol, timeframe, hist_df, cache_size)
        df_cache = hist_df.tail(cache_size).reset_index(drop=True)
        logger.info("warmup complete", extra={"symbol": symbol, "rows": len(hist_df)})

        while True:
            try:
                updates = await exchange.watch_ohlcv(symbol, timeframe)
                if not updates:
                    continue
                await redis_client.set(f"live_price:{symbol}", str(float(updates[-1][4])))

                forming, ws_closed = advance_bar_state(forming, updates)
                if not ws_closed or forming is None:
                    continue

                df_new = await _closed_bars_df(exchange, symbol, timeframe, ws_closed, int(forming[0]))
                upsert_candles(engine, df_new, symbol, timeframe)
                df_cache = (
                    pd.concat([df_cache, df_new])
                    .drop_duplicates(subset="open_time", keep="last")
                    .sort_values("open_time")
                    .tail(cache_size)
                    .reset_index(drop=True)
                )
                await _push_to_redis(redis_client, symbol, timeframe, df_cache, cache_size)

                if on_candle is not None:
                    try:
                        features_df = compute_features(df_cache, strategy_config)
                        await on_candle(symbol, features_df)
                    except Exception as exc:
                        logger.error(
                            "on_candle callback error",
                            exc_info=exc,
                            extra={"symbol": symbol},
                        )

            except ccxtpro.NetworkError as exc:
                logger.error("network error, reconnecting in 5s", exc_info=exc)
                await asyncio.sleep(5)
            except ccxtpro.ExchangeError as exc:
                logger.error("exchange error", exc_info=exc)
                await asyncio.sleep(10)

    finally:
        await exchange.close()
        logger.info("exchange closed")


async def get_redis_candles(
    redis_client: aioredis.Redis,
    symbol: str,
    timeframe: str,
) -> pd.DataFrame:
    """
    Read candle cache from Redis. Returns empty DataFrame if not populated yet.
    """
    key = f"candles:{symbol}:{timeframe}"
    raw = await redis_client.get(key)
    if raw is None:
        return pd.DataFrame()
    records = json.loads(raw)
    df = pd.DataFrame(records)
    if not df.empty:
        df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    return df
