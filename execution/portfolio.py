"""
Portfolio tracker. Syncs open positions + PnL from exchange → Redis.
Layer: execution. Depends on ccxt exchange + Redis client.
No strategy/risk imports.
"""

import json
import logging
import time
from typing import Optional

import redis.asyncio as aioredis

logger = logging.getLogger(__name__)

_POSITIONS_KEY = "positions:{symbol}"
_BALANCE_KEY = "balance"  # available margin (free to open new positions)
_EQUITY_KEY = "balance:equity"  # account equity: wallet + margin in use + uPnL
# Equity-based day start. New key name so a stale available-based value is ignored.
_DAY_START_KEY = "balance:day_start_equity"
_DAILY_PNL_KEY = "pnl:daily"


async def sync_balance(
    exchange,
    redis_client: aioredis.Redis,
    symbol: str,
) -> float:
    """
    Fetch USDT futures balance, store equity + available margin in Redis.
    Returns equity in USD.

    Equity (ccxt `total` = Bitget accountEquity) does not drop when margin is
    locked by an open position, so it is the right base for the drawdown gate
    and risk sizing. Available (ccxt `free` = maxTransferOut) is only for the
    margin check.
    """
    try:
        balance_data = await exchange.fetch_balance({"type": "swap", "productType": "USDT-FUTURES"})
        usdt = balance_data.get("USDT", {}) or {}
        available = float(usdt.get("free") or 0.0)
        equity = float(usdt.get("total") or 0.0)
        if equity <= 0 < available:
            logger.error("equity missing from balance response — falling back to available")
            equity = available
        await redis_client.set(_EQUITY_KEY, str(equity))
        await redis_client.set(_BALANCE_KEY, str(available))
        logger.debug("balance synced", extra={"equity": equity, "available": available})
        return equity
    except Exception as exc:
        logger.error("balance sync failed", exc_info=exc)
        return 0.0


async def get_balance(redis_client: aioredis.Redis) -> float:
    """Available margin (USD) from Redis cache."""
    raw = await redis_client.get(_BALANCE_KEY)
    return float(raw) if raw else 0.0


async def get_equity(redis_client: aioredis.Redis) -> float:
    """Account equity (USD) from Redis cache."""
    raw = await redis_client.get(_EQUITY_KEY)
    return float(raw) if raw else 0.0


def _seconds_to_utc_midnight() -> int:
    import datetime

    now = datetime.datetime.now(datetime.timezone.utc)
    midnight = (now + datetime.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(int((midnight - now).total_seconds()), 1)


async def claim_once_today(redis_client: aioredis.Redis, name: str) -> bool:
    """True the first time `name` is claimed in the current UTC day, else False."""
    return bool(await redis_client.set(f"once_today:{name}", "1", nx=True, ex=_seconds_to_utc_midnight()))


async def init_day_start_balance(redis_client: aioredis.Redis) -> None:
    """
    Set day-start equity at UTC midnight (or first run of the day).
    Only sets if not already set today.
    """
    existing = await redis_client.get(_DAY_START_KEY)
    if existing is None:
        equity = await get_equity(redis_client)
        if equity > 0:
            ttl_secs = _seconds_to_utc_midnight()
            await redis_client.set(_DAY_START_KEY, str(equity), ex=ttl_secs)
            logger.info("day-start equity set", extra={"equity": equity, "ttl_secs": ttl_secs})


async def get_day_start_balance(redis_client: aioredis.Redis) -> float:
    raw = await redis_client.get(_DAY_START_KEY)
    return float(raw) if raw else 0.0


async def sync_positions(
    exchange,
    redis_client: aioredis.Redis,
    symbol: str,
) -> list[dict]:
    """
    Fetch open positions for symbol from exchange, store in Redis.
    Returns list of position dicts.
    """
    try:
        positions = await exchange.fetch_positions([symbol], params={"productType": "USDT-FUTURES"})
        open_pos = [p for p in positions if float(p.get("contracts", 0) or 0) != 0]

        key = _POSITIONS_KEY.format(symbol=symbol.replace("/", "_"))
        await redis_client.set(key, json.dumps(open_pos, default=str))

        if open_pos:
            logger.info(
                "positions synced",
                extra={"symbol": symbol, "count": len(open_pos)},
            )
        return open_pos
    except Exception as exc:
        logger.error("position sync failed", exc_info=exc, extra={"symbol": symbol})
        return []


async def get_positions(redis_client: aioredis.Redis, symbol: str) -> list[dict]:
    key = _POSITIONS_KEY.format(symbol=symbol.replace("/", "_"))
    raw = await redis_client.get(key)
    return json.loads(raw) if raw else []


async def has_open_position(redis_client: aioredis.Redis, symbol: str) -> bool:
    positions = await get_positions(redis_client, symbol)
    return len(positions) > 0


async def get_all_positions(redis_client: aioredis.Redis, symbols: list[str]) -> list[dict]:
    """Return all open positions across multiple symbols."""
    all_pos = []
    for sym in symbols:
        all_pos.extend(await get_positions(redis_client, sym))
    return all_pos


async def run_position_monitor(
    exchange,
    redis_client: aioredis.Redis,
    symbol: str,
    poll_interval_secs: float = 5.0,
) -> None:
    """
    Background loop: sync balance + positions every `poll_interval_secs`.
    Runs indefinitely — caller should cancel task on shutdown.
    """
    logger.info("position monitor started", extra={"symbol": symbol, "interval": poll_interval_secs})
    while True:
        try:
            await sync_balance(exchange, redis_client, symbol)
            await init_day_start_balance(redis_client)
            await sync_positions(exchange, redis_client, symbol)
        except Exception as exc:
            logger.error("position monitor error", exc_info=exc)
        import asyncio
        await asyncio.sleep(poll_interval_secs)
