"""
Historical OHLCV from Binance's public USDT-M futures archive (data.binance.vision).
Layer: backtest. Research-only data source for when the Bitget API is unreachable;
Binance and Bitget perp prices track closely, but fills/fees are modelled as Bitget.

Monthly ZIPs are cached under data/cache/binance/ (gitignored).
"""

import io
import logging
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_BASE_URL = "https://data.binance.vision/data/futures/um/monthly/klines"
_COLS = ["open_time", "open", "high", "low", "close", "volume"]


def binance_symbol(ccxt_symbol: str) -> str:
    """'ETH/USDT:USDT' -> 'ETHUSDT'."""
    return ccxt_symbol.split(":")[0].replace("/", "")


def _month_zip(sym: str, timeframe: str, month: str, cache_dir: Path) -> bytes | None:
    path = cache_dir / sym / f"{sym}-{timeframe}-{month}.zip"
    if path.exists():
        return path.read_bytes()
    url = f"{_BASE_URL}/{sym}/{timeframe}/{sym}-{timeframe}-{month}.zip"
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            data: bytes = resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            logger.warning("no archive for month (symbol not listed yet?)", extra={"url": url})
            return None
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def _parse_zip(data: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        raw = zf.read(zf.namelist()[0])
    first = raw.split(b"\n", 1)[0]
    df = pd.read_csv(io.BytesIO(raw), header=0 if first[:1].isalpha() else None, usecols=range(6))
    df.columns = _COLS
    df["open_time"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    return df.astype({c: float for c in _COLS[1:]})


def load_klines(
    ccxt_symbol: str,
    timeframe: str,
    since: str,
    until: str,
    cache_dir: str = "data/cache/binance",
) -> pd.DataFrame:
    """OHLCV in [since, until), sorted ascending, same columns as fetch_historical_rest()."""
    sym = binance_symbol(ccxt_symbol)
    root = Path(cache_dir)
    months = pd.period_range(pd.Timestamp(since), pd.Timestamp(until) - pd.Timedelta("1ns"), freq="M")
    frames = []
    for m in months:
        data = _month_zip(sym, timeframe, str(m), root)
        if data is not None:
            frames.append(_parse_zip(data))
    if not frames:
        raise ValueError(f"no Binance archive data for {sym} {timeframe} {since}..{until}")
    df = pd.concat(frames).drop_duplicates("open_time").sort_values("open_time")
    lo, hi = pd.Timestamp(since, tz="UTC"), pd.Timestamp(until, tz="UTC")
    df = df[(df["open_time"] >= lo) & (df["open_time"] < hi)].reset_index(drop=True)
    logger.info("binance archive loaded", extra={"symbol": sym, "rows": len(df)})
    return df
