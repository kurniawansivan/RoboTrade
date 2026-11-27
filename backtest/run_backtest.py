"""
Backtest runner. Downloads (or loads cached) OHLCV, computes features, runs the
event-driven engine (backtest/engine.py) with the live strategy + risk code,
and prints in-sample / out-of-sample metrics against the gate.
Layer: backtest.

Run: python -m backtest.run_backtest [since] [until]
"""

import logging
import os
from typing import Optional

import ccxt
import pandas as pd
import yaml
from dotenv import load_dotenv

from backtest.engine import BacktestResult, Costs, simulate
from data.features import compute_features
from strategy.factory import make_strategy

load_dotenv(dotenv_path="config/.env")
logger = logging.getLogger(__name__)


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def fetch_historical_rest(
    symbol: str,
    timeframe: str,
    since_str: str,
    until_str: Optional[str] = None,
    sandbox: bool = False,
    cache_dir: str = "data/cache",
) -> pd.DataFrame:
    """
    Fetch full OHLCV history via ccxt REST (paginated).
    Caches result to parquet — subsequent calls load from disk instantly.
    since_str: ISO date string e.g. '2023-01-01'
    """
    import os as _os
    sym_safe = symbol.replace("/", "_").replace(":", "_")
    cache_file = f"{cache_dir}/{sym_safe}_{timeframe}_{since_str}_{until_str or 'now'}.parquet"

    if _os.path.exists(cache_file):
        logger.info("loading from cache", extra={"file": cache_file})
        df = pd.read_parquet(cache_file)
        logger.info("cache loaded", extra={"rows": len(df)})
        return df

    exchange = ccxt.bitget(
        {
            "apiKey": os.environ.get("BITGET_API_KEY", ""),
            "secret": os.environ.get("BITGET_API_SECRET", ""),
            "password": os.environ.get("BITGET_API_PASSPHRASE", ""),
            "timeout": 30000,
        }
    )
    exchange.set_sandbox_mode(sandbox)

    since_ms = exchange.parse8601(since_str + "T00:00:00Z")
    until_ms = exchange.parse8601(until_str + "T00:00:00Z") if until_str else None
    # Bitget returns max 200 candles per request — paginate by advancing since_ms
    limit = 200
    all_candles: list = []

    logger.info("fetching historical data", extra={"symbol": symbol, "since": since_str})
    retries = 0
    while True:
        try:
            batch = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=limit)
            retries = 0
        except (ccxt.RequestTimeout, ccxt.NetworkError) as exc:
            retries += 1
            if retries > 5:
                raise
            import time
            logger.warning("timeout, retry %d/5", retries, exc_info=exc)
            time.sleep(2 ** retries)
            continue

        if not batch:
            break
        all_candles.extend(batch)
        last_ts = batch[-1][0]
        if until_ms and last_ts >= until_ms:
            break
        since_ms = last_ts + 1
        if len(batch) < limit and (until_ms is None or last_ts >= until_ms):
            break

    df = pd.DataFrame(all_candles, columns=["ts", "open", "high", "low", "close", "volume"])
    df["open_time"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.drop(columns=["ts"]).drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)

    if until_ms:
        df = df[df["open_time"] < pd.Timestamp(until_ms, unit="ms", tz="UTC")]

    _os.makedirs(cache_dir, exist_ok=True)
    df.to_parquet(cache_file, index=False)
    logger.info("fetched and cached candles", extra={"rows": len(df), "file": cache_file})
    return df


def run_backtest(df_features: pd.DataFrame, config: dict) -> BacktestResult:
    """Simulate the configured live strategy on precomputed features."""
    strategy = make_strategy(config["strategy"].get("type", "rule_based"))
    return simulate(
        df_features,
        strategy,
        config,
        Costs.from_config(config),
        initial_equity=float(config["backtest"]["initial_equity"]),
        symbol=config["exchange"]["symbol"],
    )


def gate_passes(summary: dict, config: dict) -> bool:
    bt = config["backtest"]
    return (
        summary["n_trades"] > 0
        and summary["avg_r"] > float(bt["gate_min_avg_r"])
        and summary["max_drawdown_pct"] <= float(bt["gate_max_drawdown_pct"])
    )


def print_metrics(summary: dict, label: str = "") -> None:
    prefix = f"[{label}] " if label else ""
    print(f"\n{prefix}=== Backtest Results ===")
    print(f"  # Trades        : {summary['n_trades']}")
    print(f"  Win Rate        : {summary['win_rate_pct']}%")
    print(f"  Avg R / trade   : {summary['avg_r']:+.3f}  (after fees + slippage)")
    print(f"  Profit Factor   : {summary['profit_factor']}")
    print(f"  Total Return    : {summary['total_return_pct']}%")
    print(f"  Max Drawdown    : {summary['max_drawdown_pct']}%")
    print(f"  Sharpe (daily)  : {summary['sharpe']}")
    print(f"  Fees paid       : ${summary['fees_paid']}")
    print(f"  Avg R by year   : {summary['avg_r_by_year']}")


def split_features(df_features: pd.DataFrame, train_end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split AFTER computing features on the full history: indicators are
    backward-looking, so this avoids re-warming EMAs at the boundary without lookahead.
    """
    cutoff = pd.Timestamp(train_end, tz="UTC")
    ts = pd.to_datetime(df_features["open_time"], utc=True)
    return (
        df_features[ts < cutoff].reset_index(drop=True),
        df_features[ts >= cutoff].reset_index(drop=True),
    )


if __name__ == "__main__":
    import sys
    import warnings

    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    logging.getLogger("risk.manager").setLevel(logging.ERROR)  # per-trade approvals are noise here
    config = load_config()

    since = sys.argv[1] if len(sys.argv) > 1 else "2022-01-01"
    until = sys.argv[2] if len(sys.argv) > 2 else "2025-06-01"

    print(f"Loading {config['exchange']['symbol']} {config['exchange']['timeframe']} from {since} to {until}…")
    df_raw = fetch_historical_rest(
        symbol=config["exchange"]["symbol"],
        timeframe=config["exchange"]["timeframe"],
        since_str=since,
        until_str=until,
        sandbox=False,  # historical REST works on live endpoint
    )
    df_feat = compute_features(df_raw, config["strategy"])
    print(f"{len(df_feat)} usable bars after warmup. Strategy: {config['strategy']['type']}/{config['strategy'].get('mode')}")

    train_end = str(config["backtest"]["train_end"])
    df_is, df_oos = split_features(df_feat, train_end)
    print_metrics(run_backtest(df_is, config).summary(), f"IN-SAMPLE < {train_end}")
    oos = run_backtest(df_oos, config).summary()
    print_metrics(oos, f"OUT-OF-SAMPLE >= {train_end}")

    ok = gate_passes(oos, config)
    print(
        f"\n  Gate (OOS avg R > {config['backtest']['gate_min_avg_r']}, "
        f"MaxDD <= {config['backtest']['gate_max_drawdown_pct']}%): "
        f"{'PASS ✓ — eligible for testnet paper trading' if ok else 'FAIL ✗ — do not trade this config'}"
    )
    sys.exit(0 if ok else 1)
