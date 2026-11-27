"""
Walk-forward validation on the event-driven engine.
Train window: 12 months. Test window: 3 months. Step: 3 months.
Features are computed once on full history (backward-looking, no lookahead),
then each fold's windows are simulated independently from a fresh equity.
Layer: backtest. No execution imports.

Run: python -m backtest.walk_forward [since] [until]
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import yaml

from backtest.run_backtest import fetch_historical_rest, run_backtest
from data.features import compute_features

logger = logging.getLogger(__name__)


@dataclass
class WFOConfig:
    train_months: int = 12
    test_months: int = 3
    step_months: int = 3
    min_trades: int = 3


@dataclass
class FoldResult:
    fold: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_metrics: dict
    oos_metrics: dict


def _window(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    ts = pd.to_datetime(df["open_time"], utc=True)
    return df[(ts >= start) & (ts < end)].reset_index(drop=True)


def run_walk_forward(
    df_features: pd.DataFrame,
    config: dict,
    wfo: Optional[WFOConfig] = None,
    anchor: Optional[pd.Timestamp] = None,
) -> list[FoldResult]:
    """
    anchor: calendar start for the fold grid. Pass the same anchor for every
    symbol so folds line up across symbols (needed for pooling); defaults to
    this frame's first bar.
    """
    wfo = wfo or WFOConfig()
    ts = pd.to_datetime(df_features["open_time"], utc=True)
    start, end = (anchor if anchor is not None else ts.min()), ts.max()

    results: list[FoldResult] = []
    cursor = start
    while True:
        train_end = cursor + pd.DateOffset(months=wfo.train_months)
        test_end = train_end + pd.DateOffset(months=wfo.test_months)
        if test_end > end:
            break
        m_train = run_backtest(_window(df_features, cursor, train_end), config).summary()
        m_oos = run_backtest(_window(df_features, train_end, test_end), config).summary()
        if m_oos["n_trades"] < wfo.min_trades:
            logger.warning("skipping fold — too few OOS trades", extra={"test_start": str(train_end.date())})
        else:
            results.append(
                FoldResult(
                    len(results),
                    str(cursor.date()),
                    str(train_end.date()),
                    str(train_end.date()),
                    str(test_end.date()),
                    m_train,
                    m_oos,
                )
            )
        cursor += pd.DateOffset(months=wfo.step_months)
    return results


def wfo_gate(results: list[FoldResult], config: dict) -> bool:
    if not results:
        return False
    bt = config["backtest"]
    oos = [r.oos_metrics for r in results]
    mean_r = float(np.mean([m["avg_r"] for m in oos]))
    positive_folds = sum(m["avg_r"] > 0 for m in oos)
    worst_dd = max(m["max_drawdown_pct"] for m in oos)
    return (
        mean_r > float(bt["gate_min_avg_r"])
        and positive_folds >= len(oos) / 2
        and worst_dd <= float(bt["gate_max_drawdown_pct"])
    )


def print_wfo_report(results: list[FoldResult], config: dict) -> None:
    if not results:
        print("No valid folds completed.")
        return
    print("\n=== Walk-Forward Validation Report (OOS) ===")
    print(f"{'Fold':>4}  {'Test window':>24}  {'Trades':>6}  {'Win%':>6}  {'AvgR':>7}  {'PF':>5}  {'Ret%':>7}  {'MaxDD%':>7}")
    print("-" * 80)
    for r in results:
        m = r.oos_metrics
        print(
            f"{r.fold:>4}  {r.test_start} → {r.test_end}  {m['n_trades']:>6}  {m['win_rate_pct']:>6.1f}  "
            f"{m['avg_r']:>+7.3f}  {m['profit_factor']:>5.2f}  {m['total_return_pct']:>7.1f}  {m['max_drawdown_pct']:>7.1f}"
        )
    oos = [r.oos_metrics for r in results]
    print("-" * 80)
    print(
        f"  mean OOS avg R {np.mean([m['avg_r'] for m in oos]):+.3f} | "
        f"positive folds {sum(m['avg_r'] > 0 for m in oos)}/{len(oos)} | "
        f"worst DD {max(m['max_drawdown_pct'] for m in oos):.1f}%"
    )
    ok = wfo_gate(results, config)
    print(f"\n  Overall WFO: {'PASS ✓ — eligible for testnet paper trading' if ok else 'FAIL ✗ — do not trade this config'}")


if __name__ == "__main__":
    import sys
    import warnings

    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    logging.getLogger("risk.manager").setLevel(logging.ERROR)

    with open("config/config.yaml") as f:
        config = yaml.safe_load(f)

    since = sys.argv[1] if len(sys.argv) > 1 else "2022-01-01"
    until = sys.argv[2] if len(sys.argv) > 2 else "2025-06-01"
    df_raw = fetch_historical_rest(
        symbol=config["exchange"]["symbol"],
        timeframe=config["exchange"]["timeframe"],
        since_str=since,
        until_str=until,
        sandbox=False,
    )
    results = run_walk_forward(compute_features(df_raw, config["strategy"]), config)
    print_wfo_report(results, config)
    sys.exit(0 if wfo_gate(results, config) else 1)
