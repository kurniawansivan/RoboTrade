"""
Run the live strategy through the backtest engine on several symbols and print
a comparison table: win rate, breakeven win rate, avg R, PF, drawdown, IS vs OOS,
walk-forward folds, and gate verdict.
Layer: backtest.

Run: python -m backtest.scan_symbols [since] [until] [SYM ...]
     (symbols default to config exchange.symbols; data from Binance archive)
"""

import logging
import sys
import warnings

import pandas as pd

from backtest.binance_archive import load_klines
from backtest.run_backtest import gate_passes, load_config, run_backtest, split_features
from backtest.walk_forward import run_walk_forward, wfo_gate
from data.features import compute_features

logger = logging.getLogger(__name__)


def breakeven_win_rate(trades: pd.DataFrame) -> float:
    """Win rate needed to break even given this run's average win and loss size (in R)."""
    wins = trades["r_multiple"][trades["r_multiple"] > 0]
    losses = -trades["r_multiple"][trades["r_multiple"] <= 0]
    if wins.empty or losses.empty:
        return float("nan")
    return float(losses.mean() / (wins.mean() + losses.mean()) * 100)


def scan_symbol(symbol: str, config: dict, since: str, until: str) -> dict:
    raw = load_klines(symbol, config["exchange"]["timeframe"], since, until)
    feat = compute_features(raw, config["strategy"])
    df_is, df_oos = split_features(feat, str(config["backtest"]["train_end"]))
    r_is, r_oos = run_backtest(df_is, config), run_backtest(df_oos, config)
    s_is, s_oos = r_is.summary(), r_oos.summary()
    folds = run_walk_forward(feat, config)
    return {
        "symbol": symbol.split("/")[0],
        "trades": s_is["n_trades"] + s_oos["n_trades"],
        "win%_IS": s_is["win_rate_pct"],
        "win%_OOS": s_oos["win_rate_pct"],
        "need%_OOS": round(breakeven_win_rate(r_oos.trades), 1),
        "avgR_IS": s_is["avg_r"],
        "avgR_OOS": s_oos["avg_r"],
        "PF_OOS": s_oos["profit_factor"],
        "ret%_OOS": s_oos["total_return_pct"],
        "DD%_OOS": s_oos["max_drawdown_pct"],
        "WF+": f"{sum(f.oos_metrics['avg_r'] > 0 for f in folds)}/{len(folds)}",
        "gate": "PASS" if gate_passes(s_oos, config) and wfo_gate(folds, config) else "FAIL",
    }


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    logging.getLogger("risk.manager").setLevel(logging.ERROR)
    config = load_config()

    since = sys.argv[1] if len(sys.argv) > 1 else "2022-01-01"
    until = sys.argv[2] if len(sys.argv) > 2 else "2025-06-01"
    symbols = [s if ":" in s else f"{s}/USDT:USDT" for s in sys.argv[3:]] or config["exchange"]["symbols"]

    print(
        f"{config['strategy']['type']}/{config['strategy'].get('mode')} {config['exchange']['timeframe']} "
        f"{since}..{until}, OOS from {config['backtest']['train_end']}, "
        f"fees {config['backtest']['entry_fee']}/{config['backtest']['exit_fee']} slip {config['backtest']['slippage']}"
    )
    rows = []
    for sym in symbols:
        print(f"  running {sym}…", flush=True)
        try:
            rows.append(scan_symbol(sym, config, since, until))
        except (ValueError, OSError) as exc:
            logger.error("scan failed for %s: %s", sym, exc)
    if rows:
        print()
        print(pd.DataFrame(rows).to_string(index=False))
        print("\nneed% = win rate required to break even given average win/loss size after costs.")
