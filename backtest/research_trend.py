"""
Pre-registered research: higher-timeframe Donchian breakout + trailing exits.
Layer: backtest. Does not touch config.yaml or the live bot — variant configs
are built in memory on top of the live config (same risk, fees, slippage).

Variants (fixed before any run, all reported):
  timeframe ∈ {4h, 1h} × exit ∈ {chandelier 3×ATR, donchian 10-bar, fixed 2R control}

Pooled pass rule (all must hold):
  - pooled OOS avg R (all coins' OOS trades) > backtest.gate_min_avg_r
  - ≥ 5 of 8 coins with OOS avg R > 0
  - pooled walk-forward: mean fold avg R > 0 and ≥ half of folds positive
  - median coin OOS max drawdown ≤ backtest.gate_max_drawdown_pct

Run: python -m backtest.research_trend [since] [until] [--robustness]
"""

import copy
import logging
import sys
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtest.binance_archive import load_klines
from backtest.run_backtest import load_config, run_backtest, split_features
from backtest.scan_symbols import breakeven_win_rate
from backtest.walk_forward import WFOConfig, run_walk_forward
from data.features import compute_features

logger = logging.getLogger(__name__)

COINS = ["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "LINK", "AVAX"]
MIN_POSITIVE_COINS = 5

DONCHIAN_ENTRY = 20
EXITS: dict[str, dict] = {
    "chandelier3": {"trailing": {"type": "chandelier", "atr_mult": 3.0}},
    "donchian10": {"trailing": {"type": "donchian", "lookback": 10}},
    "fixed2R": {"trailing": {"type": "none"}},
}
TIMEFRAMES = ["4h", "1h"]


@dataclass
class CoinRun:
    coin: str
    is_trades: pd.DataFrame
    oos_trades: pd.DataFrame
    oos_summary: dict
    folds: list  # list[FoldResult]


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    out = (
        df.set_index("open_time")
        .resample(rule, label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
        .reset_index()
    )
    return out


def variant_config(
    base: dict,
    timeframe: str,
    exit_name: str,
    lookback: int = DONCHIAN_ENTRY,
    risk_overrides: dict | None = None,
    backtest_overrides: dict | None = None,
) -> dict:
    cfg = copy.deepcopy(base)
    cfg["exchange"]["timeframe"] = timeframe
    cfg["strategy"]["type"] = "trend_breakout"
    cfg["strategy"]["donchian_lookback"] = lookback
    cfg["risk"].update(copy.deepcopy(EXITS[exit_name]))
    cfg["risk"].update(risk_overrides or {})
    cfg["backtest"].update(backtest_overrides or {})
    return cfg


def robustness(base: dict, raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Neighbourhood check of the passing variant (4h, donchian 20, chandelier 3).
    Pre-declared criterion: every neighbour keeps pooled OOS avg R > 0.
    Plus cost / bracket checks: maker entry fee, 10R take-profit cap.
    """
    feats = {c: compute_features(resample_ohlcv(df, "4h"), base["strategy"]) for c, df in raw.items()}
    runs: list[tuple[str, dict]] = []
    for lb in (15, 20, 25):
        for mult in (2.5, 3.0, 3.5):
            trailing = {"trailing": {"type": "chandelier", "atr_mult": mult}}
            runs.append((f"donch{lb} chand{mult}", variant_config(base, "4h", "chandelier3", lb, trailing)))
    runs.append(("donch20 chand3 + 10R TP cap", variant_config(
        base, "4h", "chandelier3", risk_overrides={"trailing": {"type": "chandelier", "atr_mult": 3.0, "tp_cap_r": 10.0}})))
    runs.append(("donch20 chand3 maker entry", variant_config(
        base, "4h", "chandelier3", backtest_overrides={"entry_fee": 0.0002, "slippage": 0.0001})))
    rows = []
    for name, cfg in runs:
        print(f"  running {name}…", flush=True)
        rows.append(pooled_report(name, [run_coin(c, feats[c], cfg) for c in COINS], cfg))
    return pd.DataFrame(rows)


# Common fold grid for all coins (3-month steps from here). Coins listed later just
# have empty early folds, which are skipped.
WF_ANCHOR = pd.Timestamp("2020-01-01", tz="UTC")


def run_coin(coin: str, feat: pd.DataFrame, cfg: dict) -> CoinRun:
    df_is, df_oos = split_features(feat, str(cfg["backtest"]["train_end"]))
    r_is, r_oos = run_backtest(df_is, cfg), run_backtest(df_oos, cfg)
    folds = run_walk_forward(feat, cfg, WFOConfig(min_trades=1), anchor=WF_ANCHOR)
    return CoinRun(coin, r_is.trades, r_oos.trades, r_oos.summary(), folds)


def _avg_r_by_year(trades: pd.DataFrame) -> dict[int, str]:
    """Pooled avg R and trade count per calendar year of entry, e.g. {2022: '+0.12 (210)'}."""
    if trades.empty:
        return {}
    g = trades.groupby(trades["entry_time"].dt.year)["r_multiple"]
    return {int(y): f"{m:+.3f} ({n})" for y, m, n in zip(g.mean().index, g.mean(), g.size())}


def pooled_report(name: str, runs: list[CoinRun], cfg: dict) -> dict:
    oos = pd.concat([r.oos_trades for r in runs], ignore_index=True)
    is_ = pd.concat([r.is_trades for r in runs], ignore_index=True)
    coin_r = {r.coin: r.oos_summary["avg_r"] for r in runs}
    positive_coins = sum(v > 0 for v in coin_r.values())

    fold_n: dict[str, int] = {}
    fold_sum: dict[str, float] = {}
    for r in runs:
        for f in r.folds:
            n = f.oos_metrics["n_trades"]
            fold_n[f.test_start] = fold_n.get(f.test_start, 0) + n
            fold_sum[f.test_start] = fold_sum.get(f.test_start, 0.0) + f.oos_metrics["avg_r"] * n
    fold_r = [fold_sum[k] / fold_n[k] for k in sorted(fold_n) if fold_n[k] > 0]
    wf_mean = float(np.mean(fold_r)) if fold_r else float("nan")
    wf_pos = sum(x > 0 for x in fold_r)
    median_dd = float(np.median([r.oos_summary["max_drawdown_pct"] for r in runs]))

    bt = cfg["backtest"]
    pooled_r = float(oos["r_multiple"].mean()) if len(oos) else float("nan")
    passed = (
        pooled_r > float(bt["gate_min_avg_r"])
        and positive_coins >= MIN_POSITIVE_COINS
        and wf_mean > 0
        and wf_pos >= len(fold_r) / 2
        and median_dd <= float(bt["gate_max_drawdown_pct"])
    )
    side_r = oos.groupby("side")["r_multiple"].mean() if len(oos) else pd.Series(dtype=float)
    hold = (oos["exit_time"] - oos["entry_time"]).median() if len(oos) else pd.NaT
    return {
        "variant": name,
        "trades_OOS": len(oos),
        "win%_OOS": round(float((oos["r_multiple"] > 0).mean() * 100), 1) if len(oos) else 0.0,
        "need%": round(breakeven_win_rate(oos), 1) if len(oos) else float("nan"),
        "avgR_IS": round(float(is_["r_multiple"].mean()), 3) if len(is_) else float("nan"),
        "avgR_OOS": round(pooled_r, 3),
        "long_R": round(float(side_r.get("long", float("nan"))), 3),
        "short_R": round(float(side_r.get("short", float("nan"))), 3),
        "best_R": round(float(oos["r_multiple"].max()), 1) if len(oos) else float("nan"),
        "coins+": f"{positive_coins}/{len(runs)}",
        "WF+": f"{wf_pos}/{len(fold_r)}",
        "WF_meanR": round(wf_mean, 3),
        "medDD%": round(median_dd, 1),
        "hold": str(hold).split(".")[0] if pd.notna(hold) else "-",
        "gate": "PASS" if passed else "FAIL",
        "_coin_r": coin_r,
        "_year_r": _avg_r_by_year(pd.concat([is_, oos], ignore_index=True)),
    }


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    logging.getLogger("risk.manager").setLevel(logging.ERROR)
    logging.getLogger("backtest.walk_forward").setLevel(logging.ERROR)
    base = load_config()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    since = args[0] if args else "2022-01-01"
    until = args[1] if len(args) > 1 else "2025-06-01"

    raw = {c: load_klines(f"{c}/USDT:USDT", "5m", since, until) for c in COINS}
    pd.set_option("display.width", 250)
    if "--robustness" in sys.argv:
        table = robustness(base, raw)
        print(table.drop(columns=["_coin_r", "_year_r"]).to_string(index=False))
        print("\n=== Pooled avg R per entry year (trades) ===")
        print(pd.DataFrame({r["variant"]: r["_year_r"] for r in table.to_dict("records")}).T.to_string())
        neigh = table.iloc[:9]
        ok = bool((neigh["avgR_OOS"] > 0).all())
        print(f"\nRobust (all 9 neighbours pooled OOS avg R > 0): {'YES' if ok else 'NO'}")
        sys.exit(0 if ok else 1)
    rows = []
    for tf in TIMEFRAMES:
        feats = {c: compute_features(resample_ohlcv(df, tf), base["strategy"]) for c, df in raw.items()}
        for exit_name in EXITS:
            cfg = variant_config(base, tf, exit_name)
            name = f"{tf} donch{DONCHIAN_ENTRY} {exit_name}"
            print(f"  running {name}…", flush=True)
            rows.append(pooled_report(name, [run_coin(c, feats[c], cfg) for c in COINS], cfg))

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("\n=== Pooled results, 8 coins, OOS from", base["backtest"]["train_end"], "===")
    print(table.drop(columns=["_coin_r", "_year_r"]).to_string(index=False))
    print("\n=== Pooled avg R per entry year (trades) — IS + OOS ===")
    print(pd.DataFrame({r["variant"]: r["_year_r"] for r in rows}).T.to_string())
    print("\n=== OOS avg R per coin ===")
    print(pd.DataFrame({r["variant"]: r["_coin_r"] for r in rows}).T.round(3).to_string())
    print("\nneed% = break-even win rate given avg win/loss size. hold = median holding time.")
