"""Pick strategy implementation by config `strategy.type`. Shared by live and backtest."""

from strategy.base import Strategy


def make_strategy(strategy_type: str) -> Strategy:
    if strategy_type == "ml":
        from strategy.ml_strategy import MLStrategy

        return MLStrategy()
    from strategy.rule_based import RuleBasedStrategy

    return RuleBasedStrategy()
