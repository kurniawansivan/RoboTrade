import math

from execution.order_manager import order_amount


class _FakeExchange:
    def __init__(self, contract_size: float, step: float, min_amount: float) -> None:
        self._m = {"contractSize": contract_size, "limits": {"amount": {"min": min_amount}}}
        self._step = step

    def market(self, symbol: str) -> dict:
        return self._m

    def amount_to_precision(self, symbol: str, amount: float) -> str:
        return str(math.floor(amount / self._step + 1e-9) * self._step)


def test_truncates_to_step_never_rounds_up() -> None:
    ex = _FakeExchange(contract_size=1, step=1, min_amount=1)  # XRP-like: whole coins
    assert order_amount(ex, "XRP/USDT:USDT", 87.9) == 87


def test_converts_base_qty_to_contracts() -> None:
    ex = _FakeExchange(contract_size=10, step=1, min_amount=1)
    assert order_amount(ex, "X", 55.0) == 5


def test_below_minimum_returns_none() -> None:
    ex = _FakeExchange(contract_size=1, step=0.001, min_amount=0.001)
    assert order_amount(ex, "BTC/USDT:USDT", 0.0004) is None
