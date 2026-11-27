import io
import zipfile

from backtest.binance_archive import _parse_zip, binance_symbol

ROW = b"1640995200000,46216.9,46271.1,46190.0,46250.0,123.4,1640995499999,0,0,0,0,0\n"


def _zip(payload: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("x.csv", payload)
    return buf.getvalue()


def test_symbol_mapping() -> None:
    assert binance_symbol("ETH/USDT:USDT") == "ETHUSDT"


def test_parse_without_header() -> None:
    df = _parse_zip(_zip(ROW))
    assert list(df.columns) == ["open_time", "open", "high", "low", "close", "volume"]
    assert str(df.open_time[0]) == "2022-01-01 00:00:00+00:00" and df.close[0] == 46250.0


def test_parse_with_header() -> None:
    header = b"open_time,open,high,low,close,volume,close_time,qv,count,tbv,tbqv,ignore\n"
    df = _parse_zip(_zip(header + ROW))
    assert len(df) == 1 and df.volume[0] == 123.4
