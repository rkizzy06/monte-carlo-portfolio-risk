import numpy as np
import pandas as pd
import pytest

from mcrisk import data


def fake_download(tickers, **kwargs):
    """Mimics yfinance: alphabetical columns, and AAA did not trade on day 2."""
    dates = pd.date_range("2024-01-01", periods=3)
    close = pd.DataFrame({"AAA": [10.0, np.nan, 12.0], "BBB": [1.0, 2.0, 3.0]}, index=dates)
    return pd.concat({"Close": close}, axis=1)


def test_incomplete_dates_dropped_and_ticker_order_kept(monkeypatch, tmp_path):
    monkeypatch.setattr(data.yf, "download", fake_download)
    prices = data.load_prices(["BBB", "AAA"], data_dir=tmp_path)
    assert list(prices.columns) == ["BBB", "AAA"]
    assert prices["AAA"].tolist() == [10.0, 12.0]  # dropped, not forward-filled


def test_second_load_uses_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(data.yf, "download", fake_download)
    first = data.load_prices(["AAA", "BBB"], data_dir=tmp_path)
    monkeypatch.setattr(data.yf, "download", None)  # any download would now crash
    pd.testing.assert_frame_equal(first, data.load_prices(["AAA", "BBB"], data_dir=tmp_path))


def test_failed_ticker_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(data.yf, "download", fake_download)
    with pytest.raises(ValueError, match="ZZZ"):
        data.load_prices(["AAA", "ZZZ"], data_dir=tmp_path)


def test_log_returns():
    r = data.log_returns(pd.DataFrame({"A": [100.0, 110.0, 99.0]}))
    assert np.allclose(r["A"], [np.log(1.1), np.log(0.9)])
