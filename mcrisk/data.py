"""Download, cache and clean prices."""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


def load_prices(tickers, start="2000-01-01", data_dir="data", refresh=False):
    """Adjusted closes, one column per ticker, only dates where every asset traded."""
    path = Path(data_dir) / f"prices_{'-'.join(tickers)}_{start}.csv"
    if refresh or not path.exists():
        # auto_adjust=True: closes are adjusted for splits and dividends (total return).
        # `end` is exclusive, so today's possibly unfinished bar is never included.
        raw = yf.download(tickers, start=start, end=date.today().isoformat(),
                          auto_adjust=True, progress=False)["Close"]
        # yfinance sorts columns alphabetically; put them back in the order of the weights.
        prices = raw.reindex(columns=tickers)
        failed = [t for t in tickers if prices[t].isna().all()]
        if failed:
            raise ValueError(f"No data downloaded for {failed}")
        path.parent.mkdir(parents=True, exist_ok=True)
        prices.dropna().to_csv(path)  # drop incomplete dates; never forward-fill

    # Always read from the file, so the first run and later runs use identical numbers.
    return pd.read_csv(path, index_col=0, parse_dates=True)


def log_returns(prices):
    """r_t = ln(P_t / P_{t-1})"""
    return np.log(prices / prices.shift(1)).dropna()
