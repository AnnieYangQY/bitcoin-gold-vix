"""Download VIX / GLD / BTC from Yahoo and align on NYSE trading days."""
from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

from config import DATA_DIR, END_DATE, START_DATE, TICKERS

PRICE_PATH = DATA_DIR / "prices.csv"
RETURN_PATH = DATA_DIR / "returns.csv"


def _download(ticker: str) -> pd.DataFrame:
    df = yf.download(
        ticker,
        start=START_DATE,
        end=END_DATE,
        progress=False,
        auto_adjust=False,
    )
    if df.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def fetch_prices(force: bool = False) -> pd.DataFrame:
    if PRICE_PATH.exists() and not force:
        return pd.read_csv(PRICE_PATH, index_col=0, parse_dates=True)

    series: dict[str, pd.Series] = {}
    for name, ticker in TICKERS.items():
        df = _download(ticker)
        # GLD has dividends, so we use Adj Close; VIX/BTC have no real adjustment.
        col = "Adj Close" if (name == "GLD" and "Adj Close" in df.columns) else "Close"
        series[name] = df[col]

    # use GLD (NYSE) dates as the spine, then forward-fill BTC onto it
    gld_index = series["GLD"].dropna().index
    aligned: dict[str, pd.Series] = {}
    for name, s in series.items():
        aligned[name] = s.reindex(gld_index).ffill()

    prices = pd.concat(aligned, axis=1).dropna()
    prices.index.name = "Date"
    prices = prices[["VIX", "GLD", "BTC"]]
    prices.to_csv(PRICE_PATH)
    return prices


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=prices.index)
    out["GLD_ret"] = np.log(prices["GLD"]).diff()
    out["BTC_ret"] = np.log(prices["BTC"]).diff()
    out["VIX_chg"] = np.log(prices["VIX"]).diff()
    out["VIX_level"] = prices["VIX"]
    out = out.dropna()
    out.to_csv(RETURN_PATH)
    return out
