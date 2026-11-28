"""Paths, tickers and constants used across the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"

for _d in (DATA_DIR, FIG_DIR):
    _d.mkdir(exist_ok=True)

START_DATE = "2016-04-15"
END_DATE = "2026-04-15"

TICKERS = {
    "VIX": "^VIX",
    "GLD": "GLD",
    "BTC": "BTC-USD",
}

RISK_ASSETS = ("GLD", "BTC")

ASSET_COLORS = {
    "GLD": "#C9A227",
    "BTC": "#F7931A",
}

ASSET_LABELS = {
    "GLD": "SPDR Gold Shares (GLD)",
    "BTC": "Bitcoin (BTC-USD)",
}

# crisis windows we shade on the time-series plots
CRISIS_PERIODS = [
    ("2020-02-15", "2020-05-31", "COVID-19 crash"),
    ("2022-02-24", "2022-12-31", "Russia–Ukraine / inflation shock"),
    ("2023-03-08", "2023-05-15", "SVB / regional banking stress"),
]

ROLLING_WINDOW = 60
RANDOM_SEED = 42
TRADING_DAYS_PER_YEAR = 252
