"""Summary stats and distribution plots for the three daily series."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import ASSET_COLORS, CRISIS_PERIODS, FIG_DIR
from plot_style import PALETTE


SERIES_SPEC = [
    ("GLD_ret", "GLD log-return", ASSET_COLORS["GLD"]),
    ("BTC_ret", "BTC log-return", ASSET_COLORS["BTC"]),
    ("VIX_chg", "VIX log-change", PALETTE["vix"]),
]


def summary_table(returns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, label, _color in SERIES_SPEC:
        x = returns[col].dropna().values
        jb_stat, jb_p = stats.jarque_bera(x)
        rows.append({
            "Series": label,
            "N": len(x),
            "Mean": x.mean(),
            "Std": x.std(ddof=1),
            "Skew": stats.skew(x),
            "ExKurt": stats.kurtosis(x),
            "Min": x.min(),
            "Max": x.max(),
            "JB stat": jb_stat,
            "JB p-value": jb_p,
        })
    return pd.DataFrame(rows)


def _shade_crises(ax) -> None:
    for start, end, _label in CRISIS_PERIODS:
        ax.axvspan(pd.to_datetime(start), pd.to_datetime(end),
                   color="grey", alpha=0.15)


def plot_levels(prices: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 8.5), sharex=True)

    axes[0].plot(prices.index, prices["GLD"], color=ASSET_COLORS["GLD"],
                 linewidth=1.2)
    axes[0].set_ylabel("GLD price (USD)")
    axes[0].set_title("SPDR Gold Shares — daily close")

    axes[1].plot(prices.index, prices["BTC"], color=ASSET_COLORS["BTC"],
                 linewidth=1.0)
    axes[1].set_ylabel("BTC price (USD)")
    axes[1].set_yscale("log")
    axes[1].set_title("Bitcoin — daily close (log scale)")

    axes[2].plot(prices.index, prices["VIX"], color=PALETTE["vix"],
                 linewidth=0.9)
    axes[2].set_ylabel("VIX level")
    axes[2].set_xlabel("Date")
    axes[2].set_title("CBOE Volatility Index (VIX)")

    for ax in axes:
        _shade_crises(ax)

    fig.suptitle("Prices and the fear gauge, 2016–2026  (shaded: risk-off episodes)",
                 fontsize=12, y=1.00)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_levels.png")
    plt.close(fig)


def plot_distributions(returns: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(10, 10))

    for row, (col, label, color) in enumerate(SERIES_SPEC):
        x = returns[col].dropna().values

        ax = axes[row, 0]
        ax.hist(x, bins=80, density=True, color=color, alpha=0.75,
                edgecolor="white")
        xs = np.linspace(x.min(), x.max(), 400)
        ax.plot(xs, stats.norm.pdf(xs, x.mean(), x.std(ddof=1)),
                color=PALETTE["blue"], linewidth=1.3, label="Normal fit")
        ax.set_title(f"{label} — histogram")
        ax.set_xlabel(label); ax.set_ylabel("density")
        ax.legend(frameon=False)

        ax = axes[row, 1]
        stats.probplot(x, dist="norm", plot=ax)
        ax.get_lines()[0].set_markersize(3)
        ax.get_lines()[0].set_color(color)
        ax.get_lines()[1].set_color(PALETTE["blue"])
        ax.set_title(f"{label} — QQ-plot vs Normal")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_distributions.png")
    plt.close(fig)
