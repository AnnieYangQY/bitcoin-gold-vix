"""Rolling correlation, OLS and a simple median split by VIX."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import (ASSET_COLORS, CRISIS_PERIODS, FIG_DIR, RISK_ASSETS,
                    ROLLING_WINDOW)
from plot_style import PALETTE


def _asset_col(asset: str) -> str:
    return f"{asset}_ret"


def rolling_correlation(returns: pd.DataFrame, asset: str,
                        window: int = ROLLING_WINDOW) -> pd.Series:
    return returns[_asset_col(asset)].rolling(window).corr(returns["VIX_chg"])


def regime_summary(returns: pd.DataFrame,
                   threshold: float | None = None) -> pd.DataFrame:
    vix = returns["VIX_level"]
    if threshold is None:
        threshold = float(vix.median())

    rows = []
    for asset in RISK_ASSETS:
        col = _asset_col(asset)
        for label, mask in (("Low-VIX", vix <= threshold),
                            ("High-VIX", vix > threshold)):
            asset_ret = returns.loc[mask, col]
            dvix = returns.loc[mask, "VIX_chg"]
            rows.append({
                "Asset": asset,
                "Regime": label,
                "VIX threshold": threshold,
                "N": int(mask.sum()),
                "Mean ret": asset_ret.mean(),
                "Std ret": asset_ret.std(ddof=1),
                "Corr(ret, dVIX)": asset_ret.corr(dvix),
            })
    return pd.DataFrame(rows)


def _plot_rolling(ax, returns: pd.DataFrame, asset: str,
                  window: int) -> dict:
    rho = rolling_correlation(returns, asset, window)
    ax.plot(rho.index, rho, color=ASSET_COLORS[asset], linewidth=1.0)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.axhline(rho.mean(), color=PALETTE["blue"], linestyle="--",
               linewidth=1.0, label=f"sample mean = {rho.mean():+.2f}")
    for start, end, _ in CRISIS_PERIODS:
        ax.axvspan(pd.to_datetime(start), pd.to_datetime(end),
                   color="grey", alpha=0.15)
    ax.set_title(f"{window}-day rolling corr: {asset} returns vs VIX changes")
    ax.set_xlabel("Date"); ax.set_ylabel("Pearson ρ")
    ax.set_ylim(-0.8, 0.8)
    ax.legend(frameon=False, loc="lower left")
    return {
        "rolling_mean": float(rho.mean()),
        "rolling_min": float(rho.min()),
        "rolling_max": float(rho.max()),
    }


def _plot_scatter(ax, returns: pd.DataFrame, asset: str) -> dict:
    x = returns["VIX_chg"].values
    y = returns[_asset_col(asset)].values
    slope, intercept, r, p_val, _ = stats.linregress(x, y)

    ax.scatter(x, y, s=6, alpha=0.3, color=ASSET_COLORS[asset])
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, intercept + slope * xs, color=PALETTE["blue"], linewidth=1.5,
            label=(f"OLS slope = {slope:.3f}\n"
                   f"Pearson r = {r:+.2f},  p = {max(p_val, 1e-16):.2e}"))
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.axvline(0, color="grey", linewidth=0.5)
    ax.set_xlabel("VIX daily log-change")
    ax.set_ylabel(f"{asset} daily log-return")
    ax.set_title(f"Joint daily moves: {asset} vs VIX")
    ax.legend(frameon=False, loc="best")
    return {"ols_slope": float(slope), "ols_intercept": float(intercept),
            "pearson_r": float(r), "p_value": float(p_val)}


def plot_corr_and_scatter(returns: pd.DataFrame,
                          window: int = ROLLING_WINDOW) -> dict:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    stats_out: dict[str, dict] = {}
    for col, asset in enumerate(RISK_ASSETS):
        stats_out[asset] = {}
        stats_out[asset].update(_plot_rolling(axes[0, col], returns, asset, window))
        stats_out[asset].update(_plot_scatter(axes[1, col], returns, asset))

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_corr_scatter.png")
    plt.close(fig)
    return stats_out
