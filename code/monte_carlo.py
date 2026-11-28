"""GBM Monte Carlo for GLD and BTC, plus 21-day VaR by VIX regime."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (ASSET_COLORS, FIG_DIR, RANDOM_SEED, RISK_ASSETS,
                    TRADING_DAYS_PER_YEAR)
from plot_style import PALETTE


def estimate_gbm_params(returns: pd.Series) -> dict:
    # under GBM: log-return ~ N(mu_d - 0.5*sigma_d^2, sigma_d^2)
    r = returns.dropna().values
    sigma_d = float(np.std(r, ddof=1))
    mu_d = float(np.mean(r) + 0.5 * sigma_d ** 2)
    return {
        "mu_d": mu_d,
        "sigma_d": sigma_d,
        "mu_ann": mu_d * TRADING_DAYS_PER_YEAR,
        "sigma_ann": sigma_d * np.sqrt(TRADING_DAYS_PER_YEAR),
    }


def estimate_gbm_params_all(returns: pd.DataFrame) -> dict:
    return {a: estimate_gbm_params(returns[f"{a}_ret"]) for a in RISK_ASSETS}


def simulate_gbm(s0: float, mu_d: float, sigma_d: float,
                 horizon: int, n_paths: int,
                 seed: int = RANDOM_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal((horizon, n_paths))
    increments = (mu_d - 0.5 * sigma_d ** 2) + sigma_d * eps
    log_price = np.log(s0) + np.cumsum(increments, axis=0)
    paths = np.vstack([np.full((1, n_paths), s0), np.exp(log_price)])
    return paths


def _fan_chart(ax, paths: np.ndarray, s0: float, asset: str,
               gbm: dict) -> None:
    qs = np.quantile(paths, [0.05, 0.25, 0.5, 0.75, 0.95], axis=1)
    days = np.arange(paths.shape[0])
    color = ASSET_COLORS[asset]

    ax.fill_between(days, qs[0], qs[4], color=color, alpha=0.2,
                    label="5–95% band")
    ax.fill_between(days, qs[1], qs[3], color=color, alpha=0.4,
                    label="25–75% band")
    ax.plot(days, qs[2], color=PALETTE["blue"], linewidth=1.3,
            label="median")

    for j in range(min(20, paths.shape[1])):
        ax.plot(days, paths[:, j], color="grey", alpha=0.12, linewidth=0.5)

    ax.axhline(s0, color="black", linewidth=0.6, linestyle=":")
    ax.set_title(
        f"{asset} — GBM fan chart  "
        f"(μ={gbm['mu_ann']:+.1%}, σ={gbm['sigma_ann']:.1%}, {paths.shape[1]:,} paths)"
    )
    ax.set_xlabel("trading days ahead")
    ax.set_ylabel(f"{asset} price (USD)")
    if asset == "BTC":
        ax.set_yscale("log")
    ax.legend(frameon=False, loc="upper left")


def _regime_histograms(ax, returns: pd.DataFrame, asset: str, s0: float,
                       scenario_horizon: int, scenario_paths: int) -> list[dict]:
    vix = returns["VIX_level"]
    q_low, q_high = vix.quantile([0.25, 0.75])

    regimes = {
        "Low-VIX  (≤ Q1)":  returns.loc[vix <= q_low, f"{asset}_ret"],
        "High-VIX  (≥ Q3)": returns.loc[vix >= q_high, f"{asset}_ret"],
    }
    palette = {
        "Low-VIX  (≤ Q1)":  PALETTE["green"],
        "High-VIX  (≥ Q3)": PALETTE["vix"],
    }

    summary_rows: list[dict] = []
    for i, (name, r) in enumerate(regimes.items()):
        mu_d = float(r.mean() + 0.5 * r.std(ddof=1) ** 2)
        sigma_d = float(r.std(ddof=1))
        paths = simulate_gbm(
            s0=s0, mu_d=mu_d, sigma_d=sigma_d,
            horizon=scenario_horizon, n_paths=scenario_paths,
            seed=RANDOM_SEED + hash(asset) % 1000 + i + 1,
        )
        terminal_ret = paths[-1] / s0 - 1.0
        var95 = float(np.quantile(terminal_ret, 0.05))
        cvar95 = float(terminal_ret[terminal_ret <= var95].mean())
        ax.hist(terminal_ret, bins=80, density=True, alpha=0.55,
                color=palette[name], edgecolor="white",
                label=f"{name}  VaR95={var95:.2%}, CVaR95={cvar95:.2%}")

        summary_rows.append({
            "Asset": asset,
            "Regime": name,
            "N (days)": int(len(r)),
            "mu_ann": mu_d * TRADING_DAYS_PER_YEAR,
            "sigma_ann": sigma_d * np.sqrt(TRADING_DAYS_PER_YEAR),
            f"Mean {scenario_horizon}d ret": float(terminal_ret.mean()),
            "VaR95": var95,
            "CVaR95": cvar95,
        })

    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_title(
        f"{asset} — simulated {scenario_horizon}-day return by VIX regime"
    )
    ax.set_xlabel(f"{scenario_horizon}-day return")
    ax.set_ylabel("density")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    return summary_rows


def plot_monte_carlo_panel(returns: pd.DataFrame,
                           gbm_by_asset: dict,
                           prices: pd.DataFrame,
                           horizon: int = 252,
                           n_paths: int = 5_000,
                           scenario_horizon: int = 21,
                           scenario_paths: int = 50_000) -> pd.DataFrame:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    all_rows: list[dict] = []
    for col, asset in enumerate(RISK_ASSETS):
        s0 = float(prices[asset].iloc[-1])
        gbm = gbm_by_asset[asset]
        paths = simulate_gbm(
            s0=s0, mu_d=gbm["mu_d"], sigma_d=gbm["sigma_d"],
            horizon=horizon, n_paths=n_paths,
            seed=RANDOM_SEED + col,
        )
        _fan_chart(axes[0, col], paths, s0, asset, gbm)
        all_rows.extend(_regime_histograms(
            axes[1, col], returns, asset, s0,
            scenario_horizon, scenario_paths,
        ))

    fig.suptitle(
        f"Monte Carlo simulation — GBM paths ({horizon}d)  and  "
        f"{scenario_horizon}-day VaR by VIX regime",
        fontsize=12, y=1.00,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_monte_carlo.png")
    plt.close(fig)

    return pd.DataFrame(all_rows)
