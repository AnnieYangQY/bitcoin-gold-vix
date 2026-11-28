"""Run the full pipeline:  python main.py"""
from __future__ import annotations

import warnings

import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message=".*encountered in matmul.*")
warnings.filterwarnings("ignore", category=UserWarning, module="urllib3")

from config import DATA_DIR, FIG_DIR, RISK_ASSETS
from copula import fit_all_copulas, plot_copula_space
from correlation import plot_corr_and_scatter, regime_summary
from data_loader import compute_returns, fetch_prices
from descriptive import plot_distributions, plot_levels, summary_table
from monte_carlo import estimate_gbm_params_all, plot_monte_carlo_panel
from plot_style import apply_style


def _fmt(df: pd.DataFrame) -> str:
    return df.to_string(index=False, float_format=lambda x: f"{x: .4f}")


def main(force_download: bool = False) -> None:
    apply_style()
    pd.set_option("display.width", 160)

    print(">> Fetching prices via yfinance …")
    prices = fetch_prices(force=force_download)
    returns = compute_returns(prices)
    print(f"   rows: {len(prices):,}   "
          f"range: {prices.index.min().date()} → {prices.index.max().date()}")
    print(f"   columns: {list(prices.columns)}")

    print("\n=== Descriptive statistics ===")
    desc = summary_table(returns)
    print(_fmt(desc))

    plot_levels(prices)
    plot_distributions(returns)

    print("\n=== Rolling correlation & OLS (per asset) ===")
    corr_stats = plot_corr_and_scatter(returns)
    for asset, s in corr_stats.items():
        print(f"   {asset}  |  rolling ρ  mean={s['rolling_mean']:+.3f}  "
              f"min={s['rolling_min']:+.3f}  max={s['rolling_max']:+.3f}   |  "
              f"OLS slope={s['ols_slope']:+.4f}   r={s['pearson_r']:+.3f}   "
              f"p={s['p_value']:.2e}")

    print("\n=== VIX-regime split (median) ===")
    reg = regime_summary(returns)
    print(_fmt(reg))

    print("\n=== Fitting t-copulas ===")
    cop = fit_all_copulas(returns)
    for asset in RISK_ASSETS:
        p = cop[asset]
        print(f"   {asset}–VIX  |  Kendall τ = {p['tau']:+.4f}  "
              f"ρ = {p['rho']:+.4f}  ν = {p['df']:.2f}  "
              f"loglik = {p['loglik']:.2f}")
    plot_copula_space(returns, cop)

    print("\n=== GBM parameters (full sample, annualised) ===")
    gbm_all = estimate_gbm_params_all(returns)
    for asset in RISK_ASSETS:
        g = gbm_all[asset]
        print(f"   {asset}  |  μ = {g['mu_ann']:+.2%}   σ = {g['sigma_ann']:.2%}")

    print("\n>> Running Monte Carlo & regime scenarios …")
    mc_summary = plot_monte_carlo_panel(returns, gbm_all, prices)

    print("\n=== Regime Monte-Carlo summary (21-day horizon) ===")
    print(_fmt(mc_summary))

    print(f"\nAll figures saved to  {FIG_DIR.resolve()}")
    print(f"Cached data saved to  {DATA_DIR.resolve()}")


if __name__ == "__main__":
    main(force_download=False)
