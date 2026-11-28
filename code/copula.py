"""Fit and sample a bivariate t-copula for (VIX change, asset return).

rho is set from Kendall's tau via rho = sin(pi*tau/2) and the
degrees of freedom nu is found by maximising the t-copula log-likelihood.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from config import ASSET_COLORS, FIG_DIR, RANDOM_SEED, RISK_ASSETS
from plot_style import PALETTE


def pseudo_observations(x: np.ndarray) -> np.ndarray:
    n = len(x)
    ranks = stats.rankdata(x, method="average")
    return ranks / (n + 1.0)


def _t_copula_neg_loglik(df: float, u: np.ndarray, v: np.ndarray,
                         rho: float) -> float:
    if df <= 2.0 or abs(rho) >= 1.0:
        return 1e12

    tu = stats.t.ppf(u, df)
    tv = stats.t.ppf(v, df)
    det = 1.0 - rho ** 2
    quad = (tu ** 2 - 2.0 * rho * tu * tv + tv ** 2) / det
    k = 2

    log_biv = (
        gammaln((df + k) / 2.0)
        - gammaln(df / 2.0)
        - (k / 2.0) * np.log(df * np.pi)
        - 0.5 * np.log(det)
        - ((df + k) / 2.0) * np.log1p(quad / df)
    )
    log_c = log_biv - stats.t.logpdf(tu, df) - stats.t.logpdf(tv, df)
    return -float(np.sum(log_c))


def fit_t_copula(u: np.ndarray, v: np.ndarray) -> dict:
    tau, _ = stats.kendalltau(u, v)
    rho = float(np.sin(np.pi * tau / 2.0))
    res = minimize_scalar(
        _t_copula_neg_loglik,
        args=(u, v, rho),
        bounds=(2.1, 60.0),
        method="bounded",
    )
    return {
        "rho": rho,
        "df": float(res.x),
        "tau": float(tau),
        "loglik": float(-res.fun),
    }


def sample_t_copula(rho: float, df: float, n: int,
                    seed: int = RANDOM_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    L = np.linalg.cholesky(cov)
    z = rng.standard_normal((n, 2)) @ L.T
    chi2 = rng.chisquare(df, size=n)
    t_samples = z / np.sqrt(chi2 / df)[:, None]
    u = stats.t.cdf(t_samples[:, 0], df)
    v = stats.t.cdf(t_samples[:, 1], df)
    return np.column_stack([u, v])


def fit_all_copulas(returns: pd.DataFrame) -> dict:
    out: dict[str, dict] = {}
    u_vix = pseudo_observations(returns["VIX_chg"].values)
    for asset in RISK_ASSETS:
        v_asset = pseudo_observations(returns[f"{asset}_ret"].values)
        params = fit_t_copula(u_vix, v_asset)
        out[asset] = params
    return out


def plot_copula_space(returns: pd.DataFrame, params_by_asset: dict,
                      n_sim: int = 8_000) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))

    u_vix = pseudo_observations(returns["VIX_chg"].values)

    for row, asset in enumerate(RISK_ASSETS):
        v_asset = pseudo_observations(returns[f"{asset}_ret"].values)
        params = params_by_asset[asset]
        sim = sample_t_copula(params["rho"], params["df"], n_sim,
                              seed=RANDOM_SEED + row)
        color = ASSET_COLORS[asset]

        axes[row, 0].scatter(u_vix, v_asset, s=6, alpha=0.35,
                             color=color)
        axes[row, 0].set_title(
            f"{asset}–VIX empirical copula  (N = {len(u_vix):,})"
        )

        axes[row, 1].scatter(sim[:, 0], sim[:, 1], s=5, alpha=0.25,
                             color=PALETTE["vix"])
        axes[row, 1].set_title(
            f"{asset}–VIX simulated t-copula  "
            f"(ρ = {params['rho']:+.2f}, ν = {params['df']:.1f})"
        )

        for col in range(2):
            ax = axes[row, col]
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_xlabel("U  =  F( ΔVIX )")
            ax.set_ylabel(f"V  =  F( {asset} return )")
            ax.set_aspect("equal")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_copula.png")
    plt.close(fig)
