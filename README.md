<div align="center">

# Is Bitcoin the New Gold?

**A simulation-based comparison of safe-haven properties against VIX shocks.**

`Time series · Student-t copulas · Monte Carlo simulation`

[Methods](#data-and-methods) · [Results](#reported-results) · [Run](#run-the-analysis)

</div>

---

This project compares gold and Bitcoin during market stress using GLD, BTC-USD and the CBOE Volatility Index (VIX). It combines descriptive statistics, rolling correlations, Student-t copulas and regime-conditioned Monte Carlo simulations.

> **At a glance:** Compare Bitcoin and gold during changes in market stress, then explore simulated downside risk across VIX regimes. Findings describe the selected sample and modelling assumptions.

## Data and methods

Daily Yahoo Finance prices cover 15 April 2016 through 14 April 2026. GLD's trading calendar defines the common timeline; Bitcoin and VIX prices are aligned and forward-filled where needed. The included snapshot yields 2,512 observations of GLD and Bitcoin log-returns and VIX log-changes.

- Summary statistics and Jarque–Bera normality diagnostics.
- Full-sample Pearson correlations, 60-day rolling correlations and median-VIX regime summaries.
- Bivariate Student-t copulas for each asset and VIX change, fitted using ranks, Kendall's tau and likelihood estimation.
- Geometric Brownian motion (GBM) simulation: 5,000 one-year paths and 50,000 21-day paths per asset and VIX-quartile regime, producing 95% VaR and CVaR estimates.

## Reported results

| Measure | Gold (GLD) | Bitcoin (BTC-USD) |
|---|---:|---:|
| Correlation with VIX log-changes | −0.018 | −0.218 |
| Fitted t-copula dependence parameter | −0.015 | −0.199 |
| 21-day 95% VaR, low VIX | −4.27% | −21.58% |
| 21-day 95% VaR, high VIX | −8.29% | −31.79% |
| 21-day 95% CVaR, low VIX | −5.52% | −28.01% |
| 21-day 95% CVaR, high VIX | −10.47% | −37.62% |

Bitcoin had substantially larger simulated downside and stronger negative association with VIX changes than gold in this sample. Gold's full-sample correlation was near zero while its rolling correlation varied considerably. These comparisons do not establish that either asset is a safe haven in every stress episode.

![Rolling correlation](figures/fig3_corr_scatter.png)

<p align="center"><sub>Dependence with changes in VIX varies over time and across assets.</sub></p>

![Monte Carlo scenarios](figures/fig5_monte_carlo.png)

<p align="center"><sub>Simulated scenarios illustrate modelled uncertainty; they are not forecasts of actual returns.</sub></p>

## Limitations

VIX is a proxy for market stress, and results depend on the sample, alignment, regime definitions and 21-day horizon. The pooled copula does not model time-varying dependence. GBM assumes constant drift and volatility within each fitted regime and omits jumps and heavy tails, so simulated tail losses can be understated. The copula and GBM analyses are separate; the simulations are not driven by the fitted copula. Comparisons are descriptive, not causal, and are not investment advice.

## Run the analysis

Python 3.10 or newer is recommended:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python code/main.py
```

The pipeline uses the included `data/prices.csv` snapshot by default, recomputes returns, prints estimates and writes figures to `figures/`. To re-download data, run:

```bash
python -c 'import sys; sys.path.insert(0, "code"); from main import main; main(force_download=True)'
```

Fresh downloads require network access and may differ as historical prices or libraries change. Running the pipeline overwrites generated returns and figures.

## Files

- `code/data_loader.py`: data download, alignment and transformation
- `code/descriptive.py`, `code/correlation.py`: diagnostics and dependence
- `code/copula.py`: Student-t copula estimation and simulation
- `code/monte_carlo.py`: GBM simulation and risk measures
- `data/`: saved prices and returns; `figures/`: report charts

## References

- Baur, D. G., & McDermott, T. K. (2010). Is Gold a Safe Haven? International Evidence. *Journal of Banking and Finance*, 34(8), 1886–1898.
- Bouri, E., et al. (2017). On the Hedge and Safe Haven Properties of Bitcoin. *Finance Research Letters*, 20, 192–198.
- Demarta, S., & McNeil, A. J. (2005). The t-Copula and Related Copulas. *International Statistical Review*, 73(1), 111–129.
- Glasserman, P. (2004). *Monte Carlo Methods in Financial Engineering*. Springer.
