"""Stress volatility and correlation. Drift and random numbers stay the same throughout."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .calibration import DAYS
from .risk import summarise
from .simulation import annual_normals, gbm_annual_growth, gbm_shocks, simulate

CRISES = {"2008 crisis": ("2008-09-01", "2009-03-31"),
          "2020 crash": ("2020-02-01", "2020-04-30")}
VOL_SHOCKS = [1.0, 1.25, 1.5, 1.75, 2.0]
CORR_SHOCKS = [0.0, 0.25, 0.5, 0.75]


def shock_correlation(corr, k):
    """C' = (1 - k) C + k * ones. Moves every correlation a fraction k of the way to 1.

    C and the all-ones matrix are both positive semidefinite, and a weighted average of
    PSD matrices is PSD. The diagonal stays (1 - k) + k = 1. So C' is a valid correlation.
    """
    return (1 - k) * corr + k * np.ones_like(corr)


def scenarios(cal, returns):
    """Name -> (volatility, correlation)."""
    half_to_one = shock_correlation(cal.corr, 0.5)
    result = {
        "Base": (cal.sigma, cal.corr),
        "Vol x1.5": (1.5 * cal.sigma, cal.corr),
        "Vol x2": (2 * cal.sigma, cal.corr),
        "Corr halfway to 1": (cal.sigma, half_to_one),
        "Vol x1.5 + corr": (1.5 * cal.sigma, half_to_one),
        "Vol x2 + corr": (2 * cal.sigma, half_to_one),
    }
    for name, (start, end) in CRISES.items():
        r = returns.loc[start:end]
        if len(r) > 2 * r.shape[1]:  # skip if the price history does not cover the crisis
            result[name] = (r.std().to_numpy() * np.sqrt(DAYS), r.corr().to_numpy())
    return result


def run_scenario(sigma, corr, mu, weights, seed):
    sim = simulate(gbm_shocks(sigma, corr), mu, sigma, weights, seed=seed)
    w_sigma = weights * sigma
    return {"portfolio_vol": np.sqrt(w_sigma @ corr @ w_sigma),
            "mean_corr": corr[np.triu_indices(len(corr), 1)].mean(), **summarise(sim)}


def run_scenarios(cal, returns, weights, seed):
    # Scenarios are independent and separately seeded, so running them in parallel
    # changes the run time but not the results.
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {name: pool.submit(run_scenario, sigma, corr, cal.mu, weights, seed)
                for name, (sigma, corr) in scenarios(cal, returns).items()}
        table = pd.DataFrame({name: job.result() for name, job in jobs.items()}).T
    return table[["portfolio_vol", "mean_corr", "median_return", "prob_loss",
                  "VaR95", "VaR99", "ES95", "drawdown_p95"]]


def var_grid(cal, weights, seed, level=0.95):
    """One-year VaR for every pair of volatility and correlation shocks."""
    z = annual_normals(len(weights), seed=seed)
    grid = pd.DataFrame(index=pd.Index(CORR_SHOCKS, name="corr_shock"),
                        columns=pd.Index(VOL_SHOCKS, name="vol_multiple"), dtype=float)
    for k in CORR_SHOCKS:
        for m in VOL_SHOCKS:
            growth = gbm_annual_growth(z, cal.mu, m * cal.sigma, shock_correlation(cal.corr, k))
            grid.loc[k, m] = np.quantile(1 - growth @ weights, level)
    return grid
