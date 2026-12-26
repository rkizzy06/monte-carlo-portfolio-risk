"""Backtests: rolling 1-day VaR for five models, and one-year forecasts."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2, norm, qmc

from .calibration import DAYS, WINDOW, calibrate, fit_t_dof
from .risk import var_es
from .simulation import annual_normals, gbm_annual_growth

LEVELS = (0.95, 0.99)
LOOKBACK = 500  # days in each rolling window
LAMBDA = 0.94   # RiskMetrics daily decay
NU_REFIT = 21   # days between Student-t refits; nu moves slowly and is costly to refit


def sobol_uniforms(d, seed, m=14):
    """2^m scrambled Sobol points. They fill the unit cube evenly, so a quantile has far
    less noise than with random draws. At m=12 Student-t breach counts still moved by
    7% to 20% between seeds; at m=14 they are stable."""
    return qmc.Sobol(d, scramble=True, rng=seed).random_base2(m)


def ewma_volatility(p):
    """s2_t = lambda s2_{t-1} + (1 - lambda) p_{t-1}^2, so s_t uses data through t-1.

    Starts from the variance of the first LOOKBACK days, before any forecast is made.
    """
    s2 = np.empty(len(p))
    s2[0] = p[:LOOKBACK].var()
    for t in range(1, len(p)):
        s2[t] = LAMBDA * s2[t - 1] + (1 - LAMBDA) * p[t - 1]**2
    return np.sqrt(s2)


# Each model yields one loss sample (or VaR/ES pair) per day t, using only rows before t.

def simulated_forecasts(r, weights, seed, model):
    """GBM or Student-t: refit on the last 500 days, then simulate one day.

    The same Sobol points are reused every day, so any error in them would repeat on
    every forecast. run_backtest() therefore repeats the test with three seeds.
    """
    d = r.shape[1]
    u = sobol_uniforms(d + 1, seed)
    z = norm.ppf(u[:, :d])
    out = []
    for t in range(LOOKBACK, len(r)):
        past = r[t - LOOKBACK:t]
        shocks = z @ np.linalg.cholesky(np.cov(past, rowvar=False)).T
        if model == "Student-t":
            if (t - LOOKBACK) % NU_REFIT == 0:
                nu = fit_t_dof(past)
                # Same scaling as t_shocks(); the last Sobol column drives the chi-square.
                fat_tail = np.sqrt((nu - 2) / chi2.ppf(u[:, [d]], nu))
            shocks *= fat_tail
        losses = 1 - np.exp(past.mean(axis=0) + shocks) @ weights
        out.append([var_es(losses, level) for level in LEVELS])
    return np.array(out)


def portfolio_forecasts(r, weights, model):
    """Models that need only the history of portfolio returns."""
    p = np.exp(r) @ weights - 1
    vol = ewma_volatility(p)
    out = []
    for t in range(LOOKBACK, len(p)):
        past = slice(t - LOOKBACK, t)
        if model == "Historical":
            out.append([var_es(-p[past], level) for level in LEVELS])
        elif model == "EWMA normal":
            # Normal with mean 0: VaR = s z, ES = s phi(z) / (1 - level)
            q = norm.ppf(LEVELS)
            out.append(np.column_stack([vol[t] * q, vol[t] * norm.pdf(q) / (1 - np.array(LEVELS))]))
        elif model == "Filtered historical":
            # Divide past returns by their own volatility, then rescale to today's.
            out.append([var_es(-p[past] / vol[past] * vol[t], level) for level in LEVELS])
    return np.array(out)


def kupiec(breaches, level):
    """Is the breach rate equal to 1 - level? LR ~ chi2(1) if the model is right."""
    p, n, x = 1 - level, len(breaches), breaches.sum()
    loglik = lambda q: xlogy(x, q) + xlogy(n - x, 1 - q)
    lr = 2 * (loglik(x / n) - loglik(p))
    return lr, chi2.sf(lr, 1)


def christoffersen(breaches, level):
    """Do breaches cluster? Compares P(breach | breach yesterday) with P(breach | none).

    Returns p-values for independence, chi2(1), and for coverage plus independence, chi2(2).
    """
    prev, now = breaches[:-1].astype(int), breaches[1:].astype(int)
    n = np.zeros((2, 2))  # n[i, j]: days in state i followed by state j
    np.add.at(n, (prev, now), 1)
    after = n[:, 1] / np.maximum(n.sum(axis=1), 1)  # breach rate after calm, after breach
    overall = n[:, 1].sum() / n.sum()
    loglik = lambda q: (xlogy(n[:, 1], q) + xlogy(n[:, 0], 1 - q)).sum()
    lr_ind = 2 * (loglik(after) - loglik(overall))
    lr_uc = kupiec(breaches, level)[0]
    return chi2.sf(lr_ind, 1), chi2.sf(lr_uc + lr_ind, 2)


def evaluate(forecasts, losses):
    """One row per model and level. forecasts[model] has shape (days, levels, [VaR, ES])."""
    rows = []
    for model, f in forecasts.items():
        for j, level in enumerate(LEVELS):
            var, es = f[:, j, 0], f[:, j, 1]
            breach = losses > var
            p_ind, p_cc = christoffersen(breach, level)
            rows.append({
                "model": model, "level": level, "breaches": breach.sum(),
                "expected": (1 - level) * len(losses), "rate": breach.mean(),
                "kupiec_p": kupiec(breach, level)[1], "independence_p": p_ind, "joint_p": p_cc,
                # On breach days: what was lost, against what ES said to expect.
                "breach_loss": losses[breach].mean(), "forecast_ES": es[breach].mean(),
            })
    table = pd.DataFrame(rows).set_index(["model", "level"])
    table["loss_over_ES"] = table["breach_loss"] / table["forecast_ES"]
    return table


def run_backtest(returns, weights, seeds):
    """Returns the evaluation table, breach counts by seed, forecasts, and actual losses."""
    r = returns.to_numpy()
    losses = 1 - np.exp(r[LOOKBACK:]) @ weights  # equal weights restored each day
    simulated = ["GBM", "Student-t"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {(m, s): pool.submit(simulated_forecasts, r, weights, s, m)
                for m in reversed(simulated) for s in seeds}
        runs = {key: job.result() for key, job in jobs.items()}

    counts = pd.DataFrame({f"seed {s}": {(m, level): (losses > runs[m, s][:, j, 0]).sum()
                                         for m in simulated for j, level in enumerate(LEVELS)}
                           for s in seeds})
    forecasts = {m: runs[m, seeds[0]] for m in simulated}
    for m in ("Historical", "EWMA normal", "Filtered historical"):
        forecasts[m] = portfolio_forecasts(r, weights, m)
    return evaluate(forecasts, losses), counts, forecasts, losses


def annual_backtest(returns, weights, seed):
    """Calibrate on 5 years, forecast the next year, step forward one year at a time."""
    r = returns.to_numpy()
    z = annual_normals(len(weights), seed=seed)
    # Test years do not overlap. They are aligned so the last one ends on the last date.
    first = WINDOW + (len(r) - WINDOW) % DAYS
    rows = {}
    for t in range(first, len(r), DAYS):
        cal = calibrate(r[t - WINDOW:t])
        forecast = gbm_annual_growth(z, cal.mu, cal.sigma, cal.corr) @ weights - 1
        actual = np.exp(r[t:t + DAYS].sum(axis=0)) @ weights - 1
        low, median, high = np.quantile(forecast, [0.05, 0.5, 0.95])
        rows[returns.index[t].date()] = {
            "low5": low, "median": median, "high95": high, "actual": actual,
            "percentile": (forecast < actual).mean()}
    return pd.DataFrame(rows).T.rename_axis("year_start")
