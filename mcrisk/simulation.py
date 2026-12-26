"""Simulate one-year buy-and-hold portfolio paths under three shock models.

Every model uses the same recipe for daily log returns:
    r = (mu - sigma^2/2) dt + shock,   shock has mean 0
Only the shock changes: normal (GBM), Student-t, or blocks of real returns.
"""
from dataclasses import dataclass

import numpy as np

from .calibration import DAYS

N_PATHS = 50_000
SEED = 42


@dataclass
class Simulation:
    portfolio: np.ndarray  # (paths, days + 1) portfolio value, starting at 1
    assets: np.ndarray     # (paths, assets) final price / initial price


def daily_cholesky(sigma, corr):
    """L with L L' = daily covariance. If z has identity covariance, L z has L L'."""
    return np.linalg.cholesky(np.outer(sigma, sigma) * corr / DAYS)


def antithetic_normals(rng, n, days, d):
    """Rows 2i and 2i+1 are z and -z, so each pair averages exactly to zero."""
    z = np.empty((n, days, d))
    z[0::2] = rng.standard_normal((n // 2, days, d))
    z[1::2] = -z[0::2]
    return z


# Each function below returns a "shock function": draw(rng, n, days) -> (n, days, assets).

def gbm_shocks(sigma, corr):
    chol = daily_cholesky(sigma, corr)
    return lambda rng, n, days: antithetic_normals(rng, n, days, len(sigma)) @ chol.T


def t_shocks(sigma, corr, nu):
    chol = daily_cholesky(sigma, corr)

    def draw(rng, n, days):
        z = antithetic_normals(rng, n, days, len(sigma)) @ chol.T
        # Multivariate t = z / sqrt(W/nu), W ~ chi2(nu), with covariance C nu/(nu-2).
        # Multiplying by sqrt((nu-2)/nu) restores covariance C: z * sqrt((nu-2)/W).
        # One W per day is shared by all assets, so they have extreme days together.
        w = np.repeat(rng.chisquare(nu, (n // 2, days, 1)), 2, axis=0)
        return z * np.sqrt((nu - 2) / w)

    return draw


def bootstrap_shocks(returns, block=21):
    """Join random 21-day blocks of real returns, taking all assets from the same dates."""
    r = np.asarray(returns)
    r = r - r.mean(axis=0)  # remove the historical mean; simulate() adds the chosen drift

    def draw(rng, n, days):
        n_blocks = -(-days // block)  # round up
        starts = rng.integers(len(r), size=(n, n_blocks, 1))
        # Wrap around the end of the sample so that every day is equally likely.
        rows = (starts + np.arange(block)) % len(r)
        return r[rows.reshape(n, -1)[:, :days]]

    return draw


def simulate(shocks, mu, sigma, weights, n_paths=N_PATHS, days=DAYS, seed=SEED, chunk=5_000):
    """Exact GBM solution: S_t = S_0 exp((mu - sigma^2/2) t + sigma W_t)."""
    rng = np.random.default_rng(seed)
    daily_drift = (mu - sigma**2 / 2) / DAYS
    portfolio = np.ones((n_paths, days + 1))
    assets = np.empty((n_paths, len(weights)))

    # All-asset paths are large, so hold only one chunk (even number of paths) at a time.
    for i in range(0, n_paths, chunk):
        n = min(chunk, n_paths - i)
        growth = np.exp(np.cumsum(daily_drift + shocks(rng, n, days), axis=1))
        # Buy and hold: money is split by weight on day 0 and never rebalanced.
        portfolio[i:i + n, 1:] = growth @ weights
        assets[i:i + n] = growth[:, -1]
    return Simulation(portfolio, assets)


def annual_normals(d, n_paths=N_PATHS, days=DAYS, seed=SEED, chunk=5_000):
    """One N(0,1) per path and asset: the daily normals of simulate(), summed over the year.

    Uses the same seed and draw order, so results match the daily GBM paths exactly.
    """
    rng = np.random.default_rng(seed)
    sums = [antithetic_normals(rng, min(chunk, n_paths - i), days, d).sum(axis=1)
            for i in range(0, n_paths, chunk)]
    return np.concatenate(sums) / np.sqrt(days)


def gbm_annual_growth(z, mu, sigma, corr):
    """S_1 / S_0 = exp(mu - sigma^2/2 + sigma W_1). Exact, so one step is enough."""
    chol = np.linalg.cholesky(np.outer(sigma, sigma) * corr)
    return np.exp(mu - sigma**2 / 2 + z @ chol.T)
