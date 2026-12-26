import numpy as np
from scipy.stats import norm

from mcrisk.risk import es_contributions, max_drawdown, var_es, var_standard_error
from mcrisk.simulation import gbm_shocks, simulate


def one_asset(mu=0.05, sigma=0.2, **kwargs):
    shocks = gbm_shocks(np.array([sigma]), np.eye(1))
    return simulate(shocks, np.array([mu]), np.array([sigma]), np.ones(1), **kwargs)


def lognormal_var(mu, sigma, level):
    """1 - exp(mu - sigma^2/2 + sigma z), z = the (1 - level) quantile of N(0,1)."""
    return 1 - np.exp(mu - sigma**2 / 2 + sigma * norm.ppf(1 - level))


def test_single_asset_var_and_es_match_lognormal_formula():
    losses = 1 - one_asset().assets[:, 0]
    for level in (0.95, 0.99):
        var, es = var_es(losses, level)
        assert abs(var - lognormal_var(0.05, 0.2, level)) < 4 * var_standard_error(losses, level)
        # E[loss | loss > VaR] = 1 - exp(mu) N(z - sigma) / (1 - level)
        exact_es = 1 - np.exp(0.05) * norm.cdf(norm.ppf(1 - level) - 0.2) / (1 - level)
        tail = losses[losses >= var]
        # Var(ES estimate) is about [Var(tail) + level (ES - VaR)^2] / (n (1 - level))
        se = np.sqrt((tail.var() + level * (es - var)**2) / len(tail))
        assert abs(es - exact_es) < 4 * se


def test_var_standard_error_matches_spread_over_seeds():
    runs = [1 - one_asset(n_paths=2_000, days=1, seed=s).assets[:, 0] for s in range(400)]
    actual = np.std([np.quantile(x, 0.95) for x in runs], ddof=1)
    estimated = np.array([var_standard_error(x, 0.95) for x in runs[:40]])
    # Uncertainty of both sides: spread of a standard deviation, and of the mean estimate.
    tolerance = 4 * np.hypot(actual / np.sqrt(2 * 400), estimated.std() / np.sqrt(40))
    assert abs(estimated.mean() - actual) < tolerance


def test_drawdown_matches_hand_worked_example():
    # Peak 120 then 90: fall of 25%. Later peak 150 then 120: fall of only 20%.
    # The second path only rises, so its drawdown is zero.
    paths = np.array([[100, 120, 90, 150, 120], [100, 101, 102, 103, 104]])
    assert np.allclose(max_drawdown(paths), [0.25, 0.0])


def test_es_contributions_sum_to_total():
    sigma, w = np.array([0.3, 0.2, 0.1]), np.array([0.5, 0.3, 0.2])
    sim = simulate(gbm_shocks(sigma, np.eye(3)), np.zeros(3), sigma, w, n_paths=10_000)
    parts = es_contributions(sim.assets, w, 0.95)
    assert np.isclose(parts.sum(), var_es(1 - sim.portfolio[:, -1], 0.95)[1])
    assert parts[0] > parts[1] > parts[2]
