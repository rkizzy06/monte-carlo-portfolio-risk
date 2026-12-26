import numpy as np
from scipy.stats import norm

from mcrisk.calibration import DAYS
from mcrisk.simulation import bootstrap_shocks, gbm_shocks, simulate, t_shocks

MU = np.array([0.10, 0.05])
SIGMA = np.array([0.30, 0.20])
CORR = np.array([[1.0, 0.4], [0.4, 1.0]])
COV = np.outer(SIGMA, SIGMA) * CORR
W = np.array([0.5, 0.5])


def cov_errors(log_growth, expected):
    """|sample covariance - theory|, measured in standard errors of the sample covariance.

    Antithetic paths z and -z have identical squares, so average within pairs first.
    """
    x = log_growth - log_growth.mean(axis=0)
    products = (x[:, :, None] * x[:, None, :]).reshape(-1, 2, 2, 2).mean(axis=1)
    se = products.std(axis=0) / np.sqrt(len(products))
    return np.abs(products.mean(axis=0) - expected) / se


def test_gbm_mean_and_covariance_match_theory():
    sim = simulate(gbm_shocks(SIGMA, CORR), MU, SIGMA, W)
    # E[S_T / S_0] = exp(mu T)
    pairs = sim.assets.reshape(-1, 2, 2).mean(axis=1)
    se = pairs.std(axis=0) / np.sqrt(len(pairs))
    assert np.all(np.abs(pairs.mean(axis=0) - np.exp(MU)) < 4 * se)
    # Log growth: mean (mu - sigma^2/2) T (exact with antithetic pairs), covariance COV * T
    logs = np.log(sim.assets)
    assert np.allclose(logs.mean(axis=0), MU - SIGMA**2 / 2)
    assert np.all(cov_errors(logs, COV) < 4)


def test_call_price_matches_black_scholes():
    s0, strike, rate, sigma = 100, 105, 0.03, 0.25  # one year to expiry
    # Pricing uses the risk-neutral drift: the stock grows at the interest rate.
    sim = simulate(gbm_shocks(np.array([sigma]), np.eye(1)), np.array([rate]),
                   np.array([sigma]), np.ones(1))
    payoff = np.exp(-rate) * np.maximum(s0 * sim.assets[:, 0] - strike, 0)

    # C = S N(d1) - K exp(-r) N(d2)
    d1 = (np.log(s0 / strike) + rate + sigma**2 / 2) / sigma
    exact = s0 * norm.cdf(d1) - strike * np.exp(-rate) * norm.cdf(d1 - sigma)
    pairs = payoff.reshape(-1, 2).mean(axis=1)  # antithetic pairs are the independent unit
    assert abs(pairs.mean() - exact) < 4 * pairs.std() / np.sqrt(len(pairs))


def test_t_shocks_have_the_same_covariance_and_fatter_tails():
    x = t_shocks(SIGMA, CORR, nu=10)(np.random.default_rng(0), 200_000, 1)[:, 0]
    assert np.all(cov_errors(x, COV / DAYS) < 4)
    kurtosis = np.mean(x[:, 0]**4) / np.mean(x[:, 0]**2)**2
    assert kurtosis > 3.5  # normal is 3; t with nu=10 is 3 + 6/(nu-4) = 4


def test_bootstrap_covariance_matches_block_sums():
    # Returns with strong autocorrelation, so 252 x daily covariance would be wrong.
    rng = np.random.default_rng(1)
    e = rng.multivariate_normal([0, 0], COV / DAYS, size=1261)
    r = e[1:] + 0.5 * e[:-1]
    sim = simulate(bootstrap_shocks(r), MU, SIGMA, W)

    # A year is 12 independent blocks, so Cov(year) = 12 x Cov(21-day block sum),
    # taken over all 1,260 equally likely starting days.
    wrapped = np.vstack([r, r[:20]])
    sums = np.array([wrapped[i:i + 21].sum(axis=0) for i in range(len(r))])
    block_cov = 12 * np.cov(sums, rowvar=False, ddof=0)
    logs = np.log(sim.assets)
    assert np.all(cov_errors(logs, block_cov) < 4)
    # The usual square-root-of-time formula is clearly rejected on the same paths.
    assert np.all(cov_errors(logs, 252 * np.cov(r, rowvar=False)) > 4)


def test_bootstrap_keeps_rows_together():
    a = np.random.default_rng(2).normal(size=300)
    x = bootstrap_shocks(np.column_stack([a, 2 * a]))(np.random.default_rng(3), 10, 252)
    assert np.allclose(x[..., 1], 2 * x[..., 0])


def test_portfolio_is_buy_and_hold_and_seeded():
    w = np.array([0.7, 0.3])
    run = lambda: simulate(gbm_shocks(SIGMA, CORR), MU, SIGMA, w, n_paths=1_000, chunk=300)
    a, b = run(), run()
    assert np.array_equal(a.portfolio, b.portfolio)
    assert np.allclose(a.portfolio[:, -1], a.assets @ w)
    assert np.all(a.portfolio[:, 0] == 1)
