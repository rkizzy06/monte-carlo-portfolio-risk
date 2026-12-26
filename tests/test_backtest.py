import numpy as np
import pytest
from scipy.stats import binom, norm
from scipy.stats import t as student_t

from mcrisk.backtest import (LOOKBACK, christoffersen, kupiec, portfolio_forecasts,
                             simulated_forecasts)
from mcrisk.calibration import fit_t_dof

W = np.array([0.5, 0.5])
COV = np.array([[2.0, 0.6], [0.6, 1.0]]) * 1e-4
SIMULATED = ["GBM", "Student-t"]
HISTORY = ["Historical", "EWMA normal", "Filtered historical"]


def normal_returns(n, seed):
    return np.random.default_rng(seed).multivariate_normal([4e-4, 2e-4], COV, size=n)


def forecast(r, model):
    if model in SIMULATED:
        return simulated_forecasts(r, W, seed=1, model=model)
    return portfolio_forecasts(r, W, model)


@pytest.mark.parametrize("model", SIMULATED + HISTORY)
def test_future_returns_do_not_change_past_forecasts(model):
    r = normal_returns(LOOKBACK + 60, seed=0)
    changed = r.copy()
    changed[LOOKBACK + 30:] *= 10  # day 30 of the backtest onward
    a, b = forecast(r, model), forecast(changed, model)
    assert np.array_equal(a[:31], b[:31])  # forecast 30 may use only days before it
    assert not np.allclose(a[31:], b[31:])  # later forecasts do react


def test_gbm_is_not_rejected_on_normal_data():
    # A correct model is still rejected 5% of the time, so one dataset proves little.
    # Over 20 datasets, rejections should be Binomial(20, 5%): at most 5 in 99.9% of cases.
    rejections = np.zeros(2)
    for seed in range(20):
        r = normal_returns(LOOKBACK + 1000, seed)
        losses = 1 - np.exp(r[LOOKBACK:]) @ W
        f = forecast(r, "GBM")
        for j, level in enumerate((0.95, 0.99)):
            rejections[j] += kupiec(losses > f[:, j, 0], level)[1] < 0.05
    assert np.all(rejections <= binom.ppf(0.999, 20, 0.05))


@pytest.mark.parametrize("model", SIMULATED)
def test_sobol_var_matches_exact_one_asset_formula(model):
    r = np.random.default_rng(3).standard_t(5, (LOOKBACK + 1, 2)) * 0.01
    var = simulated_forecasts(r, np.array([1.0, 0.0]), 1, model)[0, :, 0]
    past, p = r[:LOOKBACK], np.array([0.05, 0.01])
    m, s = past[:, 0].mean(), past[:, 0].std(ddof=1)
    if model == "GBM":
        dist = norm(m, s)
    else:
        nu = fit_t_dof(past)
        dist = student_t(nu, m, s * np.sqrt((nu - 2) / nu))
    x = dist.ppf(p)  # log-return quantile; the exact VaR is 1 - exp(x)
    # Standard error of this quantile with 2^14 plain random draws. Sobol must beat it.
    random_se = np.sqrt(p * (1 - p) / 2**14) / dist.pdf(x) * np.exp(x)
    assert np.all(np.abs(var - (1 - np.exp(x))) < random_se)


def test_kupiec_hand_value():
    # 10 breaches in 100 days at 95%: LR = 2 [10 ln(.10/.05) + 90 ln(.90/.95)] = 4.1309
    breaches = np.repeat([True, False], [10, 90])
    assert np.isclose(kupiec(breaches, 0.95)[0], 2 * (10 * np.log(2) + 90 * np.log(0.9 / 0.95)))
    assert kupiec(np.repeat([True, False], [5, 95]), 0.95)[1] == pytest.approx(1)


def test_christoffersen_separates_clustered_from_spread_breaches():
    spread = np.arange(1000) % 20 == 0          # 50 breaches, never two in a row
    clustered = np.arange(1000) < 50            # the same 50 breaches, all together
    rng = np.random.default_rng(4)
    random = rng.permutation(clustered)
    assert christoffersen(clustered, 0.95)[0] < 1e-6
    assert christoffersen(random, 0.95)[0] > 0.01
    assert kupiec(spread, 0.95)[1] == pytest.approx(kupiec(clustered, 0.95)[1])
