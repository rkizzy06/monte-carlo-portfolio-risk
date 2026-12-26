import numpy as np
import pandas as pd

from mcrisk.calibration import Calibration
from mcrisk.simulation import gbm_shocks, simulate
from mcrisk.stress import scenarios, shock_correlation, var_grid

SIGMA = np.array([0.3, 0.2, 0.25])
CORR = np.array([[1.0, 0.4, -0.2], [0.4, 1.0, 0.1], [-0.2, 0.1, 1.0]])
CAL = Calibration(mu=np.full(3, 0.05), sigma=SIGMA, corr=CORR, mu_se=SIGMA, nu=5.0)
W = np.full(3, 1 / 3)


def test_shocked_correlation_is_valid():
    rng = np.random.default_rng(0)
    for _ in range(50):
        # Three observations of five assets: a singular, worst-case correlation matrix.
        corr = np.corrcoef(rng.normal(size=(3, 5)), rowvar=False)
        for k in np.linspace(0, 1, 11):
            shocked = shock_correlation(corr, k)
            assert np.linalg.eigvalsh(shocked).min() > -1e-12  # zero up to rounding
            assert np.allclose(np.diag(shocked), 1)
    assert np.isclose(shock_correlation(CORR, 0.25)[0, 2], 0.1)  # a quarter of the way, -0.2 to 1


def test_grid_base_case_equals_daily_simulation():
    sim = simulate(gbm_shocks(SIGMA, CORR), CAL.mu, SIGMA, W, seed=7)
    grid = var_grid(CAL, W, seed=7)
    assert np.isclose(grid.loc[0.0, 1.0], np.quantile(1 - sim.portfolio[:, -1], 0.95))


def test_crisis_scenarios_use_only_crisis_dates():
    dates = pd.bdate_range("2008-01-01", "2020-12-31")
    r = pd.DataFrame(np.random.default_rng(1).normal(0, 0.01, (len(dates), 3)), index=dates)
    before = scenarios(CAL, r)["2020 crash"][0]
    r.loc[:"2020-01-31"] *= 10
    assert np.allclose(before, scenarios(CAL, r)["2020 crash"][0])
