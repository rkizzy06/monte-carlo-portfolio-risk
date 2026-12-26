import numpy as np
from scipy.stats import multivariate_t

from mcrisk.calibration import DAYS, calibrate, t_loglik

MU = np.array([0.10, 0.05])
SIGMA = np.array([0.30, 0.20])
CORR = np.array([[1.0, 0.4], [0.4, 1.0]])
COV = np.outer(SIGMA, SIGMA) * CORR / DAYS       # daily covariance
LOG_MEAN = (MU - SIGMA**2 / 2) / DAYS            # daily mean of log returns


def test_recovers_known_gbm_parameters():
    # 400 years of data: drift is estimated so slowly that 5 years could not test it.
    n = 400 * DAYS
    r = np.random.default_rng(1).multivariate_normal(LOG_MEAN, COV, size=n)
    cal = calibrate(r)
    # Tolerance is 4 theoretical standard errors for each estimate.
    assert np.all(np.abs(cal.mu - MU) < 4 * SIGMA / np.sqrt(400))
    assert np.all(np.abs(cal.sigma - SIGMA) < 4 * SIGMA / np.sqrt(2 * n))
    assert abs(cal.corr[0, 1] - 0.4) < 4 * (1 - 0.4**2) / np.sqrt(n)
    assert cal.nu > 100  # normal data: the fitted t should be nearly normal


def test_recovers_parameters_exactly_from_noise_free_moments():
    # Drift noise hides sigma^2/2 even with 400 years of data. So rescale a sample until its
    # mean and covariance equal the true ones exactly; calibration must then be exact too.
    x = np.random.default_rng(4).normal(size=(500, 2))
    x -= x.mean(axis=0)
    x = x @ np.linalg.inv(np.linalg.cholesky(np.cov(x, rowvar=False))).T  # identity covariance
    cal = calibrate(LOG_MEAN + x @ np.linalg.cholesky(COV).T)
    assert np.allclose(cal.mu, MU)
    assert np.allclose(cal.sigma, SIGMA)
    assert np.allclose(cal.corr, CORR)


def test_drift_standard_error_matches_repeated_samples():
    # Re-estimate drift on 2,000 independent 5-year samples; their spread is the true SE.
    rng = np.random.default_rng(2)
    n = 5 * DAYS
    means = np.array([rng.normal(LOG_MEAN[0], np.sqrt(COV[0, 0]), n).mean() * DAYS
                      for _ in range(2000)])
    se = SIGMA[0] / np.sqrt(5)
    assert abs(means.std() - se) < 4 * se / np.sqrt(2 * 2000)


def test_recovers_known_degrees_of_freedom():
    nu, n = 5, 20_000
    t = multivariate_t(LOG_MEAN, COV * (nu - 2) / nu, df=nu)
    fitted = [calibrate(t.rvs(n, random_state=seed)).nu for seed in range(20)]
    # The mean fit should be within 4 of its own standard errors of the truth.
    assert abs(np.mean(fitted) - nu) < 4 * np.std(fitted, ddof=1) / np.sqrt(20)


def test_t_loglik_matches_scipy():
    r = np.random.default_rng(3).multivariate_normal(LOG_MEAN, COV, size=500)
    scale = np.cov(r, rowvar=False) * (6 - 2) / 6
    expected = multivariate_t(r.mean(axis=0), scale, df=6).logpdf(r).sum()
    assert np.isclose(t_loglik(6, r), expected)
