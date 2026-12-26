"""Estimate the model inputs from daily log returns."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

DAYS = 252        # trading days per year
WINDOW = 5 * DAYS  # calibration window: 1,260 days


@dataclass
class Calibration:
    mu: np.ndarray     # annual drift, Ito-corrected
    sigma: np.ndarray  # annual volatility
    corr: np.ndarray   # correlation of daily log returns
    mu_se: np.ndarray  # standard error of mu
    nu: float          # Student-t degrees of freedom


def calibrate(returns):
    """Calibrate on every row given. The caller chooses the window."""
    r = np.asarray(returns)
    years = len(r) / DAYS
    daily_cov = np.cov(r, rowvar=False, ddof=1)

    # Daily returns are treated as independent, so variance grows with time.
    sigma = np.sqrt(np.diag(daily_cov) * DAYS)
    corr = np.corrcoef(r, rowvar=False)

    # GBM: ln(S_t/S_0) has mean (mu - sigma^2/2) t. The sample gives that log mean,
    # so add sigma^2/2 back to recover mu.
    mu = r.mean(axis=0) * DAYS + sigma**2 / 2

    # Var(annualised mean) = 252^2 * (sigma^2/252) / n = sigma^2 / years
    mu_se = sigma / np.sqrt(years)

    return Calibration(mu, sigma, corr, mu_se, fit_t_dof(r))


def t_loglik(nu, r):
    """Log-likelihood of a multivariate t whose covariance equals the sample covariance.

    f(x) = G((nu+d)/2) / [G(nu/2) (nu pi)^(d/2) |S|^(1/2)] * (1 + q/nu)^(-(nu+d)/2)
    with q = (x-m)' S^-1 (x-m). A t with scale S has covariance S * nu/(nu-2),
    so we set S = C * (nu-2)/nu, which makes the covariance exactly C.
    """
    n, d = r.shape
    x = r - r.mean(axis=0)
    scale = np.cov(r, rowvar=False) * (nu - 2) / nu
    q = np.sum(x * np.linalg.solve(scale, x.T).T, axis=1)
    logdet = np.linalg.slogdet(scale)[1]
    const = gammaln((nu + d) / 2) - gammaln(nu / 2) - d / 2 * np.log(nu * np.pi) - logdet / 2
    return n * const - (nu + d) / 2 * np.sum(np.log1p(q / nu))


def fit_t_dof(r):
    """Maximise the likelihood over nu only; mean and covariance stay at sample values.

    nu must exceed 2 for the covariance to exist. Near 200 the t is practically normal.
    """
    fit = minimize_scalar(lambda nu: -t_loglik(nu, r), bounds=(2.05, 200), method="bounded")
    return fit.x
