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
    """Log-likelihood of a multivariate t whose covariance equals the sample covariance C.

    f(x) = G((nu+d)/2) / [G(nu/2) (nu pi)^(d/2) |S|^(1/2)] * (1 + q/nu)^(-(nu+d)/2)
    with q = (x-m)' S^-1 (x-m). A t with scale S has covariance S * nu/(nu-2),
    so we set S = C * (nu-2)/nu, which makes the covariance exactly C.
    """
    return _t_loglik(nu, *_distances(r), r.shape[1])


def _distances(r):
    """Squared Mahalanobis distances (x-m)' C^-1 (x-m), and log|C|. Neither depends on nu."""
    x = r - r.mean(axis=0)
    cov = np.cov(r, rowvar=False)
    return np.sum(x * np.linalg.solve(cov, x.T).T, axis=1), np.linalg.slogdet(cov)[1]


def _t_loglik(nu, q_cov, logdet_cov, d):
    c = (nu - 2) / nu                     # S = c C, so:
    q = q_cov / c                         #   S^-1 = C^-1 / c
    logdet = logdet_cov + d * np.log(c)   #   |S| = c^d |C|
    const = gammaln((nu + d) / 2) - gammaln(nu / 2) - d / 2 * np.log(nu * np.pi) - logdet / 2
    return len(q) * const - (nu + d) / 2 * np.sum(np.log1p(q / nu))


def fit_t_dof(r):
    """Maximise the likelihood over nu only; mean and covariance stay at sample values.

    nu must exceed 2 for the covariance to exist. Near 200 the t is practically normal.
    """
    q, logdet = _distances(r)
    fit = minimize_scalar(lambda nu: -_t_loglik(nu, q, logdet, r.shape[1]),
                          bounds=(2.05, 200), method="bounded")
    return fit.x
