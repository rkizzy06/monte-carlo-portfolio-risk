"""Risk measures. Loss = 1 - final value, as a fraction of the starting portfolio."""
import numpy as np


def var_es(losses, level):
    """VaR: the loss exceeded with probability 1 - level. ES: the mean loss beyond VaR."""
    var = np.quantile(losses, level)
    return var, losses[losses >= var].mean()


def var_standard_error(losses, level, n_boot=300, seed=0):
    """Bootstrap standard error of VaR: resample the paths, recompute, take the spread.

    Paths 2i and 2i+1 are antithetic, so they are resampled together as one unit.
    """
    rng = np.random.default_rng(seed)
    pairs = losses.reshape(-1, 2)
    draws = [np.quantile(pairs[rng.integers(len(pairs), size=len(pairs))], level)
             for _ in range(n_boot)]
    return np.std(draws, ddof=1)


def max_drawdown(paths):
    """Largest fall from a running peak: max over t of 1 - V_t / max(V_0..V_t)."""
    peak = np.maximum.accumulate(paths, axis=-1)
    return (1 - paths / peak).max(axis=-1)


def es_contributions(assets, weights, level):
    """Split ES by asset: E[ w_i (1 - S_i/S_0) | portfolio loss >= VaR ].

    Portfolio loss is the sum of the asset losses, so these means sum to ES.
    """
    asset_losses = weights * (1 - assets)
    losses = asset_losses.sum(axis=1)
    return asset_losses[losses >= np.quantile(losses, level)].mean(axis=0)


def summarise(sim):
    """All headline metrics for one simulation."""
    final = sim.portfolio[:, -1]
    losses = 1 - final
    var95, es95 = var_es(losses, 0.95)
    var99, _ = var_es(losses, 0.99)
    drawdown = max_drawdown(sim.portfolio)
    return {
        "mean_return": final.mean() - 1,
        "median_return": np.median(final) - 1,
        "prob_loss": (losses > 0).mean(),
        "VaR95": var95,
        "VaR95_se": var_standard_error(losses, 0.95),
        "VaR99": var99,
        "VaR99_se": var_standard_error(losses, 0.99),
        "ES95": es95,
        "mean_drawdown": drawdown.mean(),
        "drawdown_p95": np.quantile(drawdown, 0.95),
    }
