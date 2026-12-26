"""Run the analysis: python run.py --tickers AAPL JPM --weights 0.6 0.4"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mcrisk.calibration import WINDOW, calibrate
from mcrisk.data import load_prices, log_returns
from mcrisk.simulation import SEED, bootstrap_shocks, gbm_shocks, simulate, t_shocks


def parse_args():
    p = argparse.ArgumentParser(description="Monte Carlo portfolio risk")
    p.add_argument("--tickers", nargs="+", default=["AAPL", "JPM", "XOM", "JNJ", "WMT"])
    p.add_argument("--weights", nargs="+", type=float, help="default: equal weight")
    p.add_argument("--start", default="2000-01-01")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--refresh", action="store_true", help="download again, replace the cache")
    args = p.parse_args()

    n = len(args.tickers)
    if n < 2 or len(set(args.tickers)) < n:
        p.error("give at least two different tickers")
    args.weights = np.full(n, 1 / n) if args.weights is None else np.array(args.weights)
    if len(args.weights) != n or args.weights.min() < 0 or not np.isclose(args.weights.sum(), 1):
        p.error("give one non-negative weight per ticker, summing to 1")
    return args


def report_calibration(cal, window, tickers):
    print(f"\nCalibration window: {window.index[0].date()} to {window.index[-1].date()} "
          f"({len(window)} daily returns)")
    table = pd.DataFrame({
        "volatility": cal.sigma,
        "drift": cal.mu,
        "drift_se": cal.mu_se,
        "drift_low95": cal.mu - 1.96 * cal.mu_se,
        "drift_high95": cal.mu + 1.96 * cal.mu_se,
    }, index=tickers)
    corr = pd.DataFrame(cal.corr, index=tickers, columns=tickers)
    print(table.round(4).to_string())
    print("\nCorrelation\n" + corr.round(2).to_string())
    print(f"\nStudent-t degrees of freedom: {cal.nu:.2f}")
    table.to_csv("results/calibration.csv")
    corr.to_csv("results/correlation.csv")


def run_models(cal, window, weights, seed):
    models = {
        "GBM": gbm_shocks(cal.sigma, cal.corr),
        "Student-t": t_shocks(cal.sigma, cal.corr, cal.nu),
        "Bootstrap": bootstrap_shocks(window),
    }
    return {name: simulate(shocks, cal.mu, cal.sigma, weights, seed=seed)
            for name, shocks in models.items()}


def report_simulation(sims, cal, tickers):
    """Annual volatility of simulated log returns against the calibrated value."""
    table = pd.DataFrame({"calibrated": cal.sigma}, index=tickers)
    for name, sim in sims.items():
        table[name] = np.log(sim.assets).std(axis=0)
    print("\nAnnual volatility, input and simulated\n" + table.round(4).to_string())
    table.to_csv("results/simulated_volatility.csv")


def main():
    args = parse_args()
    Path("results").mkdir(exist_ok=True)

    prices = load_prices(args.tickers, args.start, refresh=args.refresh)
    returns = log_returns(prices)
    if len(returns) < WINDOW:
        raise SystemExit(f"Need {WINDOW} returns, found {len(returns)}")
    print(f"Prices: {len(prices)} common dates, "
          f"{prices.index[0].date()} to {prices.index[-1].date()}")
    print("Weights:", dict(zip(args.tickers, args.weights.round(4).tolist())))

    window = returns.iloc[-WINDOW:]
    cal = calibrate(window)
    report_calibration(cal, window, args.tickers)

    sims = run_models(cal, window, args.weights, args.seed)
    report_simulation(sims, cal, args.tickers)


if __name__ == "__main__":
    main()
