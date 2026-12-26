"""Run the analysis: python run.py --tickers AAPL JPM --weights 0.6 0.4"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mcrisk import plots
from mcrisk.backtest import LOOKBACK, annual_backtest, run_backtest
from mcrisk.calibration import WINDOW, calibrate
from mcrisk.data import load_prices, log_returns
from mcrisk.risk import es_contributions, max_drawdown, summarise
from mcrisk.simulation import SEED, bootstrap_shocks, gbm_shocks, simulate, t_shocks
from mcrisk.stress import run_scenarios, var_grid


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


def show(title, table, filename, digits=4):
    print(f"\n{title}\n{table.round(digits).to_string()}")
    table.to_csv(f"results/{filename}.csv")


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
    show("Volatility and drift", table, "calibration")
    show("Correlation", corr, "correlation", digits=2)
    print(f"\nStudent-t degrees of freedom: {cal.nu:.2f}")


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
    show("Annual volatility, input and simulated", table, "simulated_volatility")


def report_risk(sims, cal, weights, tickers, seed):
    show("One-year risk", pd.DataFrame({n: summarise(s) for n, s in sims.items()}), "risk")

    parts = pd.DataFrame({name: es_contributions(sim.assets, weights, 0.95)
                          for name, sim in sims.items()}, index=tickers)
    parts.loc["Total"] = parts.sum()
    show("95% ES contribution by asset", parts, "es_contributions")

    # Same seed, so only the drift differs between columns.
    drifts = {"historical": cal.mu, "4%": np.full(len(weights), 0.04),
              "zero": np.zeros(len(weights))}
    shocks = gbm_shocks(cal.sigma, cal.corr)
    table = {name: summarise(simulate(shocks, mu, cal.sigma, weights, seed=seed))
             for name, mu in drifts.items()}
    show("Sensitivity to drift (GBM)", pd.DataFrame(table), "drift_sensitivity")


def report_backtest(returns, weights, seed):
    table, counts, forecasts, losses = run_backtest(returns, weights, [seed, seed + 1, seed + 2])
    print(f"\nBacktest: {len(losses)} one-day forecasts, "
          f"{returns.index[LOOKBACK].date()} to {returns.index[-1].date()}")
    show("Rolling 1-day VaR backtest", table, "backtest")
    show("Breach counts by Sobol seed", counts, "backtest_seeds")

    years = annual_backtest(returns, weights, seed)
    show("One-year GBM forecasts", years, "annual_backtest", digits=3)
    inside = years["actual"].between(years["low5"], years["high95"])
    print(f"Inside the 90% band: {inside.sum()} of {len(years)} years. "
          f"Below the 5% line: {(years['actual'] < years['low5']).sum()}. "
          f"Correlation of forecast median with outcome: "
          f"{years['median'].corr(years['actual']):.2f}")
    return forecasts, losses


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
    report_risk(sims, cal, args.weights, args.tickers, args.seed)

    show("Stress tests (GBM, one year)",
         run_scenarios(cal, returns, args.weights, args.seed), "stress")
    grid = var_grid(cal, args.weights, args.seed)
    show("95% VaR by volatility and correlation shock", grid, "var_grid")

    forecasts, losses = report_backtest(returns, args.weights, args.seed)

    plots.path_fan(sims["GBM"])
    plots.histograms(sims, {name: max_drawdown(s.portfolio) for name, s in sims.items()})
    plots.stress_heatmap(grid)
    plots.backtest_chart(returns.index[LOOKBACK:], forecasts, losses)
    print("\nTables and charts saved to results/")


if __name__ == "__main__":
    main()
