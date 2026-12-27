# Monte Carlo Stock Price Simulation & Portfolio Risk Analysis

This project simulates one year of returns for a five-stock portfolio, measures its risk,
stresses it, and then checks whether the risk forecasts would have worked in the past.

Portfolio: AAPL, JPM, XOM, JNJ, WMT, equal weight, buy and hold.
Calibration window: 2021-12-17 to 2026-12-24 (1,260 trading days).
Every number below comes from `python run.py` with seed 42 on prices downloaded through
2026-12-24.

## Results

**1. The normal model understates extreme daily losses.** Over 6,285 one-day forecasts
(2002-01-03 to 2026-12-24), a 99% VaR should be breached about 63 times. GBM was breached
133 times.

| Model | 99% breaches (63 expected) | Kupiec p | Independence p | Loss / forecast ES |
|---|---|---|---|---|
| GBM | 133 | <0.001 | <0.001 | 1.29 |
| EWMA volatility, normal shocks | 117 | <0.001 | 0.029 | 1.14 |
| Student-t | 103 | <0.001 | <0.001 | 1.10 |
| Historical simulation | 87 | 0.004 | <0.001 | 1.04 |
| Filtered historical simulation | 74 | 0.169 | 0.002 | 0.93 |

Kupiec tests the number of breaches. The independence test (Christoffersen) checks whether
they cluster. A small p-value rejects the model. The last column is the average loss on
breach days divided by the average Expected Shortfall forecast for those days. Above 1 means
losses were worse than forecast.

**No model passes both tests at 99%.** Filtered historical simulation has the right number of
breaches, but they still cluster. At 95%, it and the EWMA model pass both tests. The other
three fail independence at both levels.

![Backtest](results/backtest.png)

**2. The drift assumption matters more than the choice of model.** One-year 95% VaR is 5.2%
with historical drift and 22.1% with zero drift. Switching from normal to Student-t shocks
moves it from 5.2% to 5.4%.

| One year | GBM | Student-t | Bootstrap | GBM, 4% drift | GBM, zero drift |
|---|---|---|---|---|---|
| Mean return | 21.9% | 21.9% | 21.6% | 4.1% | 0.0% |
| Median return | 20.5% | 20.5% | 20.7% | 2.9% | -1.1% |
| Probability of loss | 10.2% | 10.0% | 7.1% | 42.5% | 52.9% |
| 95% VaR | 5.2% | 5.4% | 2.4% | 18.9% | 22.1% |
| 99% VaR | 14.1% | 14.2% | 11.1% | 26.5% | 29.4% |
| 95% Expected Shortfall | 10.8% | 10.7% | 7.7% | 23.7% | 26.7% |
| Mean maximum drawdown | 10.9% | 10.7% | 10.8% | 14.8% | 16.1% |
| 95th percentile drawdown | 18.7% | 18.6% | 18.1% | 25.7% | 27.8% |

The Monte Carlo standard error of the 95% VaR is about 0.1 percentage points. The drift error
is far larger: AAPL's drift estimate is 18.3% with a standard error of 12.4%. Do not read
the 5.2% figure as a forecast. It assumes the last five years repeat.

![Histograms](results/histograms.png)
![Path fan](results/path_fan.png)

**3. Volatility and correlation shocks compound.** Drift is fixed and all scenarios share the
same random numbers.

| Scenario (GBM) | Portfolio volatility | 95% VaR | 95% ES |
|---|---|---|---|
| Base | 14.7% | 5.2% | 10.8% |
| Correlations halfway to 1 | 19.9% | 13.6% | 20.4% |
| Volatility x1.5 | 22.0% | 17.2% | 24.2% |
| Volatility x2 | 29.4% | 28.3% | 36.1% |
| Volatility x1.5 and correlations | 29.9% | 28.3% | 36.4% |
| Volatility x2 and correlations | 39.8% | 41.1% | 49.6% |
| Sep 2008 to Mar 2009 | 55.6% | 53.6% | 61.2% |
| Feb to Apr 2020 | 58.9% | 59.7% | 67.1% |

![Stress heatmap](results/stress_heatmap.png)

**4. AAPL is 20% of the money and 36% of the tail risk.** It adds 3.9 points of the 10.8% ES
under GBM. WMT adds the least, 1.2 points.

**5. One-year GBM bands held up, but the drift forecast had no skill.** In 21 non-overlapping
years, 20 outcomes fell inside the 90% band. The miss was the year starting December 2007: the
portfolio lost 18.0% against a 5th percentile of -1.8%. The correlation between the forecast
median and the outcome was -0.38. With only 21 years, this test is weak.

## Method

**Data.** Adjusted closes from Yahoo Finance since 2000. Only dates where every stock traded
are kept. Nothing is forward-filled.

**Calibration.** Volatility and correlation come from daily log returns. Annual drift is
`mu = annual log mean + sigma^2 / 2`. Its standard error is `sigma / sqrt(years)`. The
Student-t degrees of freedom are fitted by maximum likelihood, holding the mean and covariance
at their sample values. The fit gives 4.75.

**Simulation.** 50,000 paths of 252 days for each model:

- GBM: `S_t = S_0 exp((mu - sigma^2/2) t + sigma W_t)`, the exact solution. Cholesky factors
  create the correlation. Antithetic pairs reduce noise.
- Student-t: fat-tailed shocks scaled to the same covariance as GBM.
- Block bootstrap: joins 21-day blocks of real returns, same dates for all stocks.

**Risk.** Loss is `1 - final value / start value`. VaR is a quantile of loss. ES is the mean
loss beyond VaR. An asset's ES contribution is its own mean loss on those same paths, so the
contributions sum to the total.

**Stress.** Correlations move by `C' = (1-k) C + k * ones`. This is an average of two valid
matrices, so it stays valid. Crisis replays use the volatility and correlation of the period
and keep today's drift.

**Backtest.** Each forecast uses only the previous 500 days. EWMA volatility uses only past
returns. GBM and Student-t use 16,384 Sobol points. With 4,096 points, Student-t breach counts
moved too much between seeds, so I raised it. Counts at 99% across three seeds are now 133,
134, 134 for GBM and 103, 106, 104 for Student-t.

## How to run

Tested with Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
python -m pytest
```

Options:

```bash
python run.py --tickers MSFT KO CVX --weights 0.5 0.3 0.2
```

Prices are not included in this repo. The first run downloads them from Yahoo Finance and saves
them in `data/`, so your numbers may differ slightly from the ones above. `--refresh` downloads
them again.
Tables and charts are written to `results/`.

| File | Job |
|---|---|
| `mcrisk/data.py` | download, cache, clean |
| `mcrisk/calibration.py` | volatility, correlation, drift, degrees of freedom |
| `mcrisk/simulation.py` | the three path models |
| `mcrisk/risk.py` | VaR, ES, drawdown, contributions |
| `mcrisk/stress.py` | scenarios and VaR grid |
| `mcrisk/backtest.py` | rolling and annual backtests |
| `mcrisk/plots.py` | charts |

## Limits

- **Survivorship bias.** I picked companies that are large today. Firms that failed since 2000
  are missing. This raises the drift and makes the backtests look better than they should.
- **Drift is barely known.** Three of the five 95% intervals for drift include zero.
- **Constant volatility.** GBM and Student-t paths have no volatility clustering. The backtest
  shows this is a real problem: their VaR reacts too slowly when markets turn.
- **The Student-t model barely changes one-year VaR.** Independent daily shocks average out
  over 252 days. Its value is at short horizons. It also uses one tail parameter for all
  stocks.
- **The mean of a Student-t price is infinite in theory,** because `exp(x)` grows faster than the
  tail decays. The simulated mean return is a finite-sample number. VaR and ES are not
  affected, since a loss cannot exceed 100%.
- **The bootstrap can only replay its own five years.** The narrow peaks in its drawdown
  histogram are the same few selloffs, such as April 2025, drawn again and again.
- **Crisis replays are severe.** They hold crisis volatility for a full year. Real crises
  faded sooner.
- **The five backtest models are not independent tests.** They share the same returns, and
  I ran many tests, so a single p-value near 0.05 means little.
- **Not modelled:** trading costs, taxes, liquidity, position changes.
