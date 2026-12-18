# backScratch

A volatility-forecasting and backtesting stack for SPY, built from scratch in Python.

It computes daily realized variance from 5-minute intraday bars, forecasts next-day variance with the **HAR-RV** model (Corsi, 2009) and its jump-robust variants, and then trades a **volatility-targeted long SPY strategy** on those forecasts in a walk-forward backtester with transaction costs, financing costs and no look-ahead.

## Highlights

- **Realized volatility estimators.** Realized variance (RV), bipower variation (BV, Barndorff-Nielsen & Shephard, 2004), and a continuous/jump split of RV.
- **Three forecasting models.** HAR-RV, HAR on bipower variation, and HAR-RV-CJ (Andersen, Bollerslev & Diebold, 2007), all fit by OLS with `statsmodels`.
- **Walk-forward evaluation.** Coefficients are re-estimated on a rolling window and every forecast only uses data available before the forecast date. Forecasts are scored with MSE and QLIKE against random-walk and AR(1) baselines.
- **Vol-targeting backtester.** Position size scales inversely with forecast volatility, with a leverage cap, a rebalance band to avoid trading on noise, per-trade transaction costs, and cash/borrow interest.
- **Point-in-time rates.** Cash, borrow and risk-free rates come from the 3-month T-bill yield (`DGS3MO`), optionally pulled from ALFRED vintages so the backtest only sees rates as they were known at the time.
- **Clean separation.** Data loading, volatility estimators, the model, signal logic, portfolio accounting and the event loop each live in their own module, so a sizing rule or estimator can be swapped without touching the rest.

## Models

Daily measures are built from 5-minute log returns $r_{t,i}$ within day $t$:

$$
RV_t = \sum_i r_{t,i}^2, \qquad
BV_t = \frac{\pi}{2} \sum_i |r_{t,i}|\,|r_{t,i-1}|, \qquad
J_t = \max(RV_t - BV_t,\ 0), \qquad
C_t = RV_t - J_t
$$

**HAR-RV** regresses today's variance on yesterday's value and its weekly (5-day) and monthly (22-day) averages:

$$
RV_t = \beta_0 + \beta_d\, RV_{t-1} + \beta_w\, \overline{RV}_{t-5:t-1} + \beta_m\, \overline{RV}_{t-22:t-1} + \varepsilon_t
$$

The same regression can be run on $\log RV$, $BV$ or $\log BV$.

**HAR-RV-CJ** keeps $RV_t$ as the target but splits the regressors into continuous ($C$) and jump ($J$) parts, each at daily, weekly and monthly horizons.

## Strategy

At each trading day the backtester:

1. Forecasts the day's variance $\hat{\sigma}^2$ with HAR-RV, using realized variance only through the previous day.
2. Sets a target weight in SPY of

$$
w = \min\left(\frac{\sigma_{\text{target}}}{\sqrt{252\,\hat{\sigma}^2}},\ w_{\max}\right)
$$

3. Rebalances only if the target has moved at least `rebalance_band` (default 0.3) from the current weight.
4. Pays transaction costs on the traded notional (default 0.945 bps).
5. Accrues interest: cash earns the T-bill rate minus 1.5%, and borrowed money for leverage costs the T-bill rate plus 1.5%.
6. Re-estimates the HAR coefficients on the first trading day of each week over a rolling `train_years` window.

`lib/backtester/metrics.py` then reports Sharpe ratio, Sortino ratio and maximum drawdown.

## Results

**Forecasts.** Out-of-sample one-day-ahead forecasts over 637 days, from `oos_results.txt`. "RW" is a random walk that predicts today's value for tomorrow, and the last column is the percentage reduction in MSE versus that baseline:

| Target | HAR MSE | RW MSE | HAR $R^2$ | RW $R^2$ | HAR vs RW |
| --- | --- | --- | --- | --- | --- |
| RV | 1.237e-08 | 7.454e-09 | -0.049 | 0.368 | -65.9% |
| log RV | 0.5945 | 0.6889 | 0.529 | 0.454 | +13.7% |
| BV | 1.531e-08 | 7.145e-09 | -0.411 | 0.342 | -114.3% |
| log BV | 0.6103 | 0.6983 | 0.527 | 0.459 | +12.6% |
| CJ | 6.887e-09 | 7.454e-09 | 0.416 | 0.368 | +7.6% |

The log-scale models and HAR-RV-CJ beat the random walk, while plain HAR on raw RV and raw BV does not. In `notebooks/simple_result_visualizer.ipynb`, the log-RV HAR model also has a lower mean QLIKE than an AR(1) model fit to the same series (0.345 vs 0.431).

**Backtest.** Over an 8-year window, the vol-targeted strategy compared with buy-and-hold SPY as follows. These figures come from my own full backtest run; the results file for that run is not stored in this repository.

| Metric | Vol-targeted strategy | Buy-and-hold SPY |
| --- | --- | --- |
| Sharpe ratio | 0.66 | 0.55 |
| Sortino ratio | 0.90 | n/a |
| Max drawdown | 22.5% | 34.2% |

`scratch_backtest_2017_2019.csv` is a saved daily equity curve from a backtest run (weight, forecast, cash, shares, equity, P&L and drawdown per day).

## Getting started

Requirements: Python 3.10+, an [Alpaca](https://alpaca.markets/) account for intraday bars, and a [FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html) for interest rates.

```bash
git clone https://github.com/S-h-a-r-v-i-l/backScratch.git
cd backScratch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
mkdir -p data/results
```

Create a `.env` file in the repository root:

```bash
ALPACA_API_KEY=your_key
ALPACA_SECRET_KEY=your_secret
FRED_API_KEY=your_fred_key
target_vol=0.15      # annualized volatility target
max_leverage=2.0     # cap on SPY weight
```

The values for `target_vol` and `max_leverage` above are examples, not tuned settings.

## Usage

Run everything from the repository root, since downloaded bars are cached to `data/processed/` as Parquet files.

```python
from lib.backtester.engine import run_backtest
from lib.backtester.portfolio import Portfolio
from lib.backtester.metrics import sharpe_ratio, sortino_ratio, max_drawdown

portfolio = Portfolio(cash=100_000, shares=0, equity=100_000,
                      peak_equity=100_000, cumulative_pnl=0)

history = run_backtest(
    portfolio,
    train_years=2,
    start="2019-01-01",
    end="2024-12-31",
    rate_vintage_date="2025-01-15",          # ALFRED vintage; omit for latest FRED data
    results_path="data/results/backtest.parquet",
)

returns = history["equity"].pct_change().dropna()
rf = history["risk_free_rate"].iloc[1:]
print(sharpe_ratio(returns, rf), sortino_ratio(returns, rf), max_drawdown(history["equity"]))
```

The walk-forward forecast evaluations (the source of the results above) are in `tests/test_har_rv.py` and can be run with `python -m tests.test_har_rv`. They save per-day predictions to `data/results/`, which the notebooks in `notebooks/` load to plot predicted vs actual variance and compare models.

Unit tests for the engine (no look-ahead, P&L accounting, transaction costs, data gaps) and the performance metrics run with pytest:

```bash
python -m pytest tests/test_engine.py tests/test_metrics.py
```

## Project structure

```
lib/
├── models/
│   ├── realized_vol.py   # RV, bipower variation, jump and continuous components, HAR features
│   └── har_rv.py         # HAR-RV and HAR-RV-CJ fitting, rolling re-estimation, forecasts
├── backtester/
│   ├── engine.py         # walk-forward event loop
│   ├── signals.py        # forecast -> target weight (vol targeting)
│   ├── portfolio.py      # cash, shares, equity, leverage, interest, drawdown
│   └── metrics.py        # Sharpe, Sortino, max drawdown
└── utils/
    └── data_utils.py     # Alpaca bars, FRED/ALFRED rates, Parquet caching
notebooks/                # forecast plots and model comparisons
tests/                    # engine and metric tests, HAR walk-forward evaluation
oos_results.txt           # out-of-sample forecast comparison
```

## References

- F. Corsi, "A Simple Approximate Long-Memory Model of Realized Volatility," *Journal of Financial Econometrics*, 2009.
- O. E. Barndorff-Nielsen and N. Shephard, "Power and Bipower Variation with Stochastic Volatility and Jumps," *Journal of Financial Econometrics*, 2004.
- T. G. Andersen, T. Bollerslev and F. X. Diebold, "Roughing It Up: Including Jump Components in the Measurement, Modeling, and Forecasting of Return Volatility," *Review of Economics and Statistics*, 2007.
