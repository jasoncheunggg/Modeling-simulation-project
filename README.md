# Modeling-simulation-project

## Alvin's version — BTC liquidation cascades

This branch adds nonlinear liquidity dynamics, randomised trading scenarios,
Monte Carlo confidence intervals and paired comparisons with 15 months of BTCUSDT
mark prices. All traders and liquidation events are simulated, including those
in historical replay.

The rolling bootstrap reproduced the quarterly 99th percentile of 30-minute
losses with absolute relative errors of **1.83% in 2025 Q4** and **5.39% in
2026 Q1**. These are aggregate price statistics. Daily forecasting scores
improved in three of four quarters. Actual exchange liquidation rates remain
unverified.

![Synthetic and historical backgrounds](results/market_comparison.png)

### Quick start

Use a Python environment with the packages in requirements.txt. The first
download covers 2025 and the second adds January–March 2026. Raw archives are
excluded from Git. The scripts check them against the supplied SHA-256 files.

    python -m pip install -r requirements.txt
    python fetch_marks.py
    python -c "from fetch_marks import fetch; [fetch(m,2026) for m in range(1,4)]"
    python -m unittest
    python compare_markets.py
    python plot_comparison.py
    python liquidation_ci.py

### Experiment notes


[Randomisation, verification and validation](model_evaluation.md) includes the three-trader experiment, controlled comparisons, tests and holdout results.

[Nonlinear ODE extension](dynamic_liquidity.md) covers dynamic liquidity, stability and numerical verification.

[Historical blocks and daily forecast validation](block_validation.md) compares fixed and rolling backgrounds.

[Synthetic markets versus historical BTC replay](market_comparison.md) compares paired outcomes and uncertainty.

## Main experiment — volatility-calibrated synthetic market

From this directory with Python, NumPy, pandas and Matplotlib installed, run:

    python fetch_marks.py
    python calibrated.py
    python plot_results.py
    python -m unittest

The downloader reuses local archives. Binance [public data](https://github.com/binance/binance-public-data)
and [monthly USD-M mark prices](https://data.binance.vision/?prefix=data/futures/um/monthly/markPriceKlines/BTCUSDT/1m/)
are the source. Each month is checked against its SHA-256 file, then all minute timestamps
and prices are checked. The BTCUSDT perpetual mark price is relevant to
[liquidation triggers](https://www.binance.com/en-AE/support/faq/detail/360033525271).
Only price volatility is fitted. No account histories, volume or order book calibration are assumed.

### Design

* Calculate 525,600 log returns using the first open then consecutive minute closes.
  Label minutes by open time (UTC). Use Jan–Sep (273 days) for calibration.
  The 10th, 50th and 90th percentiles of daily sample standard deviations of minute
  returns define low, medium and high volatility. These are scenarios, not forecasts.
* Simulate 30 minutes from log price zero. Each step updates log price by
  -kappa * log_price * dt + sigma * dW - lambda * sold. Gaussian increments
  have variance dt. Sell backlog times (1-exp(-mu*dt)), then add each newly
  liquidated long's position once. No historical returns enter the simulated path.
  The assumed kappa of 0.01005 per minute transfers a per-step value to a new
  timescale. Other defaults are lambda=1, mu=1/min, dt=0.05 min, initial price
  and fair value 1, 1,000 equal long positions totalling 0.2, leverage uniform
  from 2 to 20 and maintenance margin 0.005. Entry price is 1.
* Run 2,000 independent populations and Brownian paths per scenario (seed 202512).
  Reuse random inputs across scenarios and within each on/off pair.
  Loss is the maximum fractional decline from entry including time zero.
  Cascade means on-loss / off-loss > 1.5, excluding zero denominators.
  Wilson intervals quantify Monte Carlo uncertainty conditional on assumptions.
  The no-sale scenario is a noise control. Sale sizes have no BTC or USD conversion.
* Evaluate baseline dynamics separately with no sale or forced selling, resetting
  at each half hour. Use all training daily sigmas, 48 independent windows each,
  seed 202513. Aggregate Gaussian substeps analytically to one-minute observations.
  Compare with 4,416 disjoint Oct–Dec windows at the same frequency. This tests
  price statistics only. The historical record may contain actual liquidations.
  Relative error = model / held-out statistic - 1.

### Results and limits

![Calibration and stress tests](results/overview.png)

* [Sweep](results/sweep.csv) and [daily estimates](results/daily.csv).
  At 0.048, cascade shares increase from 27.80% to 44.30% to 59.45%.
  At 0.050 the order reverses (99.60%, 95.25%, 90.00%). Noise can also
  prevent threshold crossings. The first tested sale above 50% is 0.049
  in low and medium volatility and 0.048 in high volatility.
* [Validation](results/validation.csv). Minute volatility is 9.8% below
  held-out data. The 99th percentile of half-hour loss is 0.976% versus
  1.201% held out and 1.176% in training. The Gaussian model understates
  extreme losses even relative to training. This is not a measured error
  rate for real liquidation probabilities.
* [Sensitivity](results/sensitivity.csv). Vary one parameter at a time
  at sale 0.047 and median volatility. Removing recovery raises the cascade
  share from 15.95% to 92.40%. Leverage and impact also change results sharply.
* [Step check](results/convergence.csv). Couple coarse increments by summing
  pairs of fine increments. Across five median-volatility sale sizes, halving
  dt from 0.05 to 0.025 changes probabilities by at most 0.4 percentage points.
  This local check does not establish convergence for all parameter settings.


## Supplementary February replay

Run `python replay.py` with NumPy, pandas and Matplotlib. Run `python -m unittest` for checks.
The original demo remains available via `python cascade_loop.py`.

The default input is Binance USD-M BTCUSDT mark price, February 2025 UTC.
Download the archive and its .CHECKSUM from
https://data.binance.vision/data/futures/um/monthly/markPriceKlines/BTCUSDT/1m/BTCUSDT-1m-2025-02.zip
and prefix both local names with mark-. The script checks SHA-256 and minute coverage.
For the trade-price comparison (trade_summary.csv), use the same URL with klines
in place of markPriceKlines and remove mark- from ARCHIVE in replay.py.
Save the default outputs separately before rerunning.

Each of 1,344 disjoint 30-minute windows starts at unit price with a fresh synthetic
population (seed = window index). Each sale size uses the same windows and populations.
One model unit of time is assumed to be one minute. The backlog decays at rate 1/min.
The first return uses the first open and close of the month, then close-to-close.
Observed returns enter at minute ends. The model evaluates liquidation thresholds
every 0.01 minute, with no observed intraminute price path. No additional OU term is used.

runs.csv records maximum loss from entry with and without liquidation feedback.
summary.csv gives means and the share with loss ratio > 1.5 among positive baseline
losses. Zero baseline losses have undefined ratios. The no-sale row is a control.
The sample shares describe one month, with no independence assumption or confidence intervals.

Historical moves may already include liquidations. The experiment measures incremental
simulated feedback under historical market conditions. It cannot identify actual forced sales.
Leverage, equal position sizes, maintenance margin, impact and selling speed remain
assumptions. Sale size is in model units, with no conversion to BTC or USD.

## Student’s t innovations

Run `python student.py` after fetching marks. This extension requires SciPy in
addition to NumPy and pandas. It preserves Gaussian outputs and writes separate
[validation](results/student_validation.csv), [replicates](results/student_repeats.csv),
[stress tests](results/student_sweep.csv) and [step checks](results/student_convergence.csv).

Fit a zero-centred, unit-variance Student distribution by maximum likelihood to
Jan–Sep minute log returns divided by their own UTC day's sample standard deviation.
The fitted degrees of freedom are 3.63359 (bounds 2.01 to 200). A minute shares
one independent scale sqrt((df-2)/U), U chi-squared with df degrees of freedom,
across its Gaussian substeps. This preserves variance and the minute innovation law
when refining the time grid. Scales are independent between minutes, so the model
does not capture persistent bursts of within-day volatility.

Validation averages 20 paired runs using seeds 202513 through 202532 and identical
Gaussian draws for both models. The original validation.csv is the first Gaussian
run. Each estimate uses 13,104 simulated half-hours. The same 4,416 Oct–Dec
windows are used throughout. They were previously examined for the Gaussian
baseline, so this is a comparative holdout check, not a fresh confirmatory test.
Errors are model mean / observed - 1. The delta columns give approximate paired
95% intervals for the mean Student minus Gaussian statistic in raw units, covering
simulation randomness only. q001 and q999 are the 0.1st and 99.9th percentiles.

Absolute relative errors shrink at all four minute quantiles. At the outer 0.1%
tails the Student model now overshoots historical magnitudes. For the 99th
percentile of half-hour losses, mean estimates are 0.974% (Gaussian) and
0.976% (Student) versus 1.201% observed. The paired interval spans zero.
Neither model establishes the true frequency of real-world liquidation cascades.
The separate Student sweep uses 2,000 trials per scenario. Halving dt changes
the five checked probabilities by at most 0.65 percentage points.
