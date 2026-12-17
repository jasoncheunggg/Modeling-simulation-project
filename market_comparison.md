# Synthetic markets and historical BTC replay

## Paired design

We ask how much the simulated response to the same sale changes when historical
prices replace synthetic background movements. We use every non-overlapping UTC
half-hour in 2025 Q4 (4,416 windows) and 2026 Q1 (4,320). Each window starts
with fresh traders at a normalised entry price of one. The historical sequence is
preserved within the quarter, with no resampling for the point estimates. This
differs from the earlier rolling simulation with 5,000 randomly selected blocks.

* **Gaussian and Student.** Generate Ornstein–Uhlenbeck backgrounds at minute
  closes. Assign one daily volatility per simulated day by taking evenly spaced
  quantiles of January–September 2025 daily volatilities and randomly permuting
  them. The Student model uses fitted degrees of freedom and the same Gaussian
  draws. No evaluation-period returns enter these two generators.
* **BTC.** Replay minute log returns of [Binance BTCUSDT mark prices](https://data.binance.vision/?prefix=data/futures/um/monthly/markPriceKlines/BTCUSDT/1m/).
* **Matched.** Reuse the Gaussian draws with each evaluation day's realised
  volatility. This diagnostic uses information unavailable at the start of the
  day and is unsuitable for forecasting.

The same 1,000 synthetic traders per pair, initial sale, dynamic depth parameters
(α = 4, ρ = 0.5/min), time step (0.05 min) and feedback rules apply to all four
backgrounds. Prices follow each background at minute closes with recovery of
incremental impact between closes. We switch feedback on and off in each window.
Loss is the largest fall from entry. A cascade requires loss with feedback to
exceed 1.5 times loss without feedback, excluding zero denominators. Liquidation
rate includes every window. Historical returns can already contain liquidation
effects. The replay tests additional selling under observed price conditions.
No exchange liquidation records are used.

## Findings

![Comparison](results/market_comparison.png)

At sale 0.044, the BTC replay exceeds the Gaussian mean liquidation rate by
3.25 percentage points in 2025 Q4 (95% interval 0.67 to 5.81) and 5.59 points
in 2026 Q1 (1.59 to 9.80). At 0.050 the gaps are under 0.2 points in magnitude.
The first tested sale with cascade probability above 50% is 0.0455 in all four
backgrounds in both quarters. This grid result does not identify a precise threshold.

In 2026 Q1 at sale 0.044, matching daily volatility moves the Gaussian liquidation
rate from 8.95% to 16.33%, compared with 14.54% for replay. Matching volatility
narrows the absolute gap but overshoots. The historical background alone has
a 99th percentile half-hour loss of 1.547%, versus 0.960% for Gaussian and 1.109%
for matched Gaussian. Volatility differences explain part of the observed pattern.
Path ordering and tails may also matter. This comparison cannot isolate their causes.

Pointwise percentile intervals use 3,000 paired circular block resamples of seven
consecutive days. Each draw uses identical day indices across markets and retains
all 48 windows per day. The short quarters, chosen block length, and multiple sale
sizes make these exploratory intervals. They exclude parameter uncertainty.

Run the [price downloads](block_validation.md) first, then run
`python compare_markets.py`, `python plot_comparison.py` and `python -m unittest`.
[Paired results](results/market_comparison.csv) report fractional units.
[Background diagnostics](results/market_backgrounds.csv) exclude hypothetical sales.
