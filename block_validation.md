# Extreme-loss validation with historical blocks

We measure the 99th percentile of the largest loss from entry over 30 minutes.
The absolute relative error is the absolute difference divided by the observed
quantile. This is a distribution check, not an error rate for liquidation events.

## Method

Sample 30 consecutive minute log returns, preserving their order. In the fixed
version, sample from the calibration period. In the rolling version, sample from
the seven complete UTC days before each simulated day. Each eligible minute start
is equally likely and the entire block must fit inside the lookback window.
The seven-day rule is a simple modelling choice, not an estimated optimum.

For stress tests, let M denote the cumulative log return of the sampled path.
Between minute closes M is constant. At each close add the sampled return to
both M and the simulated log price x. Between closes use the dynamic liquidity
equations with recovery towards M, so that the recovery term is −κ(x−M).
This prevents applying mean reversion twice to background moves. There is no
additional independent noise. Each pair shares its background and population.
Historical prices may already include liquidations. The experiment measures the
effect of adding synthetic sales to those conditions.

## Quarterly distribution check

Each cell below is an absolute relative error. We average 20 simulated quantiles
before computing error. For 2025 Q2 and Q3, fixed models train on preceding
2025 observations. For 2025 Q4 and 2026 Q1, fixed models use January–September
2025. Rolling runs draw 48 blocks per day and update daily. Their access to
recent observations makes them a different forecasting task.

| Period | Student’s t | Fixed blocks | Rolling blocks |
|---|---:|---:|---:|
| 2025 Q2 | 10.82% | 39.17% | 3.25% |
| 2025 Q3 | 50.65% | 79.57% | 0.12% |
| 2025 Q4 | 18.73% | 4.49% | 1.83% |
| 2026 Q1 | 36.94% | 25.89% | 5.39% |

In 2025 Q4, observed loss was 1.2005%, compared with 0.9757% for Student’s t,
1.1466% for fixed blocks and 1.2225% for rolling blocks. Rolling draws reuse
earlier observations from the evaluated quarter. Good aggregate agreement is
therefore partly mechanical. The 2026 data were first examined for the fixed
block model before introducing the rolling variant. These results are exploratory.

## Next-day forecasting check

At each UTC midnight estimate a single 99th-percentile loss threshold for the
next 48 half-hours. The rolling forecast uses every overlapping 30-minute block
from the preceding seven days. The fixed historical benchmark uses non-overlapping
training windows. Score each observed loss y against the forecast q using
max(0.99(y−q), −0.01(y−q)). Lower scores are better. The benchmark here is
historical, not Student’s t.

| Period | Fixed score × 10⁶ | Rolling score × 10⁶ | Rolling exceedance |
|---|---:|---:|---:|
| 2025 Q2 | 145.93 | 123.46 | 1.19% |
| 2025 Q3 | 129.42 | 93.30 | 1.36% |
| 2025 Q4 | 156.86 | 165.94 | 1.29% |
| 2026 Q1 | 196.23 | 173.33 | 1.23% |

Rolling improves the score in three quarters. Exceedance is above the 1% target
in all four, suggesting residual underestimation of tail risk. The checks cover
background prices only. Neither liquidity parameters nor actual cascade
probabilities have been validated by the price series.

## Reproduce

    python fetch_marks.py
    python -c "from fetch_marks import fetch; [fetch(m,2026) for m in range(1,4)]"
    python block_model.py
    python -m unittest

[Quarterly metrics](results/block_validation.csv) · [Daily forecast scores](results/daily_scores.csv) ·
[Fixed stress test](results/block_sweep.csv) · [Rolling Q4 stress test](results/rolling_sweep.csv)
