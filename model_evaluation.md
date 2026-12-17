# Randomisation, verification and validation

## 1. Randomisation in the simplified scenario

We study whether a fixed initial sale can trigger further selling by leveraged traders.
All positions are long. Traders enter at a normalised price of one, cannot add margin
and exit once their liquidation threshold is reached. Holding the initial sale fixed
lets us measure how outcomes vary under the same shock.

### Three-trader illustration

In the deterministic example, A, B and C have log-price thresholds of −0.05, −0.11
and −0.30. Each holds 0.02 units. An initial sale of 0.10 triggers A in minute 1
and B in minute 3. To test whether that sequence depends on the assumed traders,
we introduce three independent sources of variation.

| Input | Sampling rule | Reason |
|---|---|---|
| Liquidation thresholds | Multiply each original threshold by an independent uniform draw from 0.9 to 1.1 | Represent differences in margin buffers |
| Position sizes | Draw three uniform weights from 0.5 to 1.5 and rescale them to sum to 0.06 | Vary the amount each trader sells while fixing total exposure |
| Price movements | Add an independent zero-mean Gaussian log return each minute, with standard deviation 0.000488 | Represent background fluctuations at the median training-day volatility |

The uniform ranges are illustrative assumptions. The noise scale comes from BTCUSDT
mark prices. Across 2,000 five-minute trials with seed 202512, one trader was liquidated
in 290 trials (14.5%) and two in 1,710 (85.5%). These counts describe liquidation events.
The main experiment uses a separate price-amplification criterion.

### Which random input matters in the main model?

With 1,000 traders we keep positions equal at 0.0002 each. We compare fixed leverage
at the midpoints of 1,000 equal intervals between 2 and 20 with independent uniform
draws over the same range. We also switch Gaussian price noise on and off. Each
stochastic condition uses 2,000 trials. Within each trial the feedback-on and
feedback-off paths share the same traders and shocks. The seed fixes the sequence
of random draws for reproducibility while each trial receives fresh draws.

We measure loss as the largest fractional decline from entry over 30 minutes.
A cascade occurs when loss with feedback exceeds 1.5 times loss without feedback.
We exclude ratios with zero baseline loss. All trials below have positive baseline loss.

| Leverage | Background noise | Cascades at sale 0.048 | 95% Wilson interval |
|---|---|---:|---:|
| Fixed | Off | No cascade in the single deterministic run | — |
| Random | Off | 0 / 2,000 (0%) | 0–0.19% |
| Fixed | On | 909 / 2,000 (45.45%) | 43.28–47.64% |
| Random | On | 886 / 2,000 (44.30%) | 42.14–46.49% |

Near this sale size, background shocks can push the price across a liquidation
threshold. Random leverage alone produced no cascades here. The result depends on
the chosen sale size and volatility. The intervals measure Monte Carlo sampling
uncertainty conditional on the assumptions.

## 2. Verification — does the code implement the equations?

We use cases where the expected outcome can be derived independently.

* **First step and event order.** With a selling rate of one per minute and a
  one-minute step, the first sale is 0.1 × (1 − exp(−1)) = 0.063212. Log price
  reaches −0.063212, crossing only A's threshold. A adds 0.02 to the remaining
  backlog, giving 0.056788. The trace matches these values and triggers B only
  in step three. Tests also check that nobody sells twice and that cumulative
  sales plus outstanding backlog equal the initial sale plus liquidated positions.
* **Analytical solution.** With noise and recovery off, unleveraged traders
  cannot be liquidated at positive prices. The backlog is Q₀ exp(−μt), so
  log price is −λQ₀(1 − exp(−μt)). For Q₀ = 0.10, μ = 1 and t = 30,
  simulated losses at λ = 0.5, 1 and 2 were 4.8771%, 9.5163% and 18.1269%.
  The maximum absolute discrepancy in fractional loss was below 10⁻¹⁵.
  All three controls produced zero liquidations.
* **Independent implementation.** A direct loop checks every trader at each step.
  The optimised solver matches its liquidation counts and losses on the tested paths.
* **Time-step sensitivity.** We sum pairs of fine increments to preserve the same
  random paths at both resolutions. Halving the step from 0.05 to 0.025 minutes
  changed cascade estimates by at most 0.40 percentage points for Gaussian noise
  and 0.65 for Student’s t noise across five sale sizes at median volatility.
  This supports numerical stability within the tested range.

## 3. Validation — how closely does the model match BTC prices?

We calibrated volatility on January–September 2025 and compared simulations with
4,416 non-overlapping 30-minute windows from October–December. Data come from
[Binance BTCUSDT perpetual mark prices](https://data.binance.vision/?prefix=data/futures/um/monthly/markPriceKlines/BTCUSDT/1m/).
We omitted the initial sale and forced selling to isolate background price dynamics.
Each model estimate averages 20 runs of 13,104 simulated windows. Both models
share Gaussian draws. Student’s t uses a fitted 3.63 degrees of freedom. We reused
the same evaluation quarter after examining Gaussian results, so the comparison
is exploratory.

| Statistic | Observed | Gaussian | Student’s t |
|---|---:|---:|---:|
| Minute return standard deviation | 0.0681% | 0.0614% | 0.0615% |
| 1st percentile of minute returns | −0.1859% | −0.1687% | −0.1725% |
| 99th percentile of minute returns | 0.1857% | 0.1681% | 0.1723% |
| 99th percentile of 30-minute loss | 1.2005% | 0.9739% | 0.9757% |

The Student’s t model improves the two minute-return quantiles, but still
underestimates the 99th percentile of 30-minute loss by 18.73% relative to the
observed value. The paired 95% Monte Carlo interval for the change in this loss
statistic spans zero (−0.0073 to +0.0108 percentage points).

**Scope of validation.** These checks support using the model for controlled
comparisons of hypothetical shocks. The price series cannot identify individual
leverage, forced-sale quantities or the counterfactual price without liquidations.
Consequently, the simulated 44.30% is a conditional scenario result. Estimating
real cascade frequencies would require independent liquidation records, a matching
event definition and a way to estimate the no-feedback price path.

## Reproduction and evidence

Run the following from the project folder with NumPy, pandas, Matplotlib and SciPy.

    python fetch_marks.py
    python calibrated.py
    python student.py
    python three_traders.py
    python model_checks.py
    python -m unittest

[Randomisation](results/randomisation.csv) · [Analytical checks](results/verification.csv) ·
[Gaussian step check](results/convergence.csv) · [Student step check](results/student_convergence.csv) ·
[Validation](results/student_validation.csv)

## Mean liquidation rate and 95% confidence intervals

For each initial sale, we simulate 5,000 independent draws of traders and historical
background paths using the Q4 2025 rolling design (seed 202512). Each 30-minute
trial contains 1,000 traders. We use dynamic liquidity with depletion 4 and recovery
0.5 per minute, and a 0.05-minute time step. We reuse paired draws across sale sizes.

Let $L_i$ be the number liquidated in trial $i$ with feedback enabled and
$R_i=L_i/1000$. All trials contribute, including those with zero liquidations
or an undefined amplification ratio. Because traders share a price path and can
trigger one another's liquidation, each trial supplies one observation.

$$
\bar R=\frac{1}{n}\sum_{i=1}^n R_i,\qquad
s_R^2=\frac{1}{n-1}\sum_{i=1}^n(R_i-\bar R)^2,\qquad
CI_{95\%}=\bar R\pm t_{0.975,n-1}\frac{s_R}{\sqrt n}.
$$

| Initial sale | Mean liquidation rate | Pointwise 95% CI |
|---:|---:|---:|
| 0.044 | 10.71% | 9.93–11.50% |
| 0.045 | 26.12% | 25.03–27.22% |
| 0.046 | 66.53% | 65.53–67.52% |
| 0.047 | 82.42% | 81.93–82.92% |

![Mean liquidation rates and error bars](results/liquidation_ci.png)

The largest increase on the tested grid occurs between 0.045 and 0.046.
The intervals quantify Monte Carlo precision conditional on the historical sample
and model assumptions. They do not cover uncertainty about real exchange accounts.
The t approximation may be poor for rare events such as the zero-sale control,
which is included only in the CSV. Endpoints are bounded to [0,1]. Intervals are
left blank if fewer than two trials or zero sample variance prevent estimation.

Run `python liquidation_ci.py` to reproduce the [5,000-trial results](results/liquidation_ci.csv).
The earlier 2,000-trial sweeps remain separate. The Wilson intervals in those
sweeps describe the probability of a cascade, a different outcome.
