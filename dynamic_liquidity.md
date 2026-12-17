# Dynamic liquidity and liquidation cascades

**Research question.** How does the speed at which liquidity returns after a sale
change the initial sale needed to trigger a cascade?

## From fixed impact to a nonlinear system

Let $x=\log(P/V)$ denote log price relative to fair value, $B$ the unexecuted
sell volume and $D$ the fraction of normal market depth currently available.
One unit of time is one minute. Initially $(x,B,D)=(0,Q_0,1)$.
Between liquidation events, the deterministic equations are

$$
\begin{aligned}
\dot B &= -\mu B,\\
\dot D &= \rho(1-D)-\alpha\mu BD,\\
\dot x &= -\kappa x-\lambda\mu B/D.
\end{aligned}
$$

The execution rate is $\mu B$. A unit sold consumes a fraction of remaining
depth, governed by $\alpha$ (inverse volume). Liquidity replenishes at rate
$\rho$ per minute. If depth halves, the same sale has twice the instantaneous
price impact. The product $BD$ and ratio $B/D$ make the system nonlinear.
These are modelling assumptions. There is no order book calibration.

At the first crossing of $x_i=\log[(1-1/L_i)/(1-m)]$ for a live trader,
add the trader's position to the backlog. For simultaneous crossings,

$$
B(t^+)=B(t^-)+\sum_{i\text{ newly liquidated}} q_i .
$$

Remove those traders from subsequent checks. The coupling back from price to
selling occurs through these jumps. Without jumps, the smooth system is triangular.
In stochastic experiments replace the last ODE with
$dx=(-\kappa x-\lambda\mu B/D)dt+s\,dW_t$.
We keep the deterministic system for analysis and use paired stochastic paths for
the cascade experiments.

## Equilibrium and stability

For positive $\mu,\rho,\kappa$, the continuous states at rest are
$(B,D,x)=(0,1,0)$. The Jacobian in that variable order is

$$
J=\begin{pmatrix}
-\mu&0&0\\
-\alpha\mu&-\rho&0\\
-\lambda&0&-\kappa
\end{pmatrix}.
$$

Its eigenvalues are $-\mu,-\rho,-\kappa$. The deterministic equilibrium
is locally asymptotically stable between events. This does not prevent a large
temporary decline when liquidation jumps repeatedly increase the backlog.
For nonnegative backlog the depth derivative at zero is positive and at one
is nonpositive, so a path starting at one stays in $(0,1]$.

## Numerical method and verification

For step size $h$, compute $v=B(1-e^{-\mu h})$. Apply half a recovery step
$D_* = 1+(D-1)e^{-\rho h/2}$. During execution, integrating
$dD/dv=-\alpha D$ gives $D_{**}=D_* e^{-\alpha v}$ and cumulative
price impact $I=\lambda(e^{\alpha v}-1)/(\alpha D_*)$.
Apply the second half of recovery to $D_{**}$. Update price using
$x_{n+1}=(1-\kappa h)x_n-I+s\sqrt{h}Z_n$, then check thresholds.
This splitting preserves positive depth. Crossings are checked at step ends.

* With $\alpha=0$ and initial depth one, $D=1$ and $I=\lambda v$.
  This recovers the original model.
* With no recovery of depth or price, no noise and no liquidation jumps,
  $x(t)=-\lambda[\exp(\alpha Q_0(1-e^{-\mu t}))-1]/\alpha$.
  The numerical loss agrees within $10^{-12}$ in the test case.
* A separate adaptive Runge–Kutta solution checks the smooth equations over
  two minutes. Halving the step reduces the absolute loss error below $10^{-5}$.
* For $\alpha=4$ and $\rho=0.5$, halving the step from 0.05 to 0.025
  minutes changes the estimated cascade probability by at most 0.35 percentage
  points across the 11 tested sale sizes.

## Results

![Simulated probability by liquidity recovery speed](results/liquidity.png)

We use 2,000 paired trials per setting, median training volatility, Gaussian
innovations and the [original cascade definition](model_evaluation.md).
Both paths evolve their own depth, even when forced selling is disabled.
Only the feedback-on path adds liquidations to the backlog.

| Depth assumption | Cascade share at 0.045 | First tested sale with share at least 50% |
|---|---:|---:|
| Fixed depth | 0.45% | 0.049 |
| Fast recovery, 2/min | 5.90% | 0.047 |
| Moderate recovery, 0.5/min | 37.55% | 0.046 |
| Slow recovery, 0.1/min | 75.95% | 0.045 |

Dynamic rows use $\alpha=4$. At moderate recovery, 751 of 2,000 trials
crossed the cascade criterion (95% Wilson interval 35.45–39.69%).
The first tested sale is a grid estimate. These are scenario comparisons
in model units. The BTC price validation does not establish the accuracy
of the depth equation. A future empirical test would compare predicted depth
depletion and recovery against order book snapshots around large trades.

Run `python liquidity.py` after `python fetch_marks.py`, then `python -m unittest`.
[Full results](results/liquidity.csv) include alternative depletion rates.
