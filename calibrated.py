"""Calibrated synthetic market. Time in minutes, log fair value zero."""
import numpy as np
import pandas as pd
from hashlib import sha256
from pathlib import Path
from fetch_marks import ROOT, archive

OUT = ROOT / "results"
SEED = 202512
KAPPA = .01005
DT = .05
N = 2000


def prices(year=2025, months=12):
    chunks = []
    for m in range(1, months+1):
        path = archive(m,year)
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != Path(str(path)+".CHECKSUM").read_text().split()[0]:
            raise ValueError(f"Bad checksum: {path}")
        chunks.append(pd.read_csv(path, usecols=["open_time", "open", "close"]))
    data = pd.concat(chunks, ignore_index=True)
    start = pd.Timestamp(year=year,month=1,day=1)
    times = pd.date_range(start, start+pd.DateOffset(months=months), inclusive="left", freq="min", tz="UTC")
    if not times.equals(pd.DatetimeIndex(pd.to_datetime(data.open_time, unit="ms", utc=True))):
        raise ValueError("Invalid timestamp coverage")
    p = np.r_[data.open.iloc[0], data.close]
    if not np.isfinite(p).all() or p.min() <= 0:
        raise ValueError("Invalid mark price")
    return np.diff(np.log(p)).reshape(-1, 1440)


def wilson(k, n):
    if not n:
        return np.nan, np.nan
    z = 1.95996398454
    center = (k + z*z/2)/(n + z*z)
    half = z*np.sqrt(k*(1-k/n)+z*z/4)/(n+z*z)
    return max(0, center-half), min(1, center+half)


def liquidity_step(depth, sold, dt, depletion, recovery):
    """Half recovery, exact volume-driven impact and depletion, half recovery."""
    half = np.exp(-recovery*dt/2)
    before = half*depth + (1-half)
    if depletion == 0:
        return half*before + (1-half), sold/before
    volume = depletion*sold
    impact = np.expm1(volume)/(depletion*before)
    return half*before*np.exp(-volume) + (1-half), impact


def paired(uniform, noise, sigma, sale=.047, cap=20, lam=1., mu=1.,
           dt=DT, kappa=KAPPA, *, depletion=0., recovery=.5):
    """Rows are trials. Track the running price minimum for first passages."""
    if depletion < 0 or recovery < 0:
        raise ValueError('Liquidity rates must be nonnegative')
    n, traders = uniform.shape
    if not (cap == 1 or 2 <= cap < 200) or traders != 1000 or noise.shape[1] != n:
        raise ValueError("Expected 1,000 traders, matching trials and cap=1 or 2 <= cap < 200")
    if cap == 1:
        # Unleveraged longs have liquidation price zero. Use unreachable thresholds.
        thresholds = np.full_like(uniform, np.inf, dtype=float)
    else:
        leverage = 2 + (cap-2)*uniform
        thresholds = np.sort(-np.log((1-1/leverage)/.995), axis=1)
    # Disjoint intervals allow one searchsorted call across all populations.
    offsets = np.arange(n)*2.
    keys = (thresholds + offsets[:, None]).ravel()
    boundary = thresholds[:, 0].copy()
    row = np.arange(n)
    count = np.zeros(n, dtype=int)
    backlog = np.full(n, float(sale))
    off_backlog = sale
    x, y, low, off_low = np.zeros((4, n))
    fill = -np.expm1(-mu*dt)
    decay = 1-kappa*dt
    depth, off_depth = 1., 1.
    for dw in noise:
        shock = sigma*dw
        sold = backlog*fill
        off_sold = off_backlog*fill
        if depletion:
            depth, impact = liquidity_step(depth,sold,dt,depletion,recovery)
            off_depth, off_impact = liquidity_step(off_depth,off_sold,dt,depletion,recovery)
        else:
            impact, off_impact = sold, off_sold
        x = decay*x + shock - lam*impact
        backlog -= sold
        y = decay*y + shock - lam*off_impact
        off_backlog *= 1-fill
        np.minimum(low, x, out=low)
        np.minimum(off_low, y, out=off_low)
        hit = row[-x >= boundary]
        if hit.size:
            new = np.searchsorted(keys, offsets[hit]+np.minimum(-x[hit], 1.), side="right") - hit*traders
            backlog[hit] += (new-count[hit])*(.2/traders)
            count[hit] = new
            boundary[hit] = np.where(new == traders, np.inf, thresholds[hit, new % traders])
    return -np.expm1(low), -np.expm1(off_low), count


def liquidation_stats(count):
    """One observation per simulation, including runs with no liquidations."""
    from scipy.stats import t
    rates = np.asarray(count, dtype=float)/1000
    n = len(rates)
    mean = rates.mean()
    se = rates.std(ddof=1)/np.sqrt(n) if n > 1 else np.nan
    half = t.ppf(.975,n-1)*se if se > 0 else np.nan
    return dict(liquidated_share=mean, liquidation_n=n, liquidation_se=se,
                liquidation_ci_low=np.maximum(0,mean-half),
                liquidation_ci_high=np.minimum(1,mean+half))


def summary(on, off, count):
    valid = off > 0
    ratio = on[valid]/off[valid]
    hits = int((ratio > 1.5).sum())
    lo, hi = wilson(hits, len(ratio))
    return dict(valid=len(ratio), cascades=hits, probability=hits/len(ratio) if len(ratio) else np.nan,
                ci_low=lo, ci_high=hi, median_amp=np.median(ratio) if len(ratio) else np.nan,
                mean_on=on.mean(), mean_off=off.mean(), **liquidation_stats(count))


def diagnostics(r):
    paths = r.reshape(-1, 30)
    return dict(sd=paths.std(ddof=1), q01=np.quantile(paths,.01),
                q99=np.quantile(paths,.99),
                loss99=np.quantile(-np.expm1(np.minimum(0,paths.cumsum(1).min(1))),.99),
                worst_loss=-np.expm1(paths.cumsum(1).min()))


def validate(train, test):
    train_sd = train.std(axis=1, ddof=1)
    # Aggregate independent Gaussian EM substeps to exact one-minute transitions.
    rng = np.random.default_rng(SEED+1)
    a = 1-KAPPA*DT
    steps = round(1/DT)
    scale = np.sqrt(DT*np.sum(a**(2*np.arange(steps))))
    shock = rng.normal(size=(len(train_sd)*48,30))*np.repeat(train_sd,48)[:,None]*scale
    x = np.zeros((len(shock),31))
    for i in range(30):
        x[:,i+1] = a**steps*x[:,i]+shock[:,i]
    model = diagnostics(np.diff(x,axis=1))
    observed = diagnostics(test)
    table = pd.DataFrame(dict(training=diagnostics(train), model=model, held_out=observed))
    table["relative_error"] = table.model/table.held_out-1
    # Maxima depend strongly on sample length, so omit the unequal-length comparison.
    return table.drop(index="worst_loss")


def main():
    OUT.mkdir(exist_ok=True)
    returns = prices()
    daily = pd.Series(returns.std(axis=1, ddof=1), index=pd.date_range("2025-01-01", periods=365))
    train = daily.loc[:"2025-09-30"]
    daily.to_csv(OUT/"daily.csv", index_label="utc_day", header=["sigma"])
    regimes = dict(zip(["low","medium","high"], train.quantile([.1,.5,.9])))
    check = validate(returns[:len(train)], returns[len(train):])
    check.to_csv(OUT/"validation.csv")
    print(regimes, check, flush=True)
    rng = np.random.default_rng(SEED)
    uniform = rng.random((N,1000))
    fine = rng.normal(scale=np.sqrt(DT/2), size=(round(60/DT),N))
    noise = fine.reshape(-1,2,N).sum(1)
    rows = []
    for label, sigma in regimes.items():
        for sale in [0,.035,.04,.045,.047,.048,.049,.05,.052,.055,.06]:
            stats = summary(*paired(uniform,noise,sigma,sale))
            rows.append(dict(regime=label,sigma=sigma,sale=sale,**stats))
        print(label, "done", flush=True)
    pd.DataFrame(rows).to_csv(OUT/"sweep.csv",index=False)
    rows = []
    sigma = regimes["medium"]
    for name, values in dict(cap=[10,20,30],lam=[.5,1,2],mu=[.5,1,2],kappa=[0,KAPPA,.03]).items():
        for value in values:
            stats = summary(*paired(uniform,noise,sigma,**{name:value}))
            rows.append(dict(parameter=name,value=value,sale=.047,**stats))
    pd.DataFrame(rows).to_csv(OUT/"sensitivity.csv",index=False)
    rows = []
    for sale in [.045,.047,.048,.049,.05]:
        coarse = paired(uniform,noise,sigma,sale)
        refined = paired(uniform,fine,sigma,sale,dt=DT/2)
        for dt, result in [(DT,coarse),(DT/2,refined)]:
            rows.append(dict(sale=sale,dt=dt,**summary(*result)))
    pd.DataFrame(rows).to_csv(OUT/"convergence.csv",index=False)


if __name__ == "__main__":
    main()
