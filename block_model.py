"""Use continuous half-hour blocks as the background for hypothetical sales."""
import numpy as np
import pandas as pd
from calibrated import prices, paired, summary, DT, KAPPA, SEED, N, OUT
from student import fit_df, compare, metrics


def blocks(train,n,rng):
    values = train.ravel()
    starts = rng.integers(len(values)-29,size=n)
    return values[starts[:,None]+np.arange(30)]


def background_steps(paths,dt=DT,kappa=KAPPA):
    """Shift the recovery target to the block's last observed log price."""
    steps = round(1/dt)
    if not np.isclose(steps*dt,1):
        raise ValueError("dt must divide a minute")
    previous = np.zeros_like(paths,dtype=float)
    previous[:,1:] = paths[:,:-1].cumsum(axis=1)
    increments = np.repeat(previous.T*(kappa*dt),steps,axis=0)
    increments[steps-1::steps] += paths.T
    return increments


def evaluate(train,test,label,reps=20):
    reference,_ = compare(train,test,fit_df(train),reps)
    sims = []
    for rep in range(reps):
        rng = np.random.default_rng(SEED+101+rep)
        sims.append(metrics(blocks(train,48*len(train),rng)))
    draws = pd.DataFrame(sims)[reference.index]
    reference["block"] = draws.mean()
    reference["block_mc_sd"] = draws.std()
    reference["block_error"] = reference.block/reference.held_out-1
    reference["quarter"] = label
    return reference.drop(columns=["delta_low","delta_high"])


def stress(train,rolling_days=0, trials=N, steps=(DT, DT/2)):
    rng = np.random.default_rng(SEED)
    u = rng.random((trials,1000))
    if rolling_days:
        days = rng.integers(len(train)-rolling_days,len(train),size=trials)
        starts = (days-7)*1440+rng.integers(7*1440-29,size=trials)
        paths = train.ravel()[starts[:,None]+np.arange(30)]
    else:
        paths = blocks(train,trials,rng)
    rows = []
    for dt in steps:
        inputs = background_steps(paths,dt)
        for sale in [0,.04,.043,.044,.045,.046,.047,.048,.049,.05]:
            result = paired(u,inputs,1.,sale,dt=dt,depletion=4,recovery=.5)
            rows.append(dict(dt=dt,sale=sale,**summary(*result)))
    return pd.DataFrame(rows)


def rolling(history,test,label,reps=20):
    # Forecast each UTC day using only the preceding seven complete days.
    data = np.vstack([history[-7:],test])
    windows = np.lib.stride_tricks.sliding_window_view(data.ravel(),30)
    day = np.arange(len(test))[:,None]*1440
    def loss(paths):
        return -np.expm1(np.minimum(paths.cumsum(-1).min(-1),0))
    observed = loss(test.reshape(len(test),48,30))
    old = np.quantile(loss(history[:min(len(history),273)].reshape(-1,30)),.99)
    forecasts = np.array([np.quantile(loss(windows[i*1440:(i+7)*1440-29]),.99)
                          for i in range(len(test))])
    scores = []
    for method,pred in [("fixed",np.full(len(test),old)),("rolling",forecasts)]:
        residual = observed-pred[:,None]
        scores.append(dict(quarter=label,method=method,exceedance=(residual>0).mean(),
                           pinball=np.maximum(.99*residual,-.01*residual).mean()))
    sims = []
    for rep in range(reps):
        rng = np.random.default_rng(SEED+201+rep)
        paths = windows[day+rng.integers(7*1440-29,size=(len(test),48))]
        sims.append(metrics(paths))
    return pd.DataFrame(sims).drop(columns="worst_loss"),scores


def main():
    OUT.mkdir(exist_ok=True)
    data = prices()
    results = []
    for start,end,label in [(90,181,"2025Q2"),(181,273,"2025Q3"),(273,365,"2025Q4")]:
        table = evaluate(data[:start],data[start:end],label)
        results.append(table)
        print(table.loc["loss99",["quarter","student_error","block_error"]],flush=True)
    stress(data[:273]).to_csv(OUT/"block_sweep.csv",index=False)
    stress(data,92).to_csv(OUT/"rolling_sweep.csv",index=False)
    # Freeze the original Jan-Sep calibration for the additional holdout.
    results.append(evaluate(data[:273],prices(2026,3),"2026Q1"))
    scores = []
    for table,start,end in zip(results,[90,181,273,365],[181,273,365,455]):
        test = data[start:end] if start<365 else prices(2026,3)
        sims,score = rolling(data[:start],test,table.quarter.iloc[0])
        scores.extend(score)
        table["rolling"] = sims.mean()
        table["rolling_mc_sd"] = sims.std()
        table["rolling_error"] = table["rolling"]/table.held_out-1
    pd.DataFrame(scores).to_csv(OUT/"daily_scores.csv",index=False)
    df = pd.concat(results).rename_axis("metric").reset_index()
    df.to_csv(OUT/"block_validation.csv",index=False)
    print(df[["quarter","metric","student_error","block_error","rolling_error"]].to_string(index=False))


if __name__ == "__main__":
    main()
