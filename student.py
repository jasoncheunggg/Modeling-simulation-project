"""Compare Gaussian and unit-variance Student innovations on the same random paths."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import t
from calibrated import DT, KAPPA, SEED, OUT, N, prices, diagnostics, paired, summary


def fit_df(train):
    """Maximum likelihood with zero location and unit variance after daily scaling."""
    z2 = (train / train.std(axis=1, ddof=1, keepdims=True))**2

    def nll(df):
        normalizer = gammaln((df+1)/2)-gammaln(df/2)-.5*np.log(np.pi*(df-2))
        return .5*(df+1)*np.log1p(z2/(df-2)).mean()-normalizer

    fit = minimize_scalar(nll, bounds=(2.01, 200), method="bounded")
    if not fit.success or not np.isfinite(fit.fun):
        raise ValueError("Student fit failed")
    return fit.x


def scales(rng, df, shape):
    if df <= 2:
        raise ValueError("Finite variance requires df > 2")
    return np.sqrt((df-2)/rng.chisquare(df, size=shape))


def student_steps(fine, dt, rng, df):
    # Hold the mixing variable fixed within each minute. Independent t draws
    # at every substep would change the minute distribution when dt changes.
    steps = round(1/dt)
    if not np.isclose(steps*dt, 1) or len(fine) % steps:
        raise ValueError("Need whole minutes and an integer number of steps per minute")
    blocks = fine.reshape(-1,steps,fine.shape[1])
    return (blocks*scales(rng,df,(len(blocks),1,fine.shape[1]))).reshape(fine.shape)


def metrics(r):
    left,right = np.quantile(r,[.001,.999])
    return dict(**diagnostics(r),q001=left,q999=right)


def compare(train, test, df, repetitions=20):
    sd = np.repeat(train.std(axis=1, ddof=1),48)
    a = 1-KAPPA*DT
    steps = round(1/DT)
    scale = np.sqrt(DT*np.sum(a**(2*np.arange(steps))))
    rows = []
    for rep in range(repetitions):
        rng = np.random.default_rng(SEED+1+rep)
        shocks = rng.normal(size=(len(sd),30))*sd[:,None]*scale
        for name, moves in [('gaussian',shocks), ('student',shocks*scales(rng,df,shocks.shape))]:
            x = np.zeros((len(sd),31))
            for i in range(30):
                x[:,i+1] = a**steps*x[:,i]+moves[:,i]
            rows.append(dict(model=name,rep=rep,**metrics(np.diff(x,axis=1))))
    runs = pd.DataFrame(rows).drop(columns="worst_loss")
    result = pd.DataFrame(dict(training=metrics(train),held_out=metrics(test))).drop(index="worst_loss")
    for name, group in runs.groupby("model"):
        values = group[result.index]
        result[name] = values.mean()
        result[name+"_mc_sd"] = values.std()
        result[name+"_error"] = result[name]/result.held_out-1
    paired_runs = runs.set_index(["model","rep"])
    delta = paired_runs.loc["student"] - paired_runs.loc["gaussian"]
    half = t.ppf(.975,repetitions-1)*delta.sem()
    result["delta_low"] = delta.mean()-half
    result["delta_high"] = delta.mean()+half
    return result, runs


def main():
    OUT.mkdir(exist_ok=True)
    data = prices()
    train, test = data[:273], data[273:]
    df = fit_df(train)
    table, runs = compare(train,test,df)
    print("df",df,flush=True)
    print(table.to_string(),flush=True)
    table.to_csv(OUT/"student_validation.csv",index_label="metric")
    runs.to_csv(OUT/"student_repeats.csv",index=False)
    rng = np.random.default_rng(SEED)
    uniform = rng.random((N,1000))
    fine = rng.normal(scale=np.sqrt(DT/2), size=(round(60/DT),N))
    fine = student_steps(fine,DT/2,rng,df)
    noise = fine.reshape(-1,2,N).sum(1)
    rows, checks = [], []
    regimes = np.quantile(train.std(axis=1,ddof=1),[.1,.5,.9])
    for label,sigma in zip(["low","medium","high"],regimes):
        for sale in [0,.035,.04,.045,.047,.048,.049,.05,.052,.055,.06]:
            stats = summary(*paired(uniform,noise,sigma,sale))
            rows.append(dict(df=df,regime=label,sigma=sigma,sale=sale,**stats))
            if label=="medium" and .045 <= sale <= .05:
                refined = summary(*paired(uniform,fine,sigma,sale,dt=DT/2))
                checks.append(dict(sale=sale,coarse=stats["probability"],fine=refined["probability"]))
    pd.DataFrame(rows).to_csv(OUT/"student_sweep.csv",index=False)
    pd.DataFrame(checks).to_csv(OUT/"student_convergence.csv",index=False)


if __name__ == "__main__":
    main()
