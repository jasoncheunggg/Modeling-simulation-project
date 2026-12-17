"""Compare synthetic OU paths with complete chronological BTC mark-price windows."""
import numpy as np
import pandas as pd
from calibrated import prices, DT, KAPPA, SEED, OUT, paired
from block_model import background_steps
from student import fit_df, scales, metrics

SALES = [0,.04,.042,.043,.044,.0445,.045,.0455,.046,.0465,.047,.048,.05]


def backgrounds(train,test,rng):
    # Use the same minute observation grid as historical mark price closes.
    # Stratify across the training volatility distribution to reduce draw noise.
    ranks = (rng.permutation(len(test))+.5)/len(test)
    sd = np.quantile(train.std(axis=1,ddof=1),ranks).repeat(48)
    z = rng.normal(size=(len(sd),30))
    a = 1-KAPPA*DT
    steps = round(1/DT)
    vol = np.sqrt(DT*np.sum(a**(2*np.arange(steps))))
    paths = {}
    for name,innov in [('Gaussian',z),('Student',z*scales(rng,fit_df(train),z.shape)),('Matched',z)]:
        vol_day = test.std(axis=1,ddof=1).repeat(48) if name=="Matched" else sd
        x = np.zeros((len(sd),31))
        for j in range(30):
            x[:,j+1] = a**steps*x[:,j]+vol_day*vol*innov[:,j]
        paths[name] = np.diff(x,axis=1)
    paths['BTC'] = test.reshape(-1,30)
    return paths


def bootstrap_weights(days,rng,reps=3000):
    # Resample paired consecutive seven-day blocks, wrapping at quarter end.
    starts = rng.integers(days,size=(reps,(days+6)//7))
    draws = (starts[:,:,None]+np.arange(7)).reshape(reps,-1)[:,:days]%days
    return np.array([np.bincount(i,minlength=days) for i in draws])/days


def estimates(result,weights):
    on,off,count = result
    valid = off>0
    hits = (on>1.5*off)&valid
    values = np.column_stack([count/1000,on,off,hits,valid])
    daily = values.reshape(-1,48,5).mean(1)
    means = np.vstack([daily.mean(0),weights@daily])
    means[:,3] /= means[:,4]
    return dict(zip(['liquidated','loss_on','loss_off','cascade'],means[:,:4].T))


def experiment(train,test,period,seed):
    rng = np.random.default_rng(seed)
    paths = backgrounds(train,test,rng)
    traders = rng.random((len(test)*48,1000))
    weights = bootstrap_weights(len(test),rng)
    outputs,raw = [],[]
    intervals = {}
    for name,p in paths.items():
        raw.append(dict(period=period,market=name,**metrics(p)))
        moves = background_steps(p)
        for sale in SALES:
            result = paired(traders,moves,1.,sale,depletion=4,recovery=.5)
            intervals[name,sale] = estimates(result,weights)
    for name in paths:
        for sale in SALES:
            for metric,v in intervals[name,sale].items():
                lo,hi = np.quantile(v[1:],[.025,.975])
                diff = intervals["BTC",sale][metric]-v
                dl,dh = np.quantile(diff[1:],[.025,.975])
                outputs.append(dict(period=period,market=name,sale=sale,metric=metric,
                                    mean=v[0],low=lo,high=hi,btc_minus_model=diff[0],
                                    delta_low=dl,delta_high=dh))
    return outputs,raw


def main():
    OUT.mkdir(exist_ok=True)
    data = prices()
    rows,raw = [],[]
    for j,(period,test) in enumerate([("2025Q4",data[273:]),("2026Q1",prices(2026,3))]):
        r,b = experiment(data[:273],test,period,SEED+600+j)
        rows.extend(r)
        raw.extend(b)
        print(period,"done",flush=True)
    pd.DataFrame(rows).to_csv(OUT/"market_comparison.csv",index=False)
    pd.DataFrame(raw).to_csv(OUT/"market_backgrounds.csv",index=False)


if __name__ == "__main__":
    main()
