"""Isolate the two random inputs in the main model and verify limiting cases."""
import numpy as np
import pandas as pd
from calibrated import paired, summary, prices, DT, SEED, N, OUT


def randomisation(sigma):
    rng = np.random.default_rng(SEED)
    sample = rng.random((N,1000))
    fixed = np.broadcast_to((np.arange(1000)+.5)/1000, sample.shape)
    noise = rng.normal(scale=np.sqrt(DT/2),size=(round(60/DT),N)).reshape(-1,2,N).sum(1)
    rows = []
    for random_leverage in (False,True):
        for random_price in (False,True):
            n = N if random_price or random_leverage else 1
            population = sample if random_leverage else fixed
            for sale in [.047,.048,.049]:
                losses = paired(population[:n],noise[:,:n],sigma if random_price else 0,sale)
                stats = summary(*losses)
                if n == 1:
                    stats["ci_low"] = stats["ci_high"] = np.nan
                rows.append(dict(random_leverage=random_leverage,random_price=random_price,
                                 sale=sale,loss_sd=losses[0].std(),**stats))
    return pd.DataFrame(rows)


def verify():
    u = np.random.default_rng(SEED).random((100,1000))
    noise = np.zeros((600,len(u)))
    rows = []
    for lam in [.5,1.,2.]:
        on,off,count = paired(u,noise,0,sale=.1,lam=lam,kappa=0,cap=1)
        exact = -np.expm1(-lam*.1*(1-np.exp(-30)))
        error = max(abs(on-exact).max(),abs(off-exact).max())
        if error > 1e-12 or count.any():
            raise AssertionError("Analytical sale or unleveraged control failed")
        rows.append(dict(lam=lam,expected_loss=exact,simulated_loss=on.mean(),
                         max_abs_error=error,liquidations=count.sum()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    checks = verify()
    checks.to_csv(OUT/"verification.csv",index=False)
    sigma = np.median(prices()[:273].std(axis=1,ddof=1))
    rows = randomisation(sigma)
    rows.to_csv(OUT/"randomisation.csv",index=False)
    print(checks.to_string(index=False))
    print(rows[["random_leverage","random_price","sale","probability","ci_low","ci_high","loss_sd"]].to_string(index=False))
