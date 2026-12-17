"""Compare fixed and recovering depth under common Brownian paths."""
import numpy as np
import pandas as pd
from calibrated import DT, SEED, N, OUT, paired, prices, summary


def plot(df):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig,ax = plt.subplots(figsize=(9,5),layout="constrained")
    for alpha,rho,color in [(0,.5,"#344659"),(4,2,"#2274aa"),(4,.5,"#008576"),(4,.1,"#c55022")]:
        d = df[(df.dt==DT)&(df.sale>0)&(df.depletion==alpha)&(df.recovery==rho)]
        label = f"Recovery {rho:g} / min" if alpha else "Fixed depth"
        ax.plot(d.sale,d.probability,"o-",color=color,label=label,ms=4)
        ax.fill_between(d.sale,d.ci_low,d.ci_high,color=color,alpha=.14)
    ax.axhline(.5,ls="--",lw=.8,color="#87919a")
    ax.set(xlabel="Initial sale (model units)", ylabel="Cascade probability",ylim=(-.03,1.03))
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.set_title("Slower liquidity recovery lowers the simulated cascade threshold",loc="left",pad=15)
    ax.legend(frameon=False)
    ax.spines[["right","top"]].set_visible(False)
    fig.savefig(OUT/"liquidity.png",dpi=170)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    sigma = np.median(prices()[:273].std(axis=1,ddof=1))
    rng = np.random.default_rng(SEED)
    traders = rng.random((N,1000))
    fine = rng.normal(scale=np.sqrt(DT/2),size=(round(60/DT),N))
    coarse = fine.reshape(-1,2,N).sum(1)
    rows = []
    for alpha,rho in [(0,.5),(2,.5),(4,.1),(4,.5),(4,2),(6,.5)]:
        for sale in [0,.04,.042,.043,.044,.045,.046,.047,.048,.049,.05]:
            for step,noise in [(DT,coarse),(DT/2,fine)]:
                if step < DT and (alpha,rho) != (4,.5):
                    continue
                measures = paired(traders,noise,sigma,sale,dt=step,depletion=alpha,recovery=rho)
                rows.append(dict(depletion=alpha,recovery=rho,sale=sale,dt=step,**summary(*measures)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"liquidity.csv",index=False)
    plot(df)
    print(df[df.dt==DT].pivot(index="sale",columns=["depletion","recovery"],values="probability"))
    sub = df[(df.depletion==4)&(df.recovery==.5)]
    print(sub.pivot(index="sale",columns="dt",values="probability"))


if __name__ == "__main__":
    main()
