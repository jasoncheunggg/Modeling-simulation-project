"""Plot saved diagnostics and Monte Carlo estimates."""
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
from calibrated import OUT


def plot():
    sweep = pd.read_csv(OUT/"sweep.csv")
    val = pd.read_csv(OUT/"validation.csv",index_col=0)
    fig = plt.figure(figsize=(11,5.3))
    grid = fig.add_gridspec(2,2,width_ratios=[1.8,1],left=.08,right=.94,
                            top=.76,bottom=.19,hspace=.65,wspace=.38)
    ax = fig.add_subplot(grid[:,0])
    colors = ["#1766a0","#008276","#c44a20"]
    for label,c in zip(["low","medium","high"],colors):
        d = sweep[(sweep.regime==label)&sweep.sale.between(.04,.055)]
        ax.fill_between(d.sale,d.ci_low,d.ci_high,color=c,alpha=.18)
        ax.plot(d.sale,d.probability,"o-",ms=4,color=c,label=label.title())
    ax.axhline(.5,color="#637585",lw=.8,ls="--")
    ax.set(ylim=(-.03,1.03),xlabel="Initial sale (model units)",xticks=[.04,.045,.048,.05,.055])
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.set_title("Cascade probability by volatility",loc="left",weight="bold",pad=12)
    ax.legend(frameon=False,loc="upper left")
    for i,(key,title) in enumerate([("sd","1-minute return volatility"),("loss99","30-minute loss, 99th percentile")]):
        a = fig.add_subplot(grid[i,1])
        v = val.loc[key,["training","model","held_out"]]*100
        a.barh(["Jan–Sep","Model","Oct–Dec"],v,color=["#9aabb9","#008276","#20364d"],height=.6)
        a.set_xlim(0,v.max()*1.35)
        a.invert_yaxis()
        a.set_xticks([])
        a.set_title(title,loc="left",weight="bold",pad=10)
        for j,x in enumerate(v):
            a.text(x+.03*v.max(),j,f"{x:.4f}%" if i==0 else f"{x:.3f}%",va="center",fontsize=10)
    for a in fig.axes:
        a.spines[:].set_visible(False)
        a.tick_params(length=0,pad=5)
    fig.text(.08,.914,"BTCUSDT   /   Volatility and liquidation cascades",fontsize=18,weight="bold",color="#20364d")
    fig.text(.08,.853,"2025 Binance mark prices    •    2,000 paired trials per scenario    •    Shading shows 95% Wilson intervals",color="#455a6a")
    fig.text(.08,.045,"Left: synthetic leveraged market.    Right: baseline model without sales or feedback, compared with historical prices.",color="#455a6a",fontsize=10)
    fig.savefig(OUT/"overview.png",dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot()
