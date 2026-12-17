from compare_markets import OUT
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot():
    d = pd.read_csv(OUT/"market_comparison.csv")
    d = d[(d.metric=="liquidated") & (d.sale>0)]
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5.7))
    fig.subplots_adjust(left=.075,right=.975,bottom=.20,top=.75,wspace=.27)
    fig.text(.075,.91,"How strongly does a sale trigger liquidations?",weight="bold",fontsize=18,color="#162d43")
    fig.text(.075,.845,"Same 1,000 traders per pair   /   30-minute windows   /   Shading shows pointwise 95% intervals for the gap",color="#485869")
    for market,label,c in [("Gaussian","Synthetic Gaussian","#215695"),("Student","Synthetic Student’s t","#8599a6"),("BTC","BTC replay","#b4451d")]:
        r=d[(d.period=="2026Q1")&(d.market==market)]
        a.plot(r.sale,r["mean"],marker="o",color=c,ms=4,label=label,lw=2,ls="--" if market=="Student" else "-")
    a.yaxis.set_major_formatter(PercentFormatter(1,0))
    a.set_title("Mean share liquidated   /   2026 Q1",loc="left",weight="bold",pad=12)
    b.set_title("BTC minus Gaussian   /   percentage points",loc="left",weight="bold",pad=12)
    b.axhline(0,color="#394859",lw=1)
    for period,c in [("2025Q4","#215695"),("2026Q1","#b4451d")]:
        r=d[(d.period==period)&(d.market=="Gaussian")]
        b.fill_between(r.sale,100*r.delta_low,100*r.delta_high,alpha=.14,color=c)
        b.plot(r.sale,100*r.btc_minus_model,"o-",color=c,label=period,ms=4)
    for ax in [a,b]:
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        ax.set_xlabel("Initial sale (model units)")
        ax.legend(frameon=False,loc="upper left" if ax==a else "upper right")
    fig.text(.075,.038,"BTC replay uses historical mark prices. Trader positions and liquidations are simulated in all scenarios.",fontsize=10,color="#485869")
    fig.savefig(OUT/"market_comparison.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    plot()
