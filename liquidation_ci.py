"""Pointwise confidence intervals for the mean share liquidated in 30 minutes."""
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from block_model import stress
from calibrated import DT, OUT, prices


def main():
    OUT.mkdir(exist_ok=True)
    result = stress(prices(),rolling_days=92,trials=5000,steps=(DT,))
    table = result[["sale","liquidation_n","liquidated_share","liquidation_se",
                    "liquidation_ci_low","liquidation_ci_high"]]
    table.to_csv(OUT/"liquidation_ci.csv",index=False)
    print(table.to_string(index=False))
    d = table[table.sale>0]
    fig,ax = plt.subplots(figsize=(9,5.2),layout="constrained")
    y = d.liquidated_share
    ax.errorbar(d.sale,y,yerr=[y-d.liquidation_ci_low,d.liquidation_ci_high-y],
                fmt="o-",lw=1.8,ms=4,capsize=5,elinewidth=2,color="#006e70",ecolor="#be4521")
    ax.set(xticks=d.sale,ylim=(0,1),xlabel="Initial sale (model units)",
           ylabel="Mean share of traders liquidated")
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.grid(axis="y",alpha=.22)
    ax.spines[["right","top"]].set_visible(False)
    ax.set_title("30-minute liquidation rate by sale size",loc="left",fontsize=16,pad=30)
    ax.text(0,1.025,"BTCUSDT rolling blocks  /  Q4 2025     •     5,000 trials per size     •     95% mean confidence intervals",
            transform=ax.transAxes,color="#465b6c",fontsize=10)
    for _,r in d[d.sale.isin([.045,.046])].iterrows():
        ax.annotate(f"{r.liquidated_share:.2%}", (r.sale,r.liquidated_share),
                    xytext=(-14,9),textcoords="offset points",ha="right",weight="bold")
    fig.savefig(OUT/"liquidation_ci.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
