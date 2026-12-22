"""Original single-seller benchmark and three matched price paths for the report."""
from pathlib import Path
import numpy as np
import pandas as pd
from cascade_loop import simulate
from calibrated import prices, SEED, paired, DT
from compare_markets import backgrounds, background_steps
D=Path(__file__).parent/'extended'
D.mkdir(exist_ok=True)

def original():
    lev=np.random.default_rng(0).uniform(2,20,1000)
    print('Seed 0 maximum leverage and first log drop',max(lev),-np.log((1-1/max(lev))/.995))
    rows=[]
    for q in (0,.0002,.01,.04,.046,.0463,.0464,.047,.05,.1,.2):
        a,_=simulate(False,seed=0,sale_size=q)
        b,k=simulate(True,seed=0,sale_size=q)
        off,on=1-np.exp(min(a)),1-np.exp(min(b))
        assert np.isclose(off,1-np.exp(-q*(1-np.exp(-30))),atol=1e-12)
        rows.append(dict(sale=q,off=off,on=on,count=k,ratio=on/off if off else np.nan))
    df=pd.DataFrame(rows)
    print(df.to_string(index=False),flush=True)
    df.to_csv(D/'single_seller.csv',index=False)

def controls(name,u,inc,sigma):
    def run(q):
        return paired(u,inc,sigma,q,depletion=4,recovery=.5)
    no_order,no_forced,_=run(0)
    for q in (.0002,.044,.045,.0455,.046,.05):
        on,off,n=run(q)
        for level in (.1,.15,.2):
            new=(on>=level)&(no_order<level)&(off<level)
            yield dict(background=name,q=q,level=level,trials=len(u),
              no_order=int(sum(no_order>=level)),order_only=int(sum(off>=level)),
              with_feedback=int(sum(on>=level)),both_required=int(sum(new)),
              cascade=int(sum((off>0)&(on>1.5*off))),mean_on=on.mean(),mean_off=off.mean(),
              mean_rate=n.mean()/1000)

if __name__=='__main__':
    original()
    r=prices()
    rng=np.random.default_rng(SEED)
    u=rng.random((2000,1000))
    dw=rng.normal(scale=np.sqrt(DT/2),size=(1200,2000)).reshape(-1,2,2000).sum(1)
    rows=list(controls('Gaussian continuous',u,dw,np.median(r[:273].std(axis=1,ddof=1))))
    for j,test in enumerate([r[273:],prices(2026,3)]):
        rng=np.random.default_rng(SEED+600+j)
        p=backgrounds(r[:273],test,rng)
        u=rng.random((len(test)*48,1000))
        for key in ('Gaussian','BTC'):
            rows+=list(controls(['2025Q4','2026Q1'][j]+' '+key,u,background_steps(p[key]),1.))
    df=pd.DataFrame(rows)
    print(df[(df.level==.15)|(df.background=='Gaussian continuous')].round(5).to_string(index=False))
    df.to_csv(D/'matched_crash.csv',index=False)
    base=pd.read_csv('results/market_comparison.csv')
    for row in df.query('level==0.15 and q>=0.044').itertuples():
        if row.background.startswith('Gaussian'):
            prev=pd.read_csv('results/liquidity.csv')
            z=prev[(prev.dt==.05)&(prev.recovery==.5)&(prev.depletion==4)&(prev.sale==row.q)]
            if row.q!=.0455: assert int(z.iloc[0].cascades)==row.cascade
        else:
            period,key=row.background.split()
            z=base[(base.period==period)&(base.market==key)&(base.sale==row.q)].set_index('metric')
            assert abs(z.loc['liquidated','mean']-row.mean_rate)<1e-12
            assert abs(z.loc['cascade','mean']-row.cascade/row.trials)<1e-12
    print('Checked common rows against original tables')
