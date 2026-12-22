"""Report extensions. Run from a copy of the archived branch with mark prices."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t, norm
from calibrated import prices, SEED, paired, DT, KAPPA, liquidity_step, wilson
from student import fit_df
from block_model import background_steps
D=Path(__file__).parent/'extended'
D.mkdir(exist_ok=True)
def save(data,name):
    pd.DataFrame(data).to_csv(D/(name+'.csv'),index=False)
def trace(u,inc,q,enabled):
    levels=np.log((1-1/(2+18*u))/.995)
    active=np.ones(1000,bool)
    b,d,x=q,1.,0.
    records=[]
    def record(j):
        records.append(dict(step=j,time=j*DT,sale=q,feedback=int(enabled),price=np.exp(x),
            backlog=b,depth=d,exits=int((~active).sum())))
    record(0)
    for j,z in enumerate(inc,1):
        v=b*(-np.expm1(-DT))
        d,I=liquidity_step(d,v,DT,4,.5)
        x=(1-KAPPA*DT)*x-I+z
        hit=active&(x<=levels)&enabled
        b=b-v+.0002*hit.sum()
        active[hit]=False
        record(j)
    return pd.DataFrame(records)
def empirical(r):
    raw=np.vstack([r,prices(2026,3)])
    logret=raw[:273].ravel()
    vol=raw.std(axis=1,ddof=1)
    import zipfile
    from fetch_marks import archive
    closes=np.concatenate([pd.read_csv(archive(m,y),usecols=['close']).close.values for y,months in ((2025,12),(2026,3)) for m in range(1,months+1)])
    assert len(closes)==455*1440
    save(dict(day=np.arange(455),utc=pd.date_range('2025-01-01',periods=455),close=closes[1439::1440],vol=vol*100),'series')
    z=(r[:273]/vol[:273,None]).ravel()
    df=fit_df(r[:273])
    cut=np.arange(0,6.01,.1)
    save(dict(cut=cut,observed=[np.mean(abs(z)>c) for c in cut],gauss=2*norm.sf(cut),student=2*t.sf(cut/np.sqrt((df-2)/df),df)),'tails')
    print('tail counts',len(z),[sum(abs(z)>c) for c in (3,4,5,6)],df,flush=True)
def rolling(r):
    n=5000
    rng=np.random.default_rng(SEED)
    u=rng.random((n,1000))
    days=rng.integers(len(r)-92,len(r),size=n)
    starts=(days-7)*1440+rng.integers(7*1440-29,size=n)
    inc=background_steps(r.ravel()[starts[:,None]+np.arange(30)])
    grid=np.unique(np.r_[0,1000,2000,3000,3500,np.arange(4000,5001,25),5200,5500,6000])/100000.
    tab=[]; pairs={}; samples=dict(trial=np.arange(n),day=days,start_minute=starts)
    for q in grid:
        on,off,c=paired(u,inc,1.,q,depletion=4,recovery=.5)
        if q in (.045,.046): pairs[q]=(on,off,c)
        samples[f'count_{q:.5f}']=c
        ok=off>0
        ratio=on[ok]/off[ok]
        row=dict(sale=q,valid=ok.sum(),zero=sum(c==0),high=sum(c>=800),mean=c.mean()/1000,median=np.median(c)/1000)
        for k in (1.25,1.5,2.,3.,4.):
            row['p'+str(k)]=(ratio>k).mean()
        row['lo'],row['hi']=wilson((ratio>1.5).sum(),len(ratio))
        tab.append(row)
    save(tab,'robustness');save(samples,'trial_counts')
    a,b=[pairs[q][2] for q in pairs]
    diff=(b-a)/1000
    print('difference, CI, paired >=.7, contribution',diff.mean(),t.interval(.95,n-1,loc=diff.mean(),scale=diff.std(ddof=1)/np.sqrt(n)),(diff>=.7).sum(),diff[diff>=.7].sum()/diff.sum(),flush=True)
    cats=lambda c:np.where(c==0,0,np.where(c>=800,2,1))
    mat=np.bincount(3*cats(a)+cats(b),minlength=9).reshape(3,3)
    print(mat,flush=True)
    save(mat,'transition')
    i=np.where((a==0)&(b>=800))[0][0]
    print('selected zero-based index',i,starts[i],flush=True)
    frames=[]
    for q,(on,off,c) in pairs.items():
        for enabled in (False,True):
            tr=trace(u[i],inc[:,i],q,enabled)
            assert abs(1-tr.price.min()-(on if enabled else off)[i])<1e-12
            assert tr.exits.iloc[-1]==(c[i] if enabled else 0)
            frames.append(tr)
    save(pd.concat(frames),'trajectory')
    base=pd.read_csv('results/liquidation_ci.csv')
    np.testing.assert_allclose(pd.DataFrame(tab).set_index('sale').loc[base.sale,'mean'],base.liquidated_share,atol=1e-12,rtol=0)
def grid(r):
    n=2000
    sig=np.median(r[:273].std(axis=1,ddof=1))
    rng=np.random.default_rng(SEED)
    u=rng.random((n,1000))
    noise=rng.normal(scale=np.sqrt(DT/2),size=(1200,n)).reshape(-1,2,n).sum(1)
    rows=[]
    for rho in [.1,.2,.3,.5,.75,1,2]:
        settings=[(q/1000,4) for q in range(42,51)]+[(.045,a) for a in range(7) if a!=4]
        for q,a in settings:
            on,off,c=paired(u,noise,sig,q,depletion=a,recovery=rho)
            assert np.all(off>0)
            k=int((on>1.5*off).sum())
            lo,hi=wilson(k,n)
            rows.append(dict(sale=q,alpha=a,rho=rho,k=k,p=k/n,lo=lo,hi=hi,mean=c.mean()/1000))
    save(rows,'grid')
    old=pd.read_csv('results/liquidity.csv').query('dt==0.05').rename(columns={'depletion':'alpha','recovery':'rho'})
    same=pd.DataFrame(rows).merge(old,on=['sale','alpha','rho'])
    assert len(same)>=30 and np.all(same.k==same.cascades)
    print('grid checks',len(same),flush=True)
if __name__=='__main__':
    r=prices()
    empirical(r)
    rolling(r)
    grid(r)
