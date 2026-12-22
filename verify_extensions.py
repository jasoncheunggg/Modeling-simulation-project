"""Cross-check report figures and paired data after running extensions.py."""
from extensions import *
def read(name):return pd.read_csv(D/(name+'.csv'))
data=read('trial_counts')
p=read('robustness')
assert len(data)==5000 and len(p)==49
assert all((data.day*1440-data.start_minute).between(30,7*1440))
for _,row in p.iterrows():
    c=data[f"count_{row['sale']:.5f}"]
    assert c.between(0,1000).all() and np.isclose(c.mean()/1000,row['mean'])
    assert (c==0).sum()==row.zero and (c>=800).sum()==row.high
    assert row['p1.25']>=row['p1.5']>=row['p2.0']>=row['p3.0']>=row['p4.0']
assert np.allclose(p[['p1.25','p1.5','p2.0','p3.0','p4.0']].apply(lambda x:p.sale[x>.5].min()),.0455)
assert sum(abs(p['p1.25']-p['p2.0'])>1e-8)==5
assert max(abs(p['p1.25']-p['p2.0']))<.000201
a,b=data['count_0.04500'],data['count_0.04600']
assert ((a==0)&(b>=800)).sum()==2253
assert ((b-a)>=700).sum()==2349
assert np.isclose((b-a).mean()/10,40.40258)
assert not ((a>=50)&(a<788)).any() and not ((b>=50)&(b<791)).any()
cat=lambda x:np.where(x==0,0,np.where(x>=800,2,1))
np.testing.assert_equal(pd.crosstab(cat(a),cat(b)).values,read('transition').values)
tr=read('trajectory')
for (q,on),f in tr.groupby(['sale','feedback']):
    assert len(f)==601 and f.exits.is_monotonic_increasing
    assert f.depth.between(0,1).all()
    np.testing.assert_allclose(f.backlog.values+np.r_[0,np.cumsum(f.backlog.values[:-1]*(1-np.exp(-DT)))],q+.0002*f.exits,atol=1e-12,rtol=0)
assert len(read('grid'))==105
assert read('grid').query('alpha==0').p.nunique()==1
assert len(read('series'))==455 and len(read('tails'))==61
print('Extension checks passed.')
