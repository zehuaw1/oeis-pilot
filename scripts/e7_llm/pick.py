import numpy as np, pandas as pd, json
d=pd.read_csv('raw/bigelow/numbergame_data.tab',usecols=['set','id','rating','target'])
e1=np.load('data/e1_predsB.npz')
sets=sorted(d.set.unique())
def r(p,H):
    m=~np.isnan(H)
    if np.isnan(p[m]).any() or p[m].std()==0: return 0.0
    return float(np.corrcoef(p[m],H[m])[0,1])
rows=[]; Hs={}
for i,s in enumerate(sets):
    g=d[d.set==s].groupby('target').rating.mean()
    H=np.full(100,np.nan); H[g.index-1]=g.values
    ex=sorted({int(x) for x in str(s).replace(' ','').split('_')})
    key='_'.join(map(str,ex)); Hs[key]=H.tolist()
    rows.append(dict(i=i,key=key,ex=ex,n=len(ex),ntar=int((~np.isnan(H)).sum()),
      r_tenenbaum=r(e1['math_p_intfit'][i],H), r_oeis=r(e1['oeis_per_set_p_intfit'][i],H)))
df=pd.DataFrame(rows)
pick=pd.concat([df[df.n==k].sample(4,random_state=1) for k in (1,2,3,4)])
print(pick[['i','key','ntar','r_tenenbaum','r_oeis']].to_string())
print('means', pick[['r_tenenbaum','r_oeis']].mean().round(3).to_dict(), 'all255', df[['r_tenenbaum','r_oeis']].mean().round(3).to_dict())
json.dump(dict(sets=pick[['i','key','ex']].to_dict('records'), human={k:Hs[k] for k in pick.key},
  base={k:dict(tenenbaum=e1['math_p_intfit'][i].tolist(), oeis=e1['oeis_per_set_p_intfit'][i].tolist()) for k,i in zip(pick.key,pick.i)}),
  open('/tmp/claude-107400005/-home-zehua-oeis-pilot/083ac385-1d68-40ae-a2cc-afd76eba13e5/scratchpad/pick.json','w'))
