import json, glob, os, numpy as np, pandas as pd
SP='/tmp/claude-107400005/-home-zehua-oeis-pilot/083ac385-1d68-40ae-a2cc-afd76eba13e5/scratchpad'
P=json.load(open(f'{SP}/pick.json')); keys=[s['key'] for s in P['sets']]
CONDS=['haiku_direct','haiku_reason','sonnet_direct','sonnet_reason']
def load(c,k):
    f=f'{SP}/llm/{c}_{k}.json'
    if not os.path.exists(f): return None
    d=json.load(open(f))['p']
    return np.array([float(d[str(i)]) for i in range(1,101)])
def r(p,H):
    m=~np.isnan(H)
    if p is None or np.isnan(p[m]).any() or p[m].std()==0: return np.nan if p is None else 0.0
    return float(np.corrcoef(p[m],H[m])[0,1])
rows=[]
for k in keys:
    H=np.array(P['human'][k],float)
    row=dict(key=k, n_ex=len(k.split('_')), tenenbaum=r(np.array(P['base'][k]['tenenbaum']),H),
             oeis=r(np.array(P['base'][k]['oeis']),H))
    for c in CONDS: row[c]=r(load(c,k),H)
    # sharpness: how extreme are predictions (mean |p-0.5|), humans vs models
    m=~np.isnan(H); row['sharp_human']=float(np.abs(H[m]-0.5).mean())
    for c in CONDS:
        p=load(c,k); row['sharp_'+c]=float(np.abs(p[m]-0.5).mean()) if p is not None else np.nan
    rows.append(row)
df=pd.DataFrame(rows)
pd.set_option('display.width',200)
print(df[['key','n_ex','tenenbaum','oeis']+CONDS].round(3).to_string(index=False))
print()
print('MEANS'); print(df[['tenenbaum','oeis']+CONDS].mean().round(3).to_string())
print(); print('by n_examples'); print(df.groupby('n_ex')[['tenenbaum','oeis']+CONDS].mean().round(3).to_string())
print(); print('sharpness (mean |p-0.5|)'); print(df[['sharp_human']+['sharp_'+c for c in CONDS]].mean().round(3).to_string())
sub=df[df.tenenbaum<0.35]
print(); print(f'the {len(sub)} sets where Tenenbaum rules fail (r<0.35):')
print(sub[['key','tenenbaum','oeis']+CONDS].round(3).to_string(index=False))
print('means there:'); print(sub[['tenenbaum','oeis']+CONDS].mean().round(3).to_string())
df.to_csv(f'{SP}/final.csv',index=False)
rng=np.random.default_rng(0); n=len(df)
def ci(v):
    v=np.asarray(v,float); b=[np.nanmean(v[rng.integers(0,n,n)]) for _ in range(5000)]
    return f"{np.nanmean(v):.3f} [{np.nanpercentile(b,2.5):.3f}, {np.nanpercentile(b,97.5):.3f}]"
print(); 
for c in CONDS: print(f'{c:15s}', ci(df[c]), ' minus tenenbaum', ci(df[c]-df.tenenbaum))
