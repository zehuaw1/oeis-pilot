import json, glob, os, numpy as np, sys
SP=os.path.dirname(os.path.abspath(__file__))
P=json.load(open(f'{SP}/pick.json')); keys=[s['key'] for s in P['sets']]
def r(p,H):
    m=~np.isnan(H)
    if p is None or np.isnan(p[m]).any() or p[m].std()==0: return 0.0
    return float(np.corrcoef(p[m],H[m])[0,1])
conds=sorted({os.path.basename(f).split('_')[0]+'_'+os.path.basename(f).split('_')[1] for f in glob.glob(f'{SP}/llm/*.json')})
tab={c:{} for c in ['tenenbaum','oeis']+conds}; bad=[]
for k in keys:
    H=np.array(P['human'][k],float)
    for b in ['tenenbaum','oeis']: tab[b][k]=r(np.array(P['base'][k][b],float),H)
    for c in conds:
        f=f'{SP}/llm/{c}_{k}.json'
        if not os.path.exists(f): continue
        try:
            d=json.load(open(f))['p']; p=np.array([float(d[str(i)]) for i in range(1,101)])
        except Exception as e: bad.append((c,k,str(e)[:60])); continue
        tab[c][k]=r(p,H)
print(f"{'set':14s}"+''.join(f'{c:>16s}' for c in tab))
for k in keys: print(f'{k:14s}'+''.join(f"{tab[c].get(k,float('nan')):16.3f}" for c in tab))
print(f"{'MEAN':14s}"+''.join(f"{np.mean(list(tab[c].values())) if tab[c] else float('nan'):16.3f}" for c in tab))
print(f"{'n':14s}"+''.join(f"{len(tab[c]):16d}" for c in tab))
if bad: print('bad',bad)
json.dump(tab,open(f'{SP}/scores.json','w'),indent=1)
