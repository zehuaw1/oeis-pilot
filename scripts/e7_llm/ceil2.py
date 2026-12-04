import numpy as np, pandas as pd, json
d=pd.read_csv('raw/bigelow/numbergame_data.tab',usecols=['set','id','rating','target'])
P=json.load(open('/tmp/claude-107400005/-home-zehua-oeis-pilot/083ac385-1d68-40ae-a2cc-afd76eba13e5/scratchpad/pick.json')); keys=[s['key'] for s in P['sets']]
norm=lambda s:'_'.join(map(str,sorted({int(x) for x in str(s).replace(' ','').split('_')})))
d['k']=d.set.map(norm); rng=np.random.default_rng(0)
R=[]
for k in keys:
    g=d[d.k==k]; ids=g.id.unique(); v=[]
    for _ in range(200):
        pm=rng.permutation(ids); a=set(pm[:len(pm)//2])
        h1=g[g.id.isin(a)].groupby('target').rating.mean(); h2=g[~g.id.isin(a)].groupby('target').rating.mean()
        j=h1.index.intersection(h2.index)
        if len(j)>3 and h1[j].std()>0 and h2[j].std()>0: v.append(np.corrcoef(h1[j],h2[j])[0,1])
    r=np.mean(v); R.append(2*r/(1+r))
R=np.array(R)
print('full-sample reliability per set: mean %.3f'%R.mean())
print('  -> human-vs-human benchmark (another group of ~36 people): %.3f'%R.mean())
print('  -> ceiling for a PERFECT model (sqrt of reliability):      %.3f'%np.sqrt(R).mean())
