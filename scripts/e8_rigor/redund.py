"""Feasibility: can we identify size-principle strength from NESTED example sets in existing human data?

Logic. Adding an example y that people ALREADY strongly endorse is informationally redundant under weak
sampling (beta=0): 1[y in h] ~ 1 for all h with posterior mass, so generalization should not change.
Under strong sampling (beta=1) the posterior is additionally tilted by 1/|h|, so generalization must
narrow. So: regress narrowing on endorsement m(y|X); the fitted narrowing at m(y|X)=1 isolates the pure
size-principle effect, with no hypothesis space assumed.
"""
import numpy as np, pandas as pd, itertools
d=pd.read_csv('raw/bigelow/numbergame_data.tab',usecols=['set','target','rating','id'])
norm=lambda s: tuple(sorted({int(x) for x in str(s).replace(' ','').split('_')}))
d['k']=d.set.map(norm)
agg=d.groupby(['k','target']).rating.agg(['mean','count'])
H={k: agg.loc[k] for k in d.k.unique()}
def breadth(k):           # mean human yes-rate over probes NOT in the example set
    t=H[k]; idx=[i for i in t.index if i not in k]
    return float(t.loc[idx,'mean'].mean()), int(t.loc[idx,'count'].sum())
def endorse(k,y):         # human yes-rate for y given examples k
    t=H[k]
    return float(t.loc[y,'mean']) if y in t.index else np.nan
rows=[]
for a,b in itertools.permutations(d.k.unique(),2):
    if set(a)<set(b) and len(b)==len(a)+1:
        y=list(set(b)-set(a))[0]
        bA,_=breadth(a); bB,_=breadth(b); e=endorse(a,y)
        rows.append(dict(X=a,y=y,n=len(a),endorse_y=e,breadth_X=bA,breadth_Xy=bB,narrowing=bA-bB))
r=pd.DataFrame(rows).dropna()
print('nested pairs with |X+|=|X|+1 usable:',len(r))
print(r.groupby('n').size().to_dict())
print('\nendorsement of the added example y given X:')
print(r.endorse_y.describe().round(3).to_string())
hi=r[r.endorse_y>=0.7]
print('\npairs where y was ALREADY strongly endorsed (>=0.70):',len(hi))
print(hi[['X','y','endorse_y','breadth_X','breadth_Xy','narrowing']].round(3).to_string(index=False))
print('\nmean narrowing, high-endorsement pairs: %.4f'%hi.narrowing.mean())
import numpy as np
rng=np.random.default_rng(0); v=hi.narrowing.values
bs=[v[rng.integers(0,len(v),len(v))].mean() for _ in range(5000)]
print('  95%% CI [%.4f, %.4f]'%(np.percentile(bs,2.5),np.percentile(bs,97.5)))
print('\ncorrelation narrowing vs endorsement: r=%.3f (n=%d)'%(np.corrcoef(r.endorse_y,r.narrowing)[0,1],len(r)))
A=np.c_[np.ones(len(r)),r.endorse_y.values]; coef,*_=np.linalg.lstsq(A,r.narrowing.values,rcond=None)
print('OLS narrowing = %.4f + %.4f * endorse_y  -> predicted narrowing at endorse=1: %.4f'%(coef[0],coef[1],coef[0]+coef[1]))
