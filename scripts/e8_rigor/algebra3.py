import numpy as np, pandas as pd, itertools
d=pd.read_csv('raw/bigelow/numbergame_data.tab',usecols=['set','target','rating'])
sets=sorted(d.set.unique())
norm=lambda s: tuple(sorted({int(x) for x in str(s).replace(' ','').split('_')}))
e1=np.load('data/e1_predsB.npz')
for key in ['math','math_p_intfit','oeis_per_set','intervals_only']:
    MP=e1[key]; si={}
    for i,s in enumerate(sets):
        k=norm(s)
        if len(k)==1: si[k[0]]=i
    xs=sorted(si)
    L={}
    for x in xs:
        for y in xs:
            if x==y: continue
            a=MP[si[x]][y-1]; b=MP[si[y]][x-1]
            if a>1e-12 and b>1e-12 and np.isfinite(a) and np.isfinite(b): L[(x,y)]=np.log(a)-np.log(b)
    bad=[L[(x,y)]+L[(y,z)]+L[(z,x)] for x,y,z in itertools.combinations(xs,3)
         if (x,y) in L and (y,z) in L and (z,x) in L]
    bad=np.array(bad)
    nan=np.isnan(MP[[si[x] for x in xs]]).sum()
    print('%-16s triples=%5d  max|sum|=%.3e  mean=%.3e   (nan in rows: %d)'%(key,len(bad),np.abs(bad).max() if len(bad) else -1,np.abs(bad).mean() if len(bad) else -1,nan))
