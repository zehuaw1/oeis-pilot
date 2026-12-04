import numpy as np, pandas as pd, itertools, json
d=pd.read_csv('raw/bigelow/numbergame_data.tab',usecols=['set','target','rating','id'])
sets=sorted({tuple(sorted({int(x) for x in str(s).replace(' ','').split('_')})) for s in d.set.unique()})
print('n distinct example sets', len(sets))
S=[set(s) for s in sets]
nested=[(a,b) for (i,a),(j,b) in itertools.permutations(list(enumerate(sets)),2) if set(a)<set(b)]
print('NESTED pairs X subset of X+:', len(nested))
for a,b in nested[:15]: print('   ',a,'->',b)
# "V" patterns: X, X+{y}, X+{z}
from collections import defaultdict
sup=defaultdict(list)
for a,b in nested:
    if len(b)==len(a)+1: sup[a].append(b)
V=[(a,v) for a,v in sup.items() if len(v)>=2]
print('V patterns (X with >=2 one-element extensions):', len(V))
for a,v in V[:10]: print('   ',a,'->',v)
# same-size overlapping pairs
same=[(a,b) for a,b in itertools.combinations(sets,2) if len(a)==len(b)>=2 and len(set(a)&set(b))>0]
print('same-size overlapping pairs:', len(same))
print('  examples:', same[:8])
# diamonds
dia=[(a,y,z) for a,v in V for y,z in itertools.combinations(v,2) if tuple(sorted(set(y)|set(z))) in set(sets)]
print('full diamonds (X, X+y, X+z, X+yz all present):', len(dia))
for t in dia[:8]: print('   ',t)
