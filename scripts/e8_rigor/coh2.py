"""Hypothesis-space-free test of strong-sampling Bayes, done correctly.

For one-example sets, strong sampling implies Phi(x,y) = C({x,y})/C({x}).  C({x,y}) is symmetric, so it
absorbs the symmetric part of log Phi entirely.  ALL the empirical content sits in the antisymmetric part:

      L(x,y) := log Phi(x,y) - log Phi(y,x)  must equal  a_y - a_x,   a_x := log C({x}).

So the Bayesian framework -- for EVERY prior over EVERY hypothesis space -- says the antisymmetric matrix L
is a discrete gradient, i.e. curl-free: L(x,y)+L(y,z)+L(z,x)=0.  This is a linear hypothesis:
1485 observations (pairs), 54 free parameters.  Verified exact (1e-16) on a random Bayesian model, and to
float32 precision on the project's own fitted models.

Test = weighted least squares for a, then weighted RSS vs chi2.  Noise: delta method on binomial counts,
var(log p-hat) = (1-p)/(n p).  Calibrated by positive and negative controls run through the same pipeline.
"""
import numpy as np, pandas as pd, itertools
from scipy.stats import chi2
d=pd.read_csv('raw/bigelow/numbergame_data.tab',usecols=['set','target','rating'])
sets=sorted(d.set.unique()); norm=lambda s: tuple(sorted({int(x) for x in str(s).replace(' ','').split('_')}))
d['k']=d.set.map(norm)
sing={k[0]:g for k,g in d.groupby('k') if len(k)==1}
xs=sorted(sing); M=len(xs); ix={x:i for i,x in enumerate(xs)}
Ksum=np.zeros((M,M)); Ntot=np.zeros((M,M))
for x,g in sing.items():
    a=g.groupby('target').rating.agg(['sum','count'])
    for y in xs:
        if y!=x and y in a.index:
            Ksum[ix[x],ix[y]]=a.loc[y,'sum']; Ntot[ix[x],ix[y]]=a.loc[y,'count']
print('judgments: %d ordered pairs, participants per judgment: median %.0f, min %.0f'%((Ntot>0).sum(),np.median(Ntot[Ntot>0]),Ntot[Ntot>0].min()))
def test(K,N,label,verbose=True):
    rows=[];L=[];W=[]
    for i,j in itertools.combinations(range(M),2):
        if N[i,j]<1 or N[j,i]<1: continue
        kij,kji=K[i,j],K[j,i]
        if kij<1 or kji<1: continue                      # log undefined at 0
        pij,pji=kij/N[i,j], kji/N[j,i]
        v=(1-pij)/(N[i,j]*pij)+(1-pji)/(N[j,i]*pji)       # delta-method variance of L
        if v<=0: continue
        r=np.zeros(M); r[j]+=1; r[i]-=1                   # L(i,j) = a_j - a_i
        rows.append(r); L.append(np.log(pij)-np.log(pji)); W.append(1.0/v)
    A=np.array(rows); L=np.array(L); W=np.array(W)
    A=A[:,1:]                                             # fix a_0 = 0 (scale)
    sw=np.sqrt(W)[:,None]
    coef,*_=np.linalg.lstsq(A*sw,L*np.sqrt(W),rcond=None)
    resid=L-A@coef
    rss=float((W*resid**2).sum()); dfree=len(L)-A.shape[1]
    if verbose:
        print('%-42s pairs=%4d df=%4d  weighted RSS/df=%7.2f  p=%.3g  rms curl=%.3f'
              %(label,len(L),dfree,rss/dfree,chi2.sf(rss,dfree),np.sqrt((resid**2).mean())))
    return rss/dfree
# --- controls through the identical pipeline ---
e1=np.load('data/e1_predsB.npz'); si={}
for i,s in enumerate(sets):
    kk=norm(s)
    if len(kk)==1: si[kk[0]]=i
def phi_from(arr):
    P=np.zeros((M,M))
    for x in xs:
        for y in xs:
            if x!=y: P[ix[x],ix[y]]=arr[si[x]][y-1]
    return P
rng=np.random.default_rng(0)
for nm,key in (('POSITIVE CONTROL: Tenenbaum rules+int','math_p_intfit'),('POSITIVE CONTROL: OEIS-Bayes','oeis_per_set')):
    P=np.clip(phi_from(e1[key]),1e-6,1-1e-6)
    vals=[test(rng.binomial(Ntot.astype(int),P),Ntot,nm,verbose=(r==0)) for r in range(3)]
    print('   (3 sims: %s)'%np.round(vals,2))
SIMm=np.zeros((M,M))
for x in xs:
    for y in xs:
        if x!=y: SIMm[ix[x],ix[y]]=np.clip(0.9*np.exp(-abs(x-y)/12.0),0.01,0.99)
test(rng.binomial(Ntot.astype(int),SIMm),Ntot,'NEGATIVE CONTROL: symmetric similarity')
print()
test(Ksum,Ntot,'*** HUMAN DATA ***')
