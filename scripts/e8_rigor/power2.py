"""Power analysis for the coherence test: how many responses per judgment are needed?
Negative control must GENUINELY violate curl-freeness (a symmetric model does not: L=0 is curl-free).
Build Phi with an injected cyclic asymmetry of controlled size and sweep the sample size."""
import numpy as np, itertools
from scipy.stats import chi2
rng=np.random.default_rng(0)
M=55
def run(K,N):
    rows=[];L=[];W=[]
    for i,j in itertools.combinations(range(M),2):
        kij,kji=K[i,j],K[j,i]
        if kij<1 or kji<1: continue
        pij,pji=kij/N[i,j],kji/N[j,i]
        v=(1-pij)/(N[i,j]*pij)+(1-pji)/(N[j,i]*pji)
        if v<=0: continue
        r=np.zeros(M); r[j]+=1; r[i]-=1
        rows.append(r); L.append(np.log(pij)-np.log(pji)); W.append(1/v)
    A=np.array(rows)[:,1:]; L=np.array(L); W=np.array(W); sw=np.sqrt(W)
    coef,*_=np.linalg.lstsq(A*sw[:,None],L*sw,rcond=None)
    res=L-A@coef; rss=float((W*res**2).sum()); df=len(L)-A.shape[1]
    return rss/df, chi2.sf(rss,df), len(L)
# coherent base: Phi = C(x,y)/C(x) from a random prior (guaranteed curl-free)
U=M; Hn=3000
S=rng.random((Hn,U))<0.35; S=S[S.sum(1)>=3]
w=rng.random(len(S)); q=w/S.sum(1)
C=np.zeros((U,U))
for x in range(U):
    for y in range(U): C[x,y]=q[S[:,x]&S[:,y]].sum()
Cx=np.array([q[S[:,x]].sum() for x in range(U)])
Phi0=np.clip(C/Cx[:,None],0.02,0.95); np.fill_diagonal(Phi0,0)
# inject curl: multiply log-odds by a cyclic (non-gradient) field of magnitude delta
th=np.arange(U)*2*np.pi/U
def curl_phi(delta):
    Z=delta*np.sin(th[None,:]-th[:,None])        # antisymmetric, NOT a gradient
    return np.clip(Phi0*np.exp(Z),0.01,0.97)
print('sample size sweep: can we detect injected incoherence?')
print('%8s %8s   %-28s %-28s'%('n/judg','delta','coherent base RSS/df (p)','curl-violating RSS/df (p)'))
for n in (10,30,100,300,1000):
    N=np.full((M,M),n,float)
    r0=np.mean([run(rng.binomial(n,Phi0),N)[0] for _ in range(3)])
    for delta in (0.3,0.6):
        P=curl_phi(delta)
        vals=[run(rng.binomial(n,P),N) for _ in range(3)]
        rd=np.mean([v[0] for v in vals]); pd_=np.mean([v[1] for v in vals])
        print('%8d %8.1f   %-28s %-28s'%(n,delta,'%.2f'%r0,'%.2f  (p=%.1e)'%(rd,pd_)))
