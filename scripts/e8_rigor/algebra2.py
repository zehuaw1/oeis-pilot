"""Is the identity  log Phi(x,y) - log Phi(y,x) = a_y - a_x  actually implied by strong-sampling Bayes?
Checked exactly, on a random hypothesis space with a random prior, in a small universe."""
import numpy as np, itertools
rng=np.random.default_rng(0)
U=12; H=400
S=rng.random((H,U))<0.45
S=S[S.sum(1)>=2]
w=rng.random(len(S)); w/=w.sum()
sz=S.sum(1).astype(float)
# n = 1: posterior over h proportional to w_h * |h|^-1 * 1[x in h]
q=w/sz                                  # the tilted measure q(h) = p(h)|h|^-1
C=np.zeros((U,U))                       # C[x,y] = sum over h containing both
for x in range(U):
    for y in range(U):
        C[x,y]=q[(S[:,x])&(S[:,y])].sum()
Cx=np.array([q[S[:,x]].sum() for x in range(U)])
Phi=np.zeros((U,U))
for x in range(U):
    for y in range(U):
        if x!=y: Phi[x,y]=C[x,y]/Cx[x]   # P(y in concept | example x)
L=np.full((U,U),np.nan)
for x in range(U):
    for y in range(U):
        if x!=y and Phi[x,y]>0 and Phi[y,x]>0: L[x,y]=np.log(Phi[x,y])-np.log(Phi[y,x])
bad=[]
for x,y,z in itertools.combinations(range(U),3):
    if not np.isnan(L[x,y]+L[y,z]+L[z,x]): bad.append(L[x,y]+L[y,z]+L[z,x])
bad=np.array(bad)
print('RANDOM prior, strong sampling, n=1')
print('  triples: %d   max|L_xy+L_yz+L_zx| = %.3e'%(len(bad),np.abs(bad).max()))
print('  -> identity %s'%('HOLDS (so the theory is right)' if np.abs(bad).max()<1e-9 else 'FAILS (theory wrong)'))
# verify the predicted rank-1 antisymmetric form directly: L_xy should equal a_y - a_x with a = log Cx
a=np.log(Cx)
pred=a[None,:]-a[:,None]
m=~np.isnan(L)
print('  max|L - (a_y - a_x)| over observed entries = %.3e'%np.abs(L[m]-pred[m]).max())
