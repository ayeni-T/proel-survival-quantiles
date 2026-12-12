import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from scipy.stats import chi2
from run_realdata import load_veteran, load_gbsg2, load_lung
def pl(b, groups):  # Breslow partial loglik, grad, hess for strata list of (T,d,Z)
    ll=0; g=np.zeros(len(b)); H=np.zeros((len(b),len(b)))
    for T,d,Z in groups:
        eta=Z@b; w=np.exp(eta)
        for j in np.where(d==1)[0]:
            R=T>=T[j]; s0=w[R].sum(); s1=(w[R,None]*Z[R]).sum(0); s2=(w[R,None,None]*Z[R,:,None]*Z[R,None,:]).sum(0)
            ll+=eta[j]-np.log(s0); g+=Z[j]-s1/s0; H-= s2/s0-np.outer(s1,s1)/s0**2
    return ll,g,H
def fit(groups,p):
    b=np.zeros(p)
    for _ in range(50):
        ll,g,H=pl(b,groups); st=np.linalg.solve(H,g); b=b-st
        if np.abs(st).max()<1e-10: break
    return pl(b,groups)[0],b
for L in (load_veteran,load_gbsg2,load_lung):
    name,T,d,Z,g1=L(); p=Z.shape[1]
    G=[(T[g1],d[g1],Z[g1]),(T[~g1],d[~g1],Z[~g1])]
    l0,b0=fit(G,p); l1,_=fit(G[:1],p); l2,_=fit(G[1:],p)
    lr=2*(l1+l2-l0); print(name, 'df',p,'LR %.2f p=%.3f'%(lr,chi2.sf(lr,p)), np.round(b0,3))
