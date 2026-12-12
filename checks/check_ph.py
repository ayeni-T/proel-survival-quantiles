import sys,os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from scipy.stats import chi2, rankdata
from run_realdata import load_veteran, load_gbsg2, load_lung
def fit(G,p):
    b=np.zeros(p)
    for _ in range(60):
        g=np.zeros(p);H=np.zeros((p,p))
        for T,d,Z in G:
            w=np.exp(Z@b)
            for j in np.where(d==1)[0]:
                R=T>=T[j]; s0=w[R].sum(); s1=(w[R,None]*Z[R]).sum(0); s2=(w[R,None,None]*Z[R,:,None]*Z[R,None,:]).sum(0)
                g+=Z[j]-s1/s0; H-=s2/s0-np.outer(s1,s1)/s0**2
        st=np.linalg.solve(H,g); b-=st
        if np.abs(st).max()<1e-10: break
    return b,np.linalg.inv(-H)
def zph(G,p):
    b,V=fit(G,p); res=[];times=[]
    for T,d,Z in G:
        w=np.exp(Z@b)
        for j in np.where(d==1)[0]:
            R=T>=T[j]; s0=w[R].sum(); s1=(w[R,None]*Z[R]).sum(0)
            res.append(Z[j]-s1/s0); times.append(T[j])
    r=np.array(res); g=rankdata(times); g=g-g.mean(); D=len(g)
    u=g@r                                   # score for beta(t)=beta+theta*g(t)
    T_glob=float(u@V@u*D/(g@g))
    T_k=[float(u[k]**2*D*V[k,k]/(g@g)) for k in range(p)]
    return T_glob, chi2.sf(T_glob,p), [chi2.sf(t,1) for t in T_k]
for L in (load_veteran,load_gbsg2,load_lung):
    name,T,d,Z,g1=L(); p=Z.shape[1]
    G=[(T[g1],d[g1],Z[g1]),(T[~g1],d[~g1],Z[~g1])]
    tg,pg,pk=zph(G,p); print(name,'global T=%.2f df=%d p=%.3f'%(tg,p,pg),'per-cov',np.round(pk,3))
