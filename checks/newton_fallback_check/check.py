"""Counts Newton fallbacks of the beta-update in the real-data analysis (Supplementary Section S1.2).
Uses an instrumented copy of proel.py whose stat_fixed also returns an exit code
(0 converged, 1 non-finite Hessian/gradient, 2 non-finite step, 3 no improving step, 4 iteration cap,
9 infeasible constraint).   Run from the repository root:  python checks/newton_fallback_check/check.py"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(1, os.path.join(HERE, '..', '..'))
import proel_instrumented as proel
sys.modules['proel'] = proel          # run_realdata then uses the instrumented engine
import numpy as np, json, time
from scipy.stats import chi2
from proel import Fit, el_ci, na_se, band_critical_values
from run_realdata import load_veteran, load_gbsg2, load_lung
codes_all=[]; at_limits=[]; out={}
for loader in (load_lung, load_veteran, load_gbsg2):
    name,T,d,Z,g1=loader()
    F=Fit(T[g1],d[g1],Z[g1],T[~g1],d[~g1],Z[~g1],mode=2,kappa=0.7)
    lims=[]  # (p, cutoff, limit)
    for p in (0.25,0.5,0.75):
        c=-np.log(1-p)
        if not F.estimable(c): continue
        se=na_se(F,c); ci=el_ci(F,c,[chi2.ppf(.95,1)],True,se)[0]
        lims += [(p,'pw',x) for x in ci]
        print(name,p,np.round(ci,1))
    pmax=min(1-np.exp(-min(F.maxLam(0),F.maxLam(1))),0.80)
    grid=np.round(np.arange(0.10,np.floor(pmax*40)/40+1e-9,0.025),3)
    cv=band_critical_values(F,list(grid),(0.95,))[0]
    for p in grid:
        c=-np.log(1-p); se=na_se(F,c)
        pw,bd=el_ci(F,c,[chi2.ppf(.95,1),cv],True,se)
        lims += [(p,'pw',x) for x in pw]+[(p,'band',x) for x in bd]
    codes_all += proel.LOG; nrun=len(proel.LOG); proel.LOG.clear()
    # re-evaluate profile at each determined limit; record code at argmin q and all codes in that profile
    nlim=0; bad_arg=0; bad_any=0
    for p,kind,x in lims:
        if x is None or not np.isfinite(x): continue
        c=-np.log(1-p); proel.LOG.clear()
        val,bq=F.profile(x,c,True)
        any_bad=any(k!=0 for k in proel.LOG)
        proel.LOG.clear(); F.L(bq+x,bq,c,True); argcode=proel.LOG[-1]
        nlim+=1; bad_arg+= argcode!=0; bad_any+=any_bad
    out[name]=dict(evals=nrun, limits=nlim, fallback_at_argmin=bad_arg, fallback_anywhere_in_profile=bad_any)
    print(name,out[name])
from collections import Counter
print("all PROEL evaluations during the analysis:",len(codes_all),Counter(codes_all))
json.dump(out,open(os.path.join(HERE,'hess_result.json'),'w'),indent=1)
