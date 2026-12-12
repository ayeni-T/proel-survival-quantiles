import sys, json, numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import run_realdata as R
from proel import Fit, el_ci, na_se
from scipy.stats import chi2
C95 = float(chi2.ppf(0.95, 1))
res = json.load(open(sys.argv[1]))

def scan(F, c, cut, pb, lo_id, hi_id, d0, se):
    grid = np.unique(np.clip(np.concatenate([d0 + se*np.linspace(-15,15,241), np.linspace(lo_id,hi_id,121), [lo_id,hi_id,d0]]), lo_id, hi_id))
    L = np.array([F.profile(x, c, pb)[0] for x in grid]); acc = L <= cut
    k0 = int(np.argmin(np.abs(grid-d0))); a=b=k0
    while a>0 and acc[a-1]: a-=1
    while b<len(grid)-1 and acc[b+1]: b+=1
    ncomp = int(np.sum(np.diff(np.concatenate([[0],acc.astype(int),[0]]))==1))
    def ref(xi, xo):
        for _ in range(60):
            m=0.5*(xi+xo)
            if F.profile(m,c,pb)[0]<=cut: xi=m
            else: xo=m
        return 0.5*(xi+xo)
    lo = ref(grid[a],grid[a-1]) if a>0 else None
    hi = ref(grid[b],grid[b+1]) if b<len(grid)-1 else None
    return lo, hi, ncomp, float(L[0]), float(L[-1])

tot = dict(n=0, both=0, maxdiff=0.0, nd=0, nd_agree=0, failed=0, multi=0)
for loader in (R.load_veteran, R.load_gbsg2, R.load_lung):
    name,T,d,Z,g1 = loader()
    F = Fit(T[g1],d[g1],Z[g1],T[~g1],d[~g1],Z[~g1],mode=2,kappa=0.7)
    lo_id, hi_id = -float(T[~g1].max()), float(T[g1].max())
    rec = res[name]; cv = rec['band']['cv95']
    checks = []
    for p,r in rec['point'].items():
        if r is None: continue
        checks += [(float(p), C95, True, r['PROEL'], 'PROEL'), (float(p), C95, False, r['PLEL'], 'PLEL')]
    for x in rec['band']['curve']:
        checks += [(x['p'], C95, True, x['pw'], 'pw'), (x['p'], cv, True, x['band'], 'band')]
    for p, cut, pb, ci, lab in checks:
        c = -np.log(1-p); d0 = F.dhat(c); se = na_se(F, c)
        slo, shi, ncomp, Llo, Lhi = scan(F, c, cut, pb, lo_id, hi_id, d0, se)
        tot['n'] += 1; tot['multi'] += ncomp > 1
        for e, s, lim, side in ((ci[0], slo, lo_id, 'lo'), (ci[1], shi, hi_id, 'hi')):
            beyond = (not np.isfinite(e)) or (e < lim if side=='lo' else e > lim)
            if s is None:
                tot['nd'] += 1; tot['nd_agree'] += bool(beyond)
                if not beyond: print('DISAGREE nd', name, p, lab, side, e)
            elif beyond:
                tot['failed'] += 1; print('FAILED', name, p, lab, side, e, s)
            else:
                tot['both'] += 1; tot['maxdiff'] = max(tot['maxdiff'], abs(e-s))
                if abs(e-s) > 1e-4: print('DIFF', name, p, lab, side, e, s)
    print(name, 'done', flush=True)
print(tot)
