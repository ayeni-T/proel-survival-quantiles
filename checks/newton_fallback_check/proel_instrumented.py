"""
Profile empirical likelihood (PROEL) for the difference of survival quantiles
Delta(p) = Q_1(p) - Q_2(p) under a stratified Cox model with common beta.

Everything here is analytic/numerical; there is no resampling anywhere.

Notation follows the derivation file (Steps 2-4):
  p_ij = delta_ij / (R_ij(beta) + mu_i g_ij),  constraint  sum_j p_ij g_ij = c_p,
  log EL ratio = -sum delta log[(R(beta_c)+mu g)/R(beta_hat)]
                 + sum delta (beta_c-beta_hat)'Z + c_p(mu_1+mu_2).

Two versions of the constraint indicator g_ij(tau):
  mode 0 ("step")  : g_ij = I(T_ij <= tau)       (raw Breslow; step function in tau)
  mode 1 ("interp"): g_ij is the weight of jump j in the piecewise-linear interpolation
                     of the Breslow estimator between consecutive event times, so that
                     sum_j p_ij g_ij(tau) is continuous in tau.  Asymptotically
                     identical (the difference is O(1/n)), but removes the lattice
                     effect of profiling a step function.
Two treatments of beta:
  profile_beta=True  : beta re-estimated under the constraints  -> PROEL
  profile_beta=False : beta held at the partial-likelihood beta_hat -> plug-in EL (PLEL)
"""
import math
import numpy as np
LOG = []
from numba import njit

# ----------------------------------------------------------------------------
# low-level kernels
# ----------------------------------------------------------------------------

@njit(cache=True)
def _risk(Z, beta, evidx):
    """Risk-set sums R^(0), R^(1), R^(2) evaluated at the event times (data sorted by T)."""
    n, k = Z.shape
    eb = np.empty(n)
    for j in range(n):
        s = 0.0
        for a in range(k):
            s += Z[j, a] * beta[a]
        eb[j] = np.exp(s)
    m = evidx.shape[0]
    R0 = np.empty(m); R1 = np.empty((m, k)); R2 = np.empty((m, k, k))
    s0 = 0.0; s1 = np.zeros(k); s2 = np.zeros((k, k))
    e = m - 1
    for j in range(n - 1, -1, -1):
        s0 += eb[j]
        for a in range(k):
            s1[a] += Z[j, a] * eb[j]
            for b in range(k):
                s2[a, b] += Z[j, a] * Z[j, b] * eb[j]
        # evidx holds, for each event, the first index of its tie block, so the
        # risk set {T_k >= T_e} is complete under ties (Breslow convention)
        while e >= 0 and evidx[e] == j:
            R0[e] = s0
            for a in range(k):
                R1[e, a] = s1[a]
                for b in range(k):
                    R2[e, a, b] = s2[a, b]
            e -= 1
    return R0, R1, R2


@njit(cache=True)
def _gvec(Te, tau, mode, h):
    """Constraint weights over the event times Te (ascending)."""
    m = Te.shape[0]
    g = np.zeros(m)
    if mode == 2:
        # smoothed indicator on the log-time scale: Phi((log tau - log T)/h)
        if tau <= 0:
            return g
        lt = math.log(tau)
        for j in range(m):
            g[j] = 0.5 * (1.0 + math.erf((lt - math.log(Te[j])) / (h * 1.4142135623730951)))
        return g
    if mode == 0:
        for j in range(m):
            if Te[j] <= tau:
                g[j] = 1.0
        return g
    prev = 0.0
    for j in range(m):
        if Te[j] <= tau:
            g[j] = 1.0
            prev = Te[j]
        else:
            g[j] = (tau - prev) / (Te[j] - prev) if (tau > prev and Te[j] > prev) else 0.0
            break
    return g


@njit(cache=True)
def _solve_mu(R0, g, c):
    """Solve sum_j g_j/(R0_j + mu g_j) = c for mu (unique root; LHS decreasing in mu)."""
    m = R0.shape[0]
    lo = -1e300
    anyg = False
    for j in range(m):
        if g[j] > 0:
            anyg = True
            v = -R0[j] / g[j]
            if v > lo:
                lo = v
    if not anyg:
        return np.nan
    # bracket: f(lo+) = +inf ; find hi with f(hi) < 0
    hi = max(0.0, lo) + 1.0
    for _ in range(200):
        s = 0.0
        for j in range(m):
            if g[j] > 0:
                den = R0[j] + hi * g[j]
                if den <= 0.0:
                    s = np.inf
                    break
                s += g[j] / den
        if s < c:
            break
        hi = lo + 2.0 * (hi - lo)
    # start inside
    mu = 0.0 if (0.0 > lo and 0.0 < hi) else 0.5 * (lo + hi)
    for _ in range(200):
        s = 0.0; ds = 0.0
        pole = False
        for j in range(m):
            if g[j] > 0:
                den = R0[j] + mu * g[j]
                if den <= 0.0:
                    pole = True
                    break
                s += g[j] / den
                ds -= (g[j] / den) ** 2
        if pole:
            # at/below the pole: move right inside the bracket
            lo = mu
            mu = 0.5 * (lo + hi)
            if hi - lo <= 1e-300:
                break
            continue
        f = s - c
        if f > 0:
            lo = mu
        else:
            hi = mu
        if abs(f) < 1e-13 * max(1.0, c):
            break
        if ds == 0.0 or not np.isfinite(ds):
            step = 0.5 * (lo + hi)
        else:
            step = mu - f / ds
        if step <= lo or step >= hi:
            step = 0.5 * (lo + hi)
        if abs(step - mu) < 1e-15 * max(1.0, abs(mu)):
            mu = step
            break
        mu = step
    return mu


@njit(cache=True)
def _stratum_terms(Z, Ze, evidx, Te, beta, tau, c, mode, h):
    """Returns value v_i(beta), gradient, Hessian (with mu_i profiled out) for one stratum."""
    k = Z.shape[1]
    R0, R1, R2 = _risk(Z, beta, evidx)
    g = _gvec(Te, tau, mode, h)
    mu = _solve_mu(R0, g, c)
    m = R0.shape[0]
    val = 0.0
    grad = np.zeros(k); H = np.zeros((k, k))
    if np.isnan(mu):
        return -np.inf, grad, H, mu
    a = np.zeros(k); bden = 0.0
    for j in range(m):
        den = R0[j] + mu * g[j]
        if den <= 0:
            return -np.inf, grad, H, mu
        s = 0.0
        for q in range(k):
            s += beta[q] * Ze[j, q]
        val += s - np.log(den)
        for q in range(k):
            grad[q] += Ze[j, q] - R1[j, q] / den
            for r in range(k):
                H[q, r] -= R2[j, q, r] / den - (R1[j, q] / den) * (R1[j, r] / den)
        if g[j] > 0:
            for q in range(k):
                a[q] += (g[j] / den) * (R1[j, q] / den)
            bden += (g[j] / den) ** 2
    val += mu * c
    # implicit derivative of mu wrt beta: dmu/dbeta = -a/bden ; H += a dmu' ... (see notes)
    if bden > 0:
        for q in range(k):
            for r in range(k):
                H[q, r] -= a[q] * a[r] / bden
    return val, grad, H, mu


@njit(cache=True)
def _unc_terms(Z, Ze, evidx, beta):
    k = Z.shape[1]
    R0, R1, R2 = _risk(Z, beta, evidx)
    m = R0.shape[0]
    val = 0.0; grad = np.zeros(k); H = np.zeros((k, k))
    for j in range(m):
        s = 0.0
        for q in range(k):
            s += beta[q] * Ze[j, q]
        val += s - np.log(R0[j])
        for q in range(k):
            grad[q] += Ze[j, q] - R1[j, q] / R0[j]
            for r in range(k):
                H[q, r] -= R2[j, q, r] / R0[j] - R1[j, q] * R1[j, r] / (R0[j] ** 2)
    return val, grad, H


@njit(cache=True)
def _cons_value(Z1, Ze1, ev1, Te1, Z2, Ze2, ev2, Te2, beta, tau1, tau2, c, mode, h1, h2):
    v1, g1, H1, m1 = _stratum_terms(Z1, Ze1, ev1, Te1, beta, tau1, c, mode, h1)
    v2, g2, H2, m2 = _stratum_terms(Z2, Ze2, ev2, Te2, beta, tau2, c, mode, h2)
    return v1 + v2, g1 + g2, H1 + H2


@njit(cache=True)
def stat_fixed(Z1, Ze1, ev1, Te1, Z2, Ze2, ev2, Te2, bhat, f0,
               tau1, tau2, c, mode, profile_beta, h1, h2):
    """-2 log R(tau1, tau2): EL ratio for Lambda_10(tau1)=c and Lambda_20(tau2)=c."""
    beta = bhat.copy()
    f, gr, H = _cons_value(Z1, Ze1, ev1, Te1, Z2, Ze2, ev2, Te2, beta, tau1, tau2, c, mode, h1, h2)
    code = 0
    if not np.isfinite(f):
        return np.inf, 9
    if profile_beta:
        code = 4
        k = beta.shape[0]
        for it in range(50):
            # Guard: at extreme candidate values the risk-set ratios can overflow. Stopping
            # here returns the statistic at the current beta, which is an upper bound on the
            # beta-profiled statistic (profiling over beta can only lower it).
            if not (np.all(np.isfinite(H)) and np.all(np.isfinite(gr))):
                code = 1
                break
            step = np.linalg.solve(H, -gr)  # H negative definite near optimum
            if not np.all(np.isfinite(step)):
                code = 2
                break
            t = 1.0
            improved = False
            for _ in range(30):
                nb = beta + t * step
                nf, ng, nH = _cons_value(Z1, Ze1, ev1, Te1, Z2, Ze2, ev2, Te2,
                                         nb, tau1, tau2, c, mode, h1, h2)
                if np.isfinite(nf) and nf >= f - 1e-12 and np.all(np.isfinite(ng)) \
                        and np.all(np.isfinite(nH)):
                    improved = True
                    break
                t *= 0.5
            if not improved:
                code = 3
                break
            dec = nf - f
            beta = nb; f = nf; gr = ng; H = nH
            if dec < 1e-11 and np.max(np.abs(gr)) < 1e-8:
                code = 0
                break
    return max(0.0, 2.0 * (f0 - f)), code


# ----------------------------------------------------------------------------
# data handling
# ----------------------------------------------------------------------------

class Stratum:
    def __init__(self, T, d, Z):
        o = np.argsort(T, kind="mergesort")
        self.T = np.ascontiguousarray(T[o], dtype=np.float64)
        self.d = np.ascontiguousarray(d[o], dtype=np.int64)
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[:, None]
        self.Z = np.ascontiguousarray(Z[o])
        ev = np.nonzero(self.d == 1)[0]
        self.Te = np.ascontiguousarray(self.T[ev])
        self.Ze = np.ascontiguousarray(self.Z[ev])
        # risk-set start index for each event (first index with T >= T_e)
        self.evidx = np.ascontiguousarray(
            np.searchsorted(self.T, self.Te, side="left").astype(np.int64))
        self.n = len(T)

    def args(self):
        return (self.Z, self.Ze, self.evidx, self.Te)


def fit_cox(s1, s2, k):
    beta = np.zeros(k)
    for _ in range(100):
        v1, g1, H1 = _unc_terms(*s1.args()[:3], beta)
        v2, g2, H2 = _unc_terms(*s2.args()[:3], beta)
        g = g1 + g2; H = H1 + H2
        step = np.linalg.solve(H, -g)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-12:
            break
    v1, g1, H1 = _unc_terms(*s1.args()[:3], beta)
    v2, g2, H2 = _unc_terms(*s2.args()[:3], beta)
    return beta, v1 + v2, -(H1 + H2)


class Fit:
    """Unconstrained stratified Cox fit and everything needed for inference.

    mode: 0 = raw indicator, 1 = linear interpolation, 2 = kernel-smoothed indicator
    kappa: bandwidth constant for mode 2, h_i = kappa * sd(event times_i) * D_i^(-1/3)
    """

    def __init__(self, T1, d1, Z1, T2, d2, Z2, mode=2, kappa=1.0, window=True, pad=15):
        from scipy.optimize import brentq
        self._brentq = brentq
        self.s = [Stratum(T1, d1, Z1), Stratum(T2, d2, Z2)]
        k = self.s[0].Z.shape[1]
        self.k = k
        self.mode = mode
        self.window = window; self.pad = pad
        self.bhat, self.f0, self.info = fit_cox(self.s[0], self.s[1], k)
        self.N = self.s[0].n + self.s[1].n
        self.jump, self.R0, self.R1 = [], [], []
        for s in self.s:
            R0, R1, _ = _risk(s.Z, self.bhat, s.evidx)
            self.R0.append(R0); self.R1.append(R1); self.jump.append(1.0 / R0)
        self.Iinv = np.linalg.inv(self.info)
        self.h = [kappa * np.std(np.log(s.Te)) * len(s.Te) ** (-1.0 / 3.0) if mode == 2 else 0.0
                  for s in self.s]

    # -------- Breslow / quantile point estimates
    def Lam(self, i, t):
        g = _gvec(self.s[i].Te, float(t), self.mode, self.h[i])
        return float(np.dot(g, self.jump[i]))

    def maxLam(self, i):
        return float(np.sum(self.jump[i]))

    def quantile(self, i, c, mode=None):
        mode = self.mode if mode is None else mode
        Te = self.s[i].Te; cum = np.cumsum(self.jump[i])
        if cum[-1] < c:
            return np.nan
        if mode == 2:
            h = self.h[i]
            f = lambda t: float(np.dot(_gvec(Te, t, 2, h), self.jump[i])) - c
            lo, hi = Te[0] * np.exp(-8 * h), Te[-1] * np.exp(8 * h)
            if f(hi) < 0:
                return np.nan
            return self._brentq(f, lo, hi, xtol=1e-12)
        k = int(np.searchsorted(cum, c - 1e-14))
        if mode == 0:
            return float(Te[k])
        prevT = Te[k - 1] if k > 0 else 0.0
        prevC = cum[k - 1] if k > 0 else 0.0
        return float(prevT + (c - prevC) / (cum[k] - prevC) * (Te[k] - prevT))

    def estimable(self, c):
        return self.maxLam(0) > c and self.maxLam(1) > c   # strict: smoothed hazard reaches maxLam only as t -> inf

    def dhat(self, c):
        return self.quantile(0, c) - self.quantile(1, c)

    # -------- EL statistics
    def L(self, tau1, tau2, c, profile_beta=True):
        a1 = self.s[0].args(); a2 = self.s[1].args()
        v, code = stat_fixed(*a1, *a2, self.bhat, self.f0, float(tau1), float(tau2),
                          float(c), int(self.mode), bool(profile_beta),
                          float(self.h[0]), float(self.h[1]))
        if profile_beta:
            LOG.append(code)
        return v

    def profile(self, delta, c, profile_beta=True):
        """-2 log R^P(delta) = min_q L(q+delta, q).  Returns (value, argmin q)."""
        qgrid = self._qcand(delta, c)
        if len(qgrid) == 0:
            return np.inf, np.nan
        vals = np.array([self.L(q + delta, q, c, profile_beta) for q in qgrid])
        t = int(np.argmin(vals)); best = vals[t]; bq = qgrid[t]
        if self.mode != 0 and np.isfinite(best):
            lo = qgrid[max(t - 1, 0)]; hi = qgrid[min(t + 1, len(qgrid) - 1)]
            gr = 0.5 * (np.sqrt(5) - 1)
            a, b = lo, hi
            x1 = b - gr * (b - a); x2 = a + gr * (b - a)
            f1 = self.L(x1 + delta, x1, c, profile_beta)
            f2 = self.L(x2 + delta, x2, c, profile_beta)
            for _ in range(60):
                if f1 < f2:
                    b, x2, f2 = x2, x1, f1
                    x1 = b - gr * (b - a); f1 = self.L(x1 + delta, x1, c, profile_beta)
                else:
                    a, x1, f1 = x1, x2, f2
                    x2 = a + gr * (b - a); f2 = self.L(x2 + delta, x2, c, profile_beta)
                if b - a < 1e-10 * max(1.0, abs(b)):
                    break
            for x, f in ((x1, f1), (x2, f2)):
                if f < best:
                    best, bq = f, x
        return best, bq

    def _qcand(self, delta, c, width=None):
        Te1, Te2 = self.s[0].Te, self.s[1].Te
        if self.mode == 2:
            q2 = self.quantile(1, c); q1 = self.quantile(0, c)
            # grid spanning both "anchors"; the profiled q lies between/near them
            a = np.nanmin([q2, q1 - delta]); b = np.nanmax([q2, q1 - delta])
            span = (b - a) + 3 * max(self.h) * max(abs(a), abs(b))
            grid = np.linspace(a - span, b + span, 41)
            lo = max(0.0, -delta) + 1e-12   # need q > 0 and q + delta > 0
            return grid[grid > lo]
        cand = np.unique(np.concatenate([Te2, Te1 - delta]))
        lo = max(Te2[0], Te1[0] - delta)
        cand = cand[cand >= lo - 1e-12]
        if self.window and len(cand) > 0:
            # The profiled minimizer lies between the two anchors Q2_hat and Q1_hat - delta
            # (each term of L_N increases away from its own anchor). Keep every breakpoint in
            # [a, b] plus `pad` breakpoints on either side; verified identical to the full scan.
            q2 = self.quantile(1, c, 0); q1 = self.quantile(0, c, 0)
            if np.isfinite(q1) and np.isfinite(q2):
                a = min(q2, q1 - delta); b = max(q2, q1 - delta)
                i0 = max(int(np.searchsorted(cand, a)) - self.pad, 0)
                i1 = min(int(np.searchsorted(cand, b, side="right")) + self.pad, len(cand))
                cand = cand[i0:i1]
        return cand

    # -------- closed-form variance pieces (NA and band critical values)
    def var_pieces(self, i, t):
        """sig2 = sum g/R0^2  (Breslow martingale variance),  b = sum g R1/R0^2."""
        g = _gvec(self.s[i].Te, float(t), self.mode, self.h[i])
        R0 = self.R0[i]; R1 = self.R1[i]
        sig2 = float(np.sum(g / R0 ** 2))
        b = (g[:, None] * R1 / (R0 ** 2)[:, None]).sum(0)
        return sig2, b

    def hazard_density(self, i, c):
        """lambda_i0(Q_i(p)) = 1 / (dQ_i/dc): difference quotient of the (smoothed)
        Breslow quantile function, span eps = 0.5 c D^(-1/5).
        eps_rule "trunc" (default, used in all reported results): the upper point is capped at
        0.999 * maxLam (one-sided near the end of follow-up).  eps_rule "sym": eps is shrunk so the
        quotient stays symmetric about c (sensitivity analysis only; set F.eps_rule = "sym")."""
        D = len(self.s[i].Te)
        eps = 0.5 * c * D ** (-0.2)
        top = 0.999 * self.maxLam(i)
        if getattr(self, "eps_rule", "trunc") == "sym":
            # symmetric quotient: shrink eps so that both c - eps and c + eps stay in range
            eps = min(eps, top - c, c - 1e-6)
            if eps <= 0:
                return np.nan
        lo = max(c - eps, 1e-6); hi = min(c + eps, top)
        if hi <= lo:
            return np.nan
        qlo = self.quantile(i, lo); qhi = self.quantile(i, hi)
        if not (qhi > qlo):
            return np.nan
        return (hi - lo) / (qhi - qlo)


# ----------------------------------------------------------------------------
# confidence intervals
# ----------------------------------------------------------------------------
from scipy.optimize import brentq as _brentq


def na_se(F, c):
    """Normal-approximation (Bahadur) standard error of dhat, full variance:
    Var = a1^2 V11 + a2^2 V22 - 2 a1 a2 V12, a_i = 1/lambda_i0(Q_i),
    V_ii = sigma_i^2 + b_i' I^-1 b_i,  V12 = b_1' I^-1 b_2."""
    q1 = F.quantile(0, c); q2 = F.quantile(1, c)
    s1, b1 = F.var_pieces(0, q1); s2, b2 = F.var_pieces(1, q2)
    l1 = F.hazard_density(0, c); l2 = F.hazard_density(1, c)
    a1, a2 = 1 / l1, 1 / l2
    V11 = s1 + b1 @ F.Iinv @ b1; V22 = s2 + b2 @ F.Iinv @ b2; V12 = b1 @ F.Iinv @ b2
    var = a1 ** 2 * V11 + a2 ** 2 * V22 - 2 * a1 * a2 * V12
    return float(np.sqrt(max(var, 0.0)))


def rho_hat(F, c):
    """Estimated PLEL scale factor rho(p) = Gamma(p,p) / (a1^2 sigma1^2 + a2^2 sigma2^2)
    (main text, eq. for rho): full Bahadur variance over its beta-known part."""
    q1 = F.quantile(0, c); q2 = F.quantile(1, c)
    s1, _ = F.var_pieces(0, q1); s2, _ = F.var_pieces(1, q2)
    a1 = 1 / F.hazard_density(0, c); a2 = 1 / F.hazard_density(1, c)
    den = a1 ** 2 * s1 + a2 ** 2 * s2
    num = na_se(F, c) ** 2
    return float(num / den) if den > 0 and np.isfinite(num) else np.nan


def el_ci(F, c, cutoffs, profile_beta=True, scale=None):
    """Invert the profiled EL statistic for each cutoff. Returns list of (lo, hi)."""
    d0 = F.dhat(c)
    if not np.isfinite(d0):
        return [(np.nan, np.nan)] * len(cutoffs)
    if scale is None or not np.isfinite(scale) or scale <= 0:
        scale = 0.25 * max(abs(d0), F.quantile(1, c), 1e-3)
    cache = {}

    def Lp(d):
        if d not in cache:
            cache[d] = F.profile(d, c, profile_beta)[0]
        return cache[d]

    out = []
    for cut in cutoffs:
        ends = []
        for sgn in (-1, 1):
            # bracket outward from the point estimate
            a, b = d0, None
            step = scale
            for _ in range(40):
                x = d0 + sgn * step
                if Lp(x) > cut:
                    b = x
                    break
                a = x
                step *= 1.6
            if b is None:
                ends.append(-np.inf if sgn < 0 else np.inf)
                continue
            if F.mode == 0:      # step function: bisection
                lo_, hi_ = a, b
                for _ in range(40):
                    m = 0.5 * (lo_ + hi_)
                    if Lp(m) > cut:
                        hi_ = m
                    else:
                        lo_ = m
                    if abs(hi_ - lo_) < 1e-6 * max(1, abs(m)):
                        break
                ends.append(0.5 * (lo_ + hi_))
            else:
                ends.append(_brentq(lambda d: Lp(d) - cut, min(a, b), max(a, b),
                                    xtol=1e-7 * max(1.0, abs(d0))))
        out.append(tuple(ends))
    return out


# ----------------------------------------------------------------------------
# simultaneous band: critical value from the limiting Gaussian process
# ----------------------------------------------------------------------------

def delta_process_cov(F, ps):
    """Closed-form estimate of Cov{dhat(p), dhat(r)} on a grid of p's:
       sum_i a_i(p) a_i(r) C_i(p, r) + w(p)' I^-1 w(r),
       C_i(p, r) = sum_j g_ij(Q_i(p)) g_ij(Q_i(r)) / R_ij^2   (martingale covariance of the
                  smoothed Breslow functional; -> sigma_i^2(Q_i(p) ^ Q_i(r)) as h -> 0),
       w(p) = a_1(p) b_1(Q_1(p)) - a_2(p) b_2(Q_2(p)),  b_i(t) = sum_j g_ij(t) R1_ij / R_ij^2."""
    K = len(ps)
    cs = -np.log(1 - np.asarray(ps, dtype=float))
    S = np.zeros((K, K)); W = np.zeros((K, F.k))
    for i, sgn in ((0, 1.0), (1, -1.0)):
        Q = [F.quantile(i, c) for c in cs]
        a = np.array([1.0 / F.hazard_density(i, c) for c in cs])
        G = np.array([_gvec(F.s[i].Te, float(q), F.mode, F.h[i]) for q in Q])
        R0 = F.R0[i]; R1 = F.R1[i]
        S += np.outer(a, a) * ((G / R0 ** 2) @ G.T)
        W += sgn * a[:, None] * ((G / R0 ** 2) @ R1)
    return S + W @ F.Iinv @ W.T


def band_critical_values(F, ps, levels=(0.90, 0.95), ndraw=20000, seed=20251008):
    """c_{1-alpha} = (1-alpha)-quantile of max_k Y_k^2, Y ~ N(0, Corr).  This is a
    numerical evaluation of a known multivariate-normal probability (fixed seed, so a
    deterministic function of the data); no data are resampled."""
    S = delta_process_cov(F, ps)
    if not np.all(np.isfinite(S)):
        return [np.nan] * len(levels)
    d = np.sqrt(np.diag(S))
    Cr = S / np.outer(d, d)
    w, V = np.linalg.eigh(Cr)
    w = np.clip(w, 0, None)
    L = V * np.sqrt(w)
    rs = np.random.default_rng(seed)
    Y = rs.standard_normal((ndraw, len(ps))) @ L.T
    M = np.max(Y ** 2, axis=1)
    return [float(np.quantile(M, lv)) for lv in levels]
