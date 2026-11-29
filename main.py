#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (variant B).

Segmented regression / model selection on a robust log10 scale.

Method
------
1.  Split off low "inactive floor" readings from active readings with a
    largest-gap split of the sorted log values (guarded by gap size,
    cluster separation and an absolute floor plausibility cap).
2.  Trim isolated sensor glitches (a point far from its local median
    whose neighbours are not) for fitting only; glitches still count
    for the insufficient-data rules.
3.  Fit competing piecewise models by least squares on the active
    log values, using prefix sums so every candidate fit is O(1):
    flat, linear rise (flat then hinge), quadratic rise (accelerating),
    two-stage rise (two hinges), step (instant), step with finite
    ramp, spike (triangle bump, peak at onset or later).
    Candidate onsets come from a coarse-to-fine search over the
    active readings, never O(n^2).
4.  Select with a BIC-style penalty that charges each searched
    breakpoint, plus a minimum-change magnitude floor (so negligible
    drift / recurring operating levels stay no_change).
5.  Apply the brief's rules A / B / C and the confirmed-change
    minimums (readings and spans before/after onset) exactly as
    written, with the ambiguous zone handled by strong-evidence
    fallback.

Standard library only. Deterministic: no randomness, no wall clock,
no dict-order dependence, so repeated runs write identical bytes.
"""
import json
import math
import os
from bisect import bisect_left

# --- tunables -----------------------------------------------------------
MAG_FLOOR = 0.06       # dex; smallest fitted change worth calling a change
BIC_MARGIN = 12.0      # min BIC improvement over flat to call a change
GAP_MIN = 0.15         # dex; min log gap for the floor/active split
CENTRE_MIN = 0.40      # dex; min cluster-centre separation for the split
FLOOR_MED_MAX = 0.35   # absolute value; floor cluster median must be <= this
GLITCH_DEV = 0.45      # dex; deviation from local median to call a glitch
RAMP_WIDTHS = (0.5, 1.0, 2.0, 4.0, 8.0)
SPIKE_P_FRACS = (0.0, 0.08, 0.20, 0.40)
SPIKE_E_FRACS = (0.25, 0.50, 1.00)


# --- small linear algebra ----------------------------------------------
def solve_lin(a, b):
    """Solve a small dense system by Gauss-Jordan; None if singular."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = c
        for r in range(c + 1, n):
            if abs(m[r][c]) > abs(m[p][c]):
                p = r
        if abs(m[p][c]) < 1e-12:
            return None
        m[c], m[p] = m[p], m[c]
        pv = m[c][c]
        for r in range(n):
            if r != c and m[r][c] != 0.0:
                f = m[r][c] / pv
                for k in range(c, n + 1):
                    m[r][k] -= f * m[c][k]
    return [m[i][n] / m[i][i] for i in range(n)]


# --- prefix sums ---------------------------------------------------------
class Prefix(object):
    def __init__(self, t, y):
        self.t = t
        self.n = len(t)
        ct = [0.0]
        ctt = [0.0]
        cy = [0.0]
        cty = [0.0]
        cyy = [0.0]
        ct3 = [0.0]
        ct4 = [0.0]
        ctty = [0.0]
        s1 = s2 = s3 = s4 = s5 = s6 = s7 = s8 = 0.0
        for i in range(self.n):
            ti = t[i]
            yi = y[i]
            ti2 = ti * ti
            s1 += ti
            s2 += ti2
            s3 += yi
            s4 += ti * yi
            s5 += yi * yi
            s6 += ti2 * ti
            s7 += ti2 * ti2
            s8 += ti2 * yi
            ct.append(s1)
            ctt.append(s2)
            cy.append(s3)
            cty.append(s4)
            cyy.append(s5)
            ct3.append(s6)
            ct4.append(s7)
            ctty.append(s8)
        self.ct, self.ctt, self.cy, self.cty, self.cyy = ct, ctt, cy, cty, cyy
        self.ct3, self.ct4, self.ctty = ct3, ct4, ctty
        self.sy = cy[self.n]
        self.syy = cyy[self.n]

    def seg(self, a, b):
        """Sums over readings with a <= t < b: (n, St, Stt, Sy, Sty)."""
        i = bisect_left(self.t, a)
        j = bisect_left(self.t, b)
        return (j - i, self.ct[j] - self.ct[i], self.ctt[j] - self.ctt[i],
                self.cy[j] - self.cy[i], self.cty[j] - self.cty[i])

    def seg4(self, a, b):
        """Sums over readings with a <= t < b, incl. t^3, t^4, t^2*y."""
        i = bisect_left(self.t, a)
        j = bisect_left(self.t, b)
        return (j - i, self.ct[j] - self.ct[i], self.ctt[j] - self.ctt[i],
                self.ct3[j] - self.ct3[i], self.ct4[j] - self.ct4[i],
                self.cy[j] - self.cy[i], self.cty[j] - self.cty[i],
                self.ctty[j] - self.ctty[i])


def _fit(ps, gram, rhs):
    beta = solve_lin(gram, rhs)
    if beta is None:
        return None
    rss = ps.syy
    for bi, ri in zip(beta, rhs):
        rss -= bi * ri
    if rss < 1e-12:
        rss = 1e-12
    return rss, beta


def _bic(rss, k, n):
    return n * math.log(rss / n) + k * math.log(n)


# --- model fits: each returns (rss, beta) or None ------------------------
def fit_flat(ps):
    n = ps.n
    rss = ps.syy - ps.sy * ps.sy / n
    if rss < 1e-12:
        rss = 1e-12
    return rss, [ps.sy / n]


def fit_rise(ps, tau):
    n2, st, stt, _sy2, sty2 = ps.seg(tau, float("inf"))
    if n2 < 2:
        return None
    sh = st - tau * n2
    shh = stt - 2.0 * tau * st + tau * tau * n2
    shy = sty2 - tau * _sy2
    return _fit(ps, [[ps.n, sh], [sh, shh]], [ps.sy, shy])


def fit_quad(ps, tau):
    """Flat then quadratic rise: [1, max(0, t-tau)^2]. Catches an
    accelerating rise whose early part sits below the noise."""
    n2, st, stt, st3, st4, _sy, sty, stty = ps.seg4(tau, float("inf"))
    if n2 < 3:
        return None
    t2 = tau * tau
    su = stt - 2.0 * tau * st + t2 * n2
    suu = (st4 - 4.0 * tau * st3 + 6.0 * t2 * stt
           - 4.0 * t2 * tau * st + t2 * t2 * n2)
    suy = stty - 2.0 * tau * sty + t2 * _sy
    return _fit(ps, [[ps.n, su], [su, suu]], [ps.sy, suy])


def fit_rise2(ps, t1, t2):
    n2, st, stt, sy2, sty2 = ps.seg(t2, float("inf"))
    if n2 < 2:
        return None
    m1, st1, stt1, _s, sty1 = ps.seg(t1, float("inf"))
    sh1 = st1 - t1 * m1
    sh1h1 = stt1 - 2.0 * t1 * st1 + t1 * t1 * m1
    sh1y = sty1 - t1 * _s
    sh2 = st - t2 * n2
    sh2h2 = stt - 2.0 * t2 * st + t2 * t2 * n2
    sh2y = sty2 - t2 * sy2
    sh1h2 = stt - (t1 + t2) * st + t1 * t2 * n2
    gram = [[ps.n, sh1, sh2], [sh1, sh1h1, sh1h2], [sh2, sh1h2, sh2h2]]
    return _fit(ps, gram, [ps.sy, sh1y, sh2y])


def fit_step(ps, tau):
    n2, _st, _stt, sy2, _sty = ps.seg(tau, float("inf"))
    if n2 < 2 or n2 >= ps.n:
        return None
    return _fit(ps, [[ps.n, n2], [n2, n2]], [ps.sy, sy2])


def fit_ramp(ps, tau, w):
    nr, str_, sttr, syr, styr = ps.seg(tau, tau + w)
    np_, _a, _b, syp, _c = ps.seg(tau + w, float("inf"))
    if nr < 1 and np_ < 2:
        return None
    sr = (str_ - tau * nr) / w + np_
    srr = (sttr - 2.0 * tau * str_ + tau * tau * nr) / (w * w) + np_
    sry = (styr - tau * syr) / w + syp
    return _fit(ps, [[ps.n, sr], [sr, srr]], [ps.sy, sry])


def fit_spike(ps, tau, p, e):
    if not (tau <= p < e):
        return None
    if p - tau < 1e-9:
        # Peak at onset: right triangle, bump = (e - t) / (e - tau).
        n2, st2, stt2, sy2, sty2 = ps.seg(tau, e)
        if n2 < 3:
            return None
        de = e - tau
        stri = (e * n2 - st2) / de
        stri2 = (e * e * n2 - 2.0 * e * st2 + stt2) / (de * de)
        striy = (e * sy2 - sty2) / de
        return _fit(ps, [[ps.n, stri], [stri, stri2]], [ps.sy, striy])
    n1, st1, stt1, sy1, sty1 = ps.seg(tau, p)
    n2, st2, stt2, sy2, sty2 = ps.seg(p, e)
    if n1 + n2 < 3:
        return None
    dp = p - tau
    de = e - p
    su = (st1 - tau * n1) / dp
    suu = (stt1 - 2.0 * tau * st1 + tau * tau * n1) / (dp * dp)
    suy = (sty1 - tau * sy1) / dp
    sv = (e * n2 - st2) / de
    svv = (e * e * n2 - 2.0 * e * st2 + stt2) / (de * de)
    svy = (e * sy2 - sty2) / de
    stri = su + sv
    stri2 = suu + svv
    striy = suy + svy
    return _fit(ps, [[ps.n, stri], [stri, stri2]], [ps.sy, striy])


# --- fitted curve --------------------------------------------------------
def predict(fam, par, beta, t):
    if fam == "flat":
        return beta[0]
    if fam == "rise":
        return beta[0] + beta[1] * max(0.0, t - par[0])
    if fam == "quad":
        return beta[0] + beta[1] * max(0.0, t - par[0]) ** 2
    if fam == "rise2":
        return (beta[0] + beta[1] * max(0.0, t - par[0])
                + beta[2] * max(0.0, t - par[1]))
    if fam == "step":
        return beta[0] + beta[1] * (1.0 if t >= par[0] else 0.0)
    if fam == "ramp":
        r = (t - par[0]) / par[1]
        if r < 0.0:
            r = 0.0
        elif r > 1.0:
            r = 1.0
        return beta[0] + beta[1] * r
    if fam == "spike":
        tau, p, e = par
        if t < tau or t >= e:
            b = 0.0
        elif t < p:
            b = (t - tau) / (p - tau)
        else:
            b = (e - t) / (e - p)
        return beta[0] + beta[1] * b
    return beta[0]


def eval_family(fam, par, ps):
    if fam == "flat":
        return fit_flat(ps)
    if fam == "rise":
        return fit_rise(ps, par[0])
    if fam == "quad":
        return fit_quad(ps, par[0])
    if fam == "rise2":
        return fit_rise2(ps, par[0], par[1])
    if fam == "step":
        return fit_step(ps, par[0])
    if fam == "ramp":
        return fit_ramp(ps, par[0], par[1])
    if fam == "spike":
        return fit_spike(ps, par[0], par[1], par[2])
    return None


# effective parameter counts for the BIC-style penalty (regression
# params + one extra per searched breakpoint / shape choice)
K_EFF = {"flat": 1, "rise": 3, "quad": 3, "rise2": 5, "step": 3,
         "ramp": 4, "spike": 5}


# --- active / floor split --------------------------------------------------
def active_mask(values):
    """True for active readings; low inactive floor readings are False."""
    logs = [math.log10(v) for v in values]
    lv = sorted(logs)
    n = len(lv)
    pref = [0.0] * (n + 1)
    for i in range(n):
        pref[i + 1] = pref[i] + lv[i]
    gaps = sorted(((lv[i + 1] - lv[i], i) for i in range(n - 1)),
                  key=lambda g: -g[0])
    for gap, i in gaps:
        lo_n = i + 1
        hi_n = n - i - 1
        if gap < GAP_MIN or lo_n < 2 or hi_n < 4:
            continue
        lo_c = pref[i + 1] / lo_n
        hi_c = (pref[n] - pref[i + 1]) / hi_n
        if hi_c - lo_c < CENTRE_MIN:
            continue
        lo_med = lv[lo_n // 2]
        if lo_med > math.log10(FLOOR_MED_MAX):
            continue
        thr = 0.5 * (lv[i] + lv[i + 1])
        return [x > thr for x in logs]
    return [True] * n


# --- glitch trimming (fitting only) ---------------------------------------
def glitch_mask(t, y):
    """Flag isolated sensor glitches (fitting only). A glitch deviates
    far from BOTH neighbours while the neighbours agree with each
    other; a genuine step/ramp moves the neighbours apart too, so it
    is never flagged. O(n), no sorting, so it stays cheap at 30000
    points."""
    n = len(y)
    keep = [True] * n
    if n < 8:
        return keep
    for i in range(n):
        if i == 0:
            if (abs(y[0] - y[1]) > GLITCH_DEV
                    and abs(y[1] - y[2]) < 0.30):
                keep[0] = False
        elif i == n - 1:
            if (abs(y[n - 1] - y[n - 2]) > GLITCH_DEV
                    and abs(y[n - 2] - y[n - 3]) < 0.30):
                keep[n - 1] = False
        else:
            a, b = y[i - 1], y[i + 1]
            if abs(a - b) < 0.30 and abs(y[i] - 0.5 * (a + b)) > GLITCH_DEV:
                keep[i] = False
    return keep


# --- coarse-to-fine model search -------------------------------------------
def _quantile_idxs(n, m):
    idxs = sorted(set(int(round(i * (n - 1) / float(m - 1))) for i in range(m)))
    return [i for i in idxs if 2 <= i <= n - 3]


def search_models(ps, t):
    n = ps.n
    t0, t1 = t[0], t[-1]
    best = {}
    idxs = _quantile_idxs(n, 48)
    idxs2 = _quantile_idxs(n, 16)

    def consider(fam, par):
        got = eval_family(fam, par, ps)
        if got is None:
            return
        rss, beta = got
        bic = _bic(rss, K_EFF[fam], n)
        cur = best.get(fam)
        if cur is None or bic < cur[0]:
            best[fam] = (bic, rss, beta, list(par))

    for ti in idxs:
        tau = t[ti]
        consider("rise", (tau,))
        consider("quad", (tau,))
        consider("step", (tau,))
        for w in RAMP_WIDTHS:
            consider("ramp", (tau, w))
        for pf in SPIKE_P_FRACS:
            p = tau + pf * (t1 - tau)
            if p >= t1:
                continue
            for ef in SPIKE_E_FRACS:
                e = p + ef * (t1 - p)
                if e - tau < 2.0:
                    continue
                consider("spike", (tau, p, e))
    for ti in idxs:
        t1b = t[ti]
        for tj in idxs2:
            if tj <= ti + 1:
                continue
            consider("rise2", (t1b, t[tj]))
    return best


def refine(ps, t, fam, par, beta, rss):
    """Local coordinate refinement of a winning family's parameters.
    The onset window is time-based (a span fraction) and capped at ~60
    candidate times, so a 30000-point series costs the same as a
    100-point one."""
    n = ps.n
    t0, t1 = t[0], t[-1]
    span = t1 - t0
    win = max(span / 24.0, 1.0)
    cur_par = list(par)
    cur_rss, cur_beta = rss, beta

    def tau_cands(centre):
        lo = bisect_left(t, centre - win)
        hi = bisect_left(t, centre + win)
        idxs = list(range(lo, hi))
        if len(idxs) > 60:
            step = len(idxs) / 60.0
            idxs = [idxs[int(k * step)] for k in range(60)]
        cands = [t[i] for i in idxs]
        lo_t = cands[0] if cands else centre
        hi_t = cands[-1] if cands else centre
        cands += [lo_t + (hi_t - lo_t) * k / 20.0 for k in range(21)]
        return cands

    for _ in range(2):
        improved = False
        if fam in ("rise", "quad", "step", "ramp", "rise2", "spike"):
            for cand in tau_cands(cur_par[0]):
                trial = list(cur_par)
                trial[0] = cand
                got = eval_family(fam, trial, ps)
                if got is not None and got[0] < cur_rss - 1e-12:
                    cur_rss, cur_beta = got
                    cur_par = trial
                    improved = True
        # secondary parameters
        if fam == "rise2":
            for cand in tau_cands(cur_par[1]):
                if cand <= cur_par[0]:
                    continue
                trial = [cur_par[0], cand]
                got = eval_family(fam, trial, ps)
                if got is not None and got[0] < cur_rss - 1e-12:
                    cur_rss, cur_beta = got
                    cur_par = trial
                    improved = True
        elif fam == "ramp":
            for w in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
                trial = [cur_par[0], w]
                got = eval_family(fam, trial, ps)
                if got is not None and got[0] < cur_rss - 1e-12:
                    cur_rss, cur_beta = got
                    cur_par = trial
                    improved = True
        elif fam == "spike":
            tau = cur_par[0]
            for pf in (0.0, 0.04, 0.08, 0.12, 0.20, 0.30, 0.40, 0.60):
                p = tau + pf * (t1 - tau)
                if p >= t1:
                    continue
                for ef in (0.15, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00):
                    e = p + ef * (t1 - p)
                    if e - tau < 2.0:
                        continue
                    trial = [tau, p, e]
                    got = eval_family(fam, trial, ps)
                    if got is not None and got[0] < cur_rss - 1e-12:
                        cur_rss, cur_beta = got
                        cur_par = trial
                        improved = True
        if not improved:
            break
    return cur_par, cur_beta, cur_rss


def refine_onset(ps, t, fam, par, beta, rss):
    """Onset = midpoint of the near-optimal tau plateau (bracket-aware)."""
    n = ps.n
    tau = par[0]
    ci = bisect_left(t, tau)
    if ci >= n:
        ci = n - 1
    elif ci > 0 and abs(t[ci - 1] - tau) < abs(t[ci] - tau):
        ci -= 1
    lo = t[max(0, ci - 1)]
    hi = t[min(n - 1, ci + 1)]
    cands = [lo + (hi - lo) * k / 24.0 for k in range(25)]
    cands += [t[i] for i in range(max(0, ci - 2), min(n, ci + 3))]
    best_rss = None
    scored = []
    for cand in cands:
        trial = list(par)
        trial[0] = cand
        got = eval_family(fam, trial, ps)
        if got is None:
            continue
        scored.append((got[0], cand))
        if best_rss is None or got[0] < best_rss:
            best_rss = got[0]
    if best_rss is None:
        return tau
    tol = 1e-9 * max(1.0, abs(best_rss))
    plate = [c for r, c in scored if r <= best_rss + tol]
    return 0.5 * (min(plate) + max(plate))


def robust_sigma(vals):
    """MAD-based sigma; immune to a few transient/glitch residuals.
    Subsamples to 3000 points so a 30000-point series stays cheap."""
    if not vals:
        return 0.0
    if len(vals) > 3000:
        step = len(vals) // 3000
        vals = vals[::step]
    s = sorted(vals)
    med = s[len(s) // 2]
    dev = sorted(abs(v - med) for v in vals)
    return 1.4826 * dev[len(dev) // 2]


def crossing_onset(t, y, fam, par, beta, tau_ls, mag):
    """Onset = first time the fitted curve departs from the robust
    pre-change level by a threshold -- but ONLY when the recent
    pre-onset readings sit above the fitted baseline, which is the
    signature of an early-biased least-squares hinge (an upper
    operating level / creep just before onset, as in dev-1). When the
    pre-onset level matches the fitted baseline, the LS onset is
    already right and the crossing would only add a slope-dependent
    delay (fatal for a slow accelerating rise), so tau_ls is kept."""
    pre = [y[i] for i in range(len(t)) if t[i] < tau_ls][-10:]
    if len(pre) >= 3:
        s = sorted(pre)
        pre_level = s[len(s) // 2]
        sig_pre = robust_sigma(pre)
    else:
        pre_level = predict(fam, par, beta, tau_ls)
        sig_pre = 0.02
    l0 = predict(fam, par, beta, tau_ls)
    if pre_level - l0 <= 0.04:
        return tau_ls
    thr = min(max(0.75 * sig_pre, 0.04 * mag), 0.12 * mag)
    target = pre_level + thr
    cands = [tau_ls]
    cands += [tt for tt in t if tt > tau_ls]
    lo, hi = tau_ls, t[-1]
    cands += [lo + (hi - lo) * k / 200.0 for k in range(1, 201)]
    cands.sort()
    for tt in cands:
        if predict(fam, par, beta, tt) >= target:
            return tt
    return tau_ls


# --- classification ---------------------------------------------------------
def classify(ts, vs):
    """Return (label, onset_time or None)."""
    n = len(ts)
    y = [math.log10(v) for v in vs]
    act = active_mask(vs)
    ta = [ts[i] for i in range(n) if act[i]]
    ya = [y[i] for i in range(n) if act[i]]
    n_act = len(ta)
    # Rule A: fewer than 15 active readings.
    if n_act < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days (glitches count as timestamps).
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    keep = glitch_mask(ta, ya)
    tf = [ta[i] for i in range(n_act) if keep[i]]
    yf = [ya[i] for i in range(n_act) if keep[i]]
    if len(tf) < 8:
        tf, yf = ta, ya
    ps = Prefix(tf, yf)
    flat_rss, _fb = fit_flat(ps)
    bic_flat = _bic(flat_rss, K_EFF["flat"], len(tf))

    best = search_models(ps, tf)
    cands = []
    for fam, (bic, rss, beta, par) in best.items():
        if bic_flat - bic >= BIC_MARGIN:
            cands.append((bic, fam, rss, beta, par))
    cands.sort(key=lambda c: c[0])

    def label_from_family(fam, par, beta, onset, mag, l0):
        lend = predict(fam, par, beta, tf[-1])
        if fam in ("step", "ramp"):
            return "step_stable"
        if fam == "spike":
            # Spike needs real elevation + recovery in the post-onset
            # group. The fitted bump exceeds half height on a known
            # time interval, so count readings there by bisection.
            tau, p, e = par
            if p - tau < 1e-9:
                lo_t = tau
                hi_t = tau + 0.5 * (e - tau)
            else:
                lo_t = tau + 0.5 * (p - tau)
                hi_t = p + 0.5 * (e - p)
            i0 = bisect_left(tf, lo_t)
            i1 = bisect_left(tf, hi_t)
            n_elev = i1 - i0
            elev_span = (tf[i1 - 1] - tf[i0]) if n_elev >= 2 else 0.0
            j = bisect_left(tf, e)
            n_rec = 0
            for k in range(j, len(tf)):
                if yf[k] <= l0 + 0.35 * mag:
                    n_rec += 1
                    if n_rec >= 3:
                        break
            if (n_elev >= 4 and elev_span >= 2.0
                    and par[2] - onset >= 2.0 and n_rec >= 3
                    and lend <= l0 + 0.35 * mag):
                return "spike_recovery"
            return "sustained_rise" if lend > l0 + 0.5 * mag else "step_stable"
        if fam in ("rise", "quad"):
            avg_slope = mag / max(1.0, tf[-1] - onset)
            if fam == "rise" and beta[1] < 0.15 * avg_slope:
                return "step_stable"
            return "sustained_rise"
        if fam == "rise2":
            if beta[2] < 0.0 and lend <= l0 + 0.35 * mag:
                return "spike_recovery"
            # Net slope after the second hinge: ~0 means the rise
            # levelled off into a plateau (a step), not a rise.
            if abs(beta[1] + beta[2]) < 0.15 * abs(beta[1]):
                return "step_stable"
            return "sustained_rise"
        return "no_change"

    def decide_unconfirmed(fam, par, beta, onset, mag, l0):
        """Not a confirmed change. Returns (kind, label) with kind in
        {"change", "insufficient", "nochange"}."""
        before = [t for t in ta if t < onset]
        after = [t for t in ta if t >= onset]
        n_before = len(before)
        n_after = len(after)
        span_before = (before[-1] - before[0]) if n_before >= 2 else 0.0
        span_after = (after[-1] - after[0]) if n_after >= 2 else 0.0
        # Too early an onset is a start transient, not a change.
        if n_before < 6 or span_before < 10.0:
            return "nochange", None
        glitch_times = set(ta[i] for i in range(n_act) if not keep[i])
        elev = [(ta[i], ya[i]) for i in range(n_act)
                if ta[i] >= onset and ya[i] > l0 + 0.5 * mag
                and ta[i] not in glitch_times]
        if len(elev) <= 1:
            return "nochange", None
        # A tail that decays back to baseline is a restart transient.
        tail = sorted(ya[i] for i in range(n_act)
                      if ta[i] >= onset and ta[i] not in glitch_times)[-3:]
        if tail and tail[len(tail) // 2] <= l0 + 0.35 * mag:
            return "nochange", None
        # A return to an earlier high regime does not trigger rule C.
        pre = sorted(ya[i] for i in range(n_act) if ta[i] < onset)
        if pre:
            p90 = pre[int(0.9 * (len(pre) - 1))]
            med_elev = sorted(v for _t, v in elev)[len(elev) // 2]
            if p90 >= med_elev - 0.05:
                return "nochange", None
        # Rule C: 2-5 elevated tail readings, departure only at the end.
        if 2 <= len(elev) <= 5:
            t_first_tail = min(ta[i] for i in range(n_act)
                               if ta[i] >= onset and ya[i] > l0 + 0.5 * mag)
            pre_dep = [t for t in ta if t < t_first_tail]
            t_last_pre = pre_dep[-1] if pre_dep else ta[0]
            if ta[-1] - 0.5 * (t_last_pre + t_first_tail) < 7.0:
                return "insufficient", None
        # Ambiguous zone: strong evidence with >=6 post-onset readings
        # spanning >=7 days -> accept the change.
        if n_after >= 6 and span_after >= 7.0:
            return "change", label_from_family(fam, par, beta, onset, mag, l0)
        return "insufficient", None

    saw_insufficient = False
    saw_nochange = False
    for bic_v, fam, rss, beta, par in cands:
        par, beta, rss = refine(ps, tf, fam, par, beta, rss)
        tau_ls = refine_onset(ps, tf, fam, par, beta, rss)
        par = [tau_ls] + list(par[1:])
        got = eval_family(fam, par, ps)
        if got is not None:
            rss, beta = got
        l0 = predict(fam, par, beta, tau_ls)
        # Magnitude = peak departure of the fitted curve after onset
        # (a spike / two-stage shape can return to baseline, so the
        # end level understates the change). A piecewise-linear /
        # quadratic curve peaks at a breakpoint or the end, so this
        # needs no scan over the readings.
        if fam in ("step", "ramp", "spike"):
            mag = beta[1]
        elif fam == "rise2":
            cand_t = [tau_ls, par[1], tf[-1]]
            mag = max(predict(fam, par, beta, tt) for tt in cand_t) - l0
        else:
            mag = predict(fam, par, beta, tf[-1]) - l0
        resids = [yf[i] - predict(fam, par, beta, tf[i])
                  for i in range(0, len(tf), max(1, len(tf) // 3000))]
        sig = robust_sigma(resids)
        if sig < 0.005:
            sig = 0.005
        if mag < MAG_FLOOR or mag < 2.5 * sig:
            continue
        onset = crossing_onset(tf, yf, fam, par, beta, tau_ls, mag)
        before = [t for t in ta if t < onset]
        after = [t for t in ta if t >= onset]
        n_before = len(before)
        n_after = len(after)
        span_before = (before[-1] - before[0]) if n_before >= 2 else 0.0
        span_after = (after[-1] - after[0]) if n_after >= 2 else 0.0
        confirmed = (n_before >= 6 and span_before >= 10.0
                     and n_after >= 7 and span_after >= 14.0)
        if confirmed:
            return label_from_family(fam, par, beta, onset, mag, l0), onset
        kind, label = decide_unconfirmed(fam, par, beta, onset, mag, l0)
        if kind == "change":
            return label, onset
        if kind == "insufficient":
            saw_insufficient = True
        else:
            saw_nochange = True
    if saw_insufficient:
        return "insufficient_data", None
    if saw_nochange:
        return "no_change", None
    return "no_change", None


# --- entry point ------------------------------------------------------------
def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        ts = data["timestamps"]
        vs = data["values"]
        label, onset = classify(ts, vs)
        if onset is not None:
            onset = round(min(max(onset, ts[0]), ts[-1]), 4)
        out = {"label": label, "onset_time": onset}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
