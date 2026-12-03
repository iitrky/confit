"""Offline analyses on stored predictions (results/preds):
 (1) engine level conformal risk control of the maintenance failure rate (Theorem 2),
     compared with window level one sided calibration, over repeated engine splits;
 (2) engine balanced calibration of the two sided intervals for truncated test trajectories (Proposition 5).
Writes results/risk_control.json and results/engine_balanced.json."""
import sys; sys.path.insert(0, '.')
import json, glob, numpy as np
from collections import defaultdict
from confit import train as T

GAMMA_C = T.GAMMA * 125.0
LEAD = 15.0; EPS = [0.05, 0.10, 0.20]; B = 300; CAL_FRAC = 2 / 3
METHODS = ['CONFIT', 'IT2-MSE', 'T1-TSK', 'Ens-MLP', 'MCD-MLP', 'HGB-CQR', 'LSTM-CQR']

def family(z, name, k):
    """Return centre a and scale s so that the lower bound family is  a - lambda * s."""
    if name in ('HGB-CQR', 'LSTM-CQR'):
        q = z[f'{name}|{k}|q']; return q[:, 0], np.ones(len(q))
    m = np.clip(z[f'{name}|{k}|m'], 0, 125)
    if name == 'T1-TSK': return m, np.ones(len(m))
    return m, z[f'{name}|{k}|s'] + GAMMA_C

def engines(z, k, a, s, lead=LEAD):
    """Per engine: decision score lambda* (smallest lambda that avoids failure) and the
    data needed to compute waste for any lambda (prefix minimum of trigger thresholds)."""
    u, y, c = z[f'{k}_u'], z[f'{k}_y'], z[f'{k}_c']; out = []
    for e in np.unique(u):
        i = np.where(u == e)[0]; i = i[np.argsort(c[i])]
        r = (a[i] - lead) / s[i]                      # Lambda <= lead  <=>  lambda >= r
        ok = y[i] >= lead
        lam_star = np.min(r[ok]) if ok.any() else -np.inf
        out.append(dict(lam=lam_star, pm=np.minimum.accumulate(r), y=y[i]))
    return out

def decide(E, lam):
    """Failure indicator and wasted cycles of the lead time rule for one threshold lambda.
    The prefix minimum pm is non increasing, so the trigger is the first index with pm <= lambda."""
    F = np.zeros(len(E)); W = np.zeros(len(E))
    for j, e in enumerate(E):
        t = np.searchsorted(-e['pm'], -lam, side='left')
        if t >= len(e['pm']) or e['y'][t] < LEAD: F[j] = 1.0
        else: W[j] = e['y'][t] - LEAD
    return F, W

def crc_threshold(lams, eps):
    """Engine level conformal calibration: smallest lambda with (#{lambda*_j > lambda} + 1)/(n + 1) <= eps."""
    n = len(lams); K = int(np.floor((n + 1) * eps - 1))
    if K < 0: return np.inf
    srt = np.sort(lams)[::-1]
    return srt[K] if K < n else -np.inf

def window_threshold(z, name, eps):
    """Window level one sided split conformal at level eps on calibration windows (pooled)."""
    a, s = family(z, name, 'ca'); y = z['ca_y']
    return T.qhat((a - y) / s, eps)

import os
from pathlib import Path
RC = Path('results/rc'); RC.mkdir(exist_ok=True)
files = sys.argv[1].split(',') if len(sys.argv) > 1 and sys.argv[1] != 'aggregate' else sorted(glob.glob('results/preds/*.npz'))
aggregate_only = len(sys.argv) > 1 and sys.argv[1] == 'aggregate'
for f in ([] if aggregate_only else files):
    tag = Path(f).stem
    if (RC / f'{tag}.json').exists(): continue
    res = defaultdict(list); bal = defaultdict(list)
    rng = np.random.default_rng(int(tag[-1]) + 17 * (int(tag[2:5]) if tag[2:5].isdigit() else 0))
    z = dict(np.load(f)); fd, seed = tag.split('_s'); seed = int(seed)
    # ---------- (1) risk control over repeated engine splits of the held out engines ----------
    for name in METHODS:
        a_c, s_c = family(z, name, 'ca'); a_v, s_v = family(z, name, 'va')
        E = engines(z, 'ca', a_c, s_c) + engines(z, 'va', a_v, s_v); n = len(E)
        lams = np.array([e['lam'] for e in E])
        for eps in EPS:
            Fs, Ws, inf = [], [], 0
            for b in range(B):
                p = rng.permutation(n); nc = int(round(CAL_FRAC * n)); ci, ei = p[:nc], p[nc:]
                lam = crc_threshold(lams[ci], eps); inf += np.isinf(lam) and lam > 0
                F, W = decide([E[j] for j in ei], lam if np.isfinite(lam) else (1e9 if lam > 0 else -1e9))
                Fs.append(F.mean()); Ws.append(W.mean())
            res[(fd, name, eps, 'crc')].append(dict(seed=seed, fail=float(np.mean(Fs)), waste=float(np.mean(Ws)), infeasible=inf / B, n=n))
            # window level one sided bound at the same level, calibrated on calibration windows, evaluated on all held out engines
            lamw = window_threshold(z, name, eps); F, W = decide(E, lamw)
            res[(fd, name, eps, 'window')].append(dict(seed=seed, fail=float(F.mean()), waste=float(W.mean()), n=n))
    # ---------- (2) engine balanced calibration of the two sided CONFIT interval ----------
    for name in ['CONFIT', 'T1-TSK', 'Ens-MLP']:
        a_c = np.clip(z[f'{name}|ca|m'], 0, 125); a_t = np.clip(z[f'{name}|te|m'], 0, 125)
        sc_c = (z[f'{name}|ca|s'] + GAMMA_C) if name != 'T1-TSK' else np.ones(len(a_c)); sc_t = (z[f'{name}|te|s'] + GAMMA_C) if name != 'T1-TSK' else np.ones(len(a_t))
        e = np.abs(z['ca_y'] - a_c) / sc_c; yt = z['te_y']; u = z['ca_u']
        w = 1.0 / np.array([np.sum(u == x) for x in u]); gc, gt = T.health_state(a_c), T.health_state(a_t)
        out = {}
        for var in ['window', 'engine']:
            q = np.zeros(len(yt))
            for g in np.unique(gt):
                sel = gc == g if (gc == g).sum() >= 30 and name == 'CONFIT' else np.ones(len(gc), bool); st = gt == g
                if var == 'window': q[st] = T.qhat(e[sel])
                else: q[st] = T.wquantile(e[sel], w[sel], np.full(st.sum(), np.median(w[sel])))
            lo, hi = np.clip(a_t - q * sc_t, 0, 125), np.clip(a_t + q * sc_t, 0, 125)
            cov = (yt >= lo) & (yt <= hi); IS = (hi - lo) + 2 / T.ALPHA * (np.maximum(lo - yt, 0) + np.maximum(yt - hi, 0))
            out[var] = dict(cov=float(cov.mean()), width=float((hi - lo).mean()), IS=float(IS.mean()),
                            cov_le50=float(cov[yt <= 50].mean()), cov_51_100=float(cov[(yt > 50) & (yt <= 100)].mean()), cov_gt100=float(cov[yt > 100].mean()))
        bal[(fd, name)].append(dict(seed=seed, **{f'{v}_{k}': x for v, d_ in out.items() for k, x in d_.items()}))
        # RUL distribution diagnostic: test truths against window and engine weighted calibration truths
    bal[(fd, 'diag')].append(dict(seed=seed, test_mean_y=float(z['te_y'].mean()), cal_mean_y_window=float(z['ca_y'].mean()),
                                  cal_mean_y_engine=float(np.average(z['ca_y'], weights=1.0 / np.array([np.sum(z['ca_u'] == x) for x in z['ca_u']])))))
    json.dump({'res': {'|'.join(map(str, k)): v for k, v in res.items()}, 'bal': {'|'.join(k): v for k, v in bal.items()}}, open(RC / f'{tag}.json', 'w'))
    print(f, flush=True)

if len(sys.argv) > 1 and not aggregate_only: sys.exit(0)
res = defaultdict(list); bal = defaultdict(list)
for f in sorted(RC.glob('*.json')):
    J = json.load(open(f))
    for k, v in J['res'].items(): p = k.split('|'); res[(p[0], p[1], float(p[2]), p[3])] += v
    for k, v in J['bal'].items(): bal[tuple(k.split('|'))] += v
agg = {}
for k, v in res.items():
    agg['|'.join(map(str, k))] = {m: float(np.mean([x[m] for x in v])) for m in v[0] if m != 'seed'} | {'runs': len(v),
            'fail_max_run': float(np.max([x['fail'] for x in v]))}
json.dump(agg, open('results/risk_control.json', 'w'), indent=1)
aggb = {'|'.join(k): {m: float(np.mean([x[m] for x in v])) for m in v[0] if m != 'seed'} | {'runs': len(v)} for k, v in bal.items()}
json.dump(aggb, open('results/engine_balanced.json', 'w'), indent=1)
for eps in EPS:
    print(f'--- eps {eps}')
    for name in METHODS:
        c = [agg.get(f'{fd}|{name}|{eps}|crc') for fd in ['FD001', 'FD002', 'FD003', 'FD004']]; w = [agg.get(f'{fd}|{name}|{eps}|window') for fd in ['FD001', 'FD002', 'FD003', 'FD004']]
        c = [x for x in c if x]; w = [x for x in w if x]
        if c: print(f"{name:10s} CRC fail {np.mean([x['fail'] for x in c]):.3f} waste {np.mean([x['waste'] for x in c]):5.1f} infeas {np.mean([x['infeasible'] for x in c]):.2f} | window fail {np.mean([x['fail'] for x in w]):.3f} waste {np.mean([x['waste'] for x in w]):5.1f}")
for k, v in aggb.items(): print(k, {a: round(b, 3) for a, b in v.items()})
