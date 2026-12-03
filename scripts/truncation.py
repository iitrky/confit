"""Sensitivity of test coverage to the truncation law of test trajectories.
The validation engines (full run to failure trajectories, never used for calibration) are truncated
at one window each, drawn from four laws, and the resulting single window test sets are scored with
window level and engine balanced calibration. Writes results/truncation.json."""
import sys; sys.path.insert(0, '.')
import json, glob, numpy as np
from collections import defaultdict
from confit import train as T

G = T.GAMMA * 125.0; REPS = 400
LAWS = ['uniform', 'late', 'early', 'cmapss']

def calib(z, name):
    a = np.clip(z[f'{name}|ca|m'], 0, 125)
    s = z[f'{name}|ca|s'] + G if name != 'T1-TSK' else np.ones(len(a))
    e = np.abs(z['ca_y'] - a) / s; u = z['ca_u']
    w = 1.0 / np.array([np.sum(u == x) for x in u]); g = T.health_state(a)
    q = {}
    for v in ('window', 'engine'):
        for st in range(3):
            sel = (g == st) if ((g == st).sum() >= 30 and name == 'CONFIT') else np.ones(len(g), bool)
            q[(v, st)] = T.qhat(e[sel]) if v == 'window' else float(T.wquantile(e[sel], w[sel], np.array([np.median(w[sel])]))[0])
    return q

out = defaultdict(list); rng = np.random.default_rng(7)
for f in sorted(glob.glob('results/preds/*.npz')):
    z = dict(np.load(f)); fd = f.split('/')[-1][:5]
    yte = z['te_y']                                     # official test truths of this subset (for the C-MAPSS like law)
    u, y = z['va_u'], z['va_y']; engines = [np.where(u == e)[0] for e in np.unique(u)]
    for name in ['CONFIT', 'T1-TSK', 'Ens-MLP']:
        q = calib(z, name)
        a = np.clip(z[f'{name}|va|m'], 0, 125); s = z[f'{name}|va|s'] + G if name != 'T1-TSK' else np.ones(len(a)); st = T.health_state(a)
        for law in LAWS:
            res = {('window', k): [] for k in ('cov', 'width')} | {('engine', k): [] for k in ('cov', 'width')}
            for _ in range(REPS):
                idx = []
                for ix in engines:
                    n = len(ix)
                    if law == 'uniform': k = rng.integers(n)
                    elif law == 'late': k = min(n - 1, int(n * rng.beta(3, 1)))
                    elif law == 'early': k = min(n - 1, int(n * rng.beta(1, 3)))
                    else:                                   # draw a target RUL from the official test truths
                        t = rng.choice(yte); k = int(np.argmin(np.abs(y[ix] - t) + 1e-3 * np.arange(n)))
                    idx.append(ix[k])
                idx = np.array(idx)
                for v in ('window', 'engine'):
                    qq = np.array([q[(v, int(g))] for g in st[idx]])
                    lo, hi = np.clip(a[idx] - qq * s[idx], 0, 125), np.clip(a[idx] + qq * s[idx], 0, 125)
                    res[(v, 'cov')].append(np.mean((y[idx] >= lo) & (y[idx] <= hi))); res[(v, 'width')].append(np.mean(hi - lo))
            out[(fd, name, law)].append({f'{v}_{k}': float(np.mean(x)) for (v, k), x in res.items()})
    print(f, flush=True)
agg = {'|'.join(k): {m: float(np.mean([r[m] for r in v])) for m in v[0]} | {'runs': len(v)} for k, v in out.items()}
json.dump(agg, open('results/truncation.json', 'w'), indent=1)
for name in ['CONFIT', 'T1-TSK', 'Ens-MLP']:
    for law in LAWS:
        rs = [agg[f'{fd}|{name}|{law}'] for fd in ['FD001', 'FD002', 'FD003', 'FD004']]
        print(f"{name:8s} {law:8s} window cov {np.mean([r['window_cov'] for r in rs]):.3f} W {np.mean([r['window_width'] for r in rs]):5.1f} | engine cov {np.mean([r['engine_cov'] for r in rs]):.3f} W {np.mean([r['engine_width'] for r in rs]):5.1f}")
