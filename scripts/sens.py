"""Sensitivity study: miscoverage level, lead time, cost ratio and rule-base size.
Writes one JSON line per (subset, seed, method, setting) to results/sens.jsonl (resumable)."""
import sys as _s; _s.path.insert(0, ".")
import sys, json, numpy as np
from pathlib import Path
from confit import train as T, data as Da

OUT = Path('results/sens.jsonl')
FDS = sys.argv[1].split(',') if len(sys.argv) > 1 else ['FD001', 'FD002', 'FD003', 'FD004']
SEEDS = range(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
ALPHAS = [0.05, 0.10, 0.20, 0.30]; LEADS = [10.0, 15.0, 20.0, 30.0]
done = set()
if OUT.exists():
    for l in open(OUT): r = json.loads(l); done.add((r['data'], r['seed'], r['method']))

def write(r): open(OUT, 'a').write(json.dumps(r, default=float) + '\n')

def sweep(fd, seed, name, o, C, d, kind):
    """o: dict split -> (mean, scale) for normalised scores, or quantile array for CQR."""
    ca = d['ca']; yc = ca['y']; rows = []
    for a in ALPHAS:
        if kind == 'norm':
            mc, wc = o['ca']; sc = np.abs(yc - np.clip(mc, 0, C)) / (wc + T.GAMMA * C)
            if name == 'CONFIT':
                gc = T.health_state(mc); qs = {int(g): T.qhat(sc[gc == g], a) if (gc == g).sum() >= 30 else T.qhat(sc, a) for g in np.unique(gc)}
                qf = lambda m: np.array([qs.get(int(x), T.qhat(sc, a)) for x in T.health_state(m)])
            else:
                q0 = T.qhat(sc, a); qf = lambda m: np.full(len(m), q0)
            iv = lambda k: (o[k][0], o[k][0] - qf(o[k][0]) * (o[k][1] + T.GAMMA * C), o[k][0] + qf(o[k][0]) * (o[k][1] + T.GAMMA * C))
        elif kind == 'abs':
            mc, _ = o['ca']; q0 = T.qhat(np.abs(yc - np.clip(mc, 0, C)), a)
            iv = lambda k: (o[k][0], o[k][0] - q0, o[k][0] + q0)
        else:
            q0 = T.qhat(np.maximum(o['ca'][:, 0] - yc, yc - o['ca'][:, 2]), a)
            iv = lambda k: (o[k][:, 1], o[k][:, 0] - q0, o[k][:, 2] + q0)
        m, lo, hi = iv('te'); ev = T.evaluate(d['te']['y'], m, lo, hi, alpha=a)
        r = dict(data=fd, seed=seed, method=name, alpha=a, cov=ev['cov'], width=ev['width'], winkler=ev['winkler'], RMSE=ev['RMSE'], worst_band_cov=ev['worst_band_cov'])
        m, lo, hi = iv('va')
        for L in LEADS:
            p = T.policy(d['va']['u'], d['va']['y'], np.clip(lo, 0, C), np.clip(m, 0, C), lead=L)
            r[f'fail_{int(L)}'] = p['fail_rate']; r[f'waste_{int(L)}'] = p['waste']
            r[f'failp_{int(L)}'] = p['fail_rate_point']; r[f'wastep_{int(L)}'] = p['waste_point']
        r['n_engines'] = int(len(np.unique(d['va']['u']))); rows.append(r)
        # one-sided lower bound at the same level (decision-matched calibration)
        if kind in ('norm', 'abs'):
            mc, wc = o['ca']; mcc = np.clip(mc, 0, C)
            scale = (lambda w: w + T.GAMMA * C) if kind == 'norm' else (lambda w: np.ones_like(w))
            ss = (mcc - yc) / scale(wc)
            if name == 'CONFIT':
                gc = T.health_state(mc); ql = {int(g): T.qhat(ss[gc == g], a) if (gc == g).sum() >= 30 else T.qhat(ss, a) for g in np.unique(gc)}
                qlf = lambda m: np.array([ql.get(int(x), T.qhat(ss, a)) for x in T.health_state(m)])
            else:
                q1 = T.qhat(ss, a); qlf = lambda m: np.full(len(m), q1)
            lbf = lambda k: (o[k][0], o[k][0] - qlf(o[k][0]) * scale(o[k][1]))
        else:
            q1 = T.qhat(o['ca'][:, 0] - yc, a); lbf = lambda k: (o[k][:, 1], o[k][:, 0] - q1)
        m, lb = lbf('te'); yt = d['te']['y']
        r2 = dict(data=fd, seed=seed, method=name + '-LB', alpha=a, lb_cov=float(np.mean(yt >= np.clip(lb, 0, C))), lb_gap=float(np.mean(np.clip(yt - np.clip(lb, 0, C), 0, None))))
        m, lb = lbf('va')
        for L in LEADS:
            p = T.policy(d['va']['u'], d['va']['y'], np.clip(lb, 0, C), np.clip(m, 0, C), lead=L)
            r2[f'fail_{int(L)}'] = p['fail_rate']; r2[f'waste_{int(L)}'] = p['waste']
        rows.append(r2)
    return rows

for fd in FDS:
    for seed in SEEDS:
        if (fd, seed, 'ALL') in done: continue
        d = Da.load(fd, seed); C = d['cap']; splits = [('ca', d['ca']), ('va', d['va']), ('te', d['te'])]
        rows = []
        for name, it2, nll in [('CONFIT', True, True), ('T1-TSK', False, False)]:
            _, out = T.fit_tsk(d, seed, it2=it2, nll=nll)
            o = {k: tuple(a * C for a in out(v['F'])) for k, v in splits}
            rows += sweep(fd, seed, name, o, C, d, 'norm' if it2 else 'abs')
        _, out = T.fit_ens(d, seed); o = {k: tuple(a * C for a in out(v['F'])) for k, v in splits}
        rows += sweep(fd, seed, 'Ens-MLP', o, C, d, 'norm')
        _, out = T.fit_hgb_q(d, seed); o = {k: out(v['F']) * C for k, v in splits}
        rows += sweep(fd, seed, 'HGB-CQR', o, C, d, 'cqr')
        # rule-base size for CONFIT (alpha = 0.10)
        for R in (4, 8, 32):
            _, out = T.fit_tsk(d, seed, R=R); o = {k: tuple(a * C for a in out(v['F'])) for k, v in splits}
            rr = [x for x in sweep(fd, seed, 'CONFIT', o, C, d, 'norm') if x['alpha'] == 0.10][0]
            rr['method'] = f'CONFIT-R{R}'; rr['R'] = R; rows.append(rr)
        for r in rows: write(r)
        write(dict(data=fd, seed=seed, method='ALL'))
        print(fd, seed, 'done', flush=True)
