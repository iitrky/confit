"""Coverage within predicted health states on validation windows (the object of Theorem 1),
lower bound miscoverage near the lead time (Proposition 4), and validation trajectories for Fig. 3."""
import sys as _s; _s.path.insert(0, ".")
import sys, json, pickle, numpy as np
from pathlib import Path
from confit import train as T, data as Da

OUT = Path('results/state.jsonl')
FDS = sys.argv[1].split(',') if len(sys.argv) > 1 else ['FD001', 'FD002', 'FD003', 'FD004']
done = set()
if OUT.exists():
    for l in open(OUT): r = json.loads(l); done.add((r['data'], r['seed']))
for fd in FDS:
    for seed in range(5):
        if (fd, seed) in done: continue
        d = Da.load(fd, seed); C = d['cap']; ca, va = d['ca'], d['va']; a = T.ALPHA
        row = dict(data=fd, seed=seed); traj = {}
        for name, it2, nll in [('CONFIT', True, True), ('T1-TSK', False, False)]:
            _, out = T.fit_tsk(d, seed, it2=it2, nll=nll)
            mc, wc = (z * C for z in out(ca['F'])); mv, wv = (z * C for z in out(va['F']))
            if it2:
                sc = np.abs(ca['y'] - np.clip(mc, 0, C)) / (wc + T.GAMMA * C); ss = (np.clip(mc, 0, C) - ca['y']) / (wc + T.GAMMA * C)
                gc, gv = T.health_state(mc), T.health_state(mv)
                variants = {'CONFIT': {int(g): T.qhat(sc[gc == g], a) for g in np.unique(gc)}, 'CONFIT-pooled': {g: T.qhat(sc, a) for g in range(3)}}
                lbq = {int(g): T.qhat(ss[gc == g], a) for g in np.unique(gc)}
                scale_v = wv + T.GAMMA * C
            else:
                sc = np.abs(ca['y'] - np.clip(mc, 0, C)); ss = np.clip(mc, 0, C) - ca['y']; gv = T.health_state(mv)
                variants = {'T1-TSK': {g: T.qhat(sc, a) for g in range(3)}}; lbq = {g: T.qhat(ss, a) for g in range(3)}; scale_v = np.ones_like(mv)
            for vn, qs in variants.items():
                q = np.array([qs.get(int(g), T.qhat(sc, a)) for g in gv]); lo, hi = np.clip(mv - q * scale_v, 0, C), np.clip(mv + q * scale_v, 0, C)
                cov = (va['y'] >= lo) & (va['y'] <= hi)
                for g, gn in enumerate(['CRITICAL', 'DEGRADING', 'HEALTHY']):
                    s = gv == g; row[f'{vn}|{gn}|cov'] = float(cov[s].mean()) if s.sum() else None; row[f'{vn}|{gn}|n'] = int(s.sum())
                    row[f'{vn}|{gn}|width'] = float((hi - lo)[s].mean()) if s.sum() else None
                if vn != 'CONFIT-pooled': traj[vn] = (mv, lo, hi)
            q = np.array([lbq.get(int(g), T.qhat(ss, a)) for g in gv]); lb = np.clip(mv - q * scale_v, 0, C)
            near = np.abs(va['y'] - 15) <= 2
            row[f'{name}|lb_miss_near_lead'] = float(np.mean(lb[near] > va['y'][near])); row[f'{name}|lb_miss_all'] = float(np.mean(lb > va['y']))
            traj[name + '|lb'] = lb
        open(OUT, 'a').write(json.dumps(row) + '\n')
        if seed == 0:
            pickle.dump(dict(y=va['y'], u=va['u'], c=va['c'], **{k: v for k, v in traj.items()}), open(f'results/traj_{fd}_s0.pkl', 'wb'))
        print(fd, seed, {k: round(v, 3) for k, v in row.items() if isinstance(v, float) and 'cov' in k and 'CRITICAL' in k}, flush=True)
