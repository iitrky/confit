"""Aggregate per-run results into tables.json (means, standard deviations, ranks and paired tests)."""
import json, sys, numpy as np
from collections import defaultdict
from pathlib import Path
from scipy.stats import wilcoxon, friedmanchisquare

REN = {'FOUCAL': 'CONFIT', 'FOUCAL-AW': 'CONFIT-AW', 'FOUCAL-noMondrian': 'CONFIT-pooled'}  # names used by the pre-release runs
FILES = sys.argv[1:] or sorted(Path('results').glob('results_*.jsonl'))
rows = [json.loads(l) for f in FILES for l in open(f)]
for r in rows: r['method'] = REN.get(r['method'], r['method'])
FDS = ['FD001', 'FD002', 'FD003', 'FD004']
KEYS = ['RMSE', 'MAE', 'Score', 'cov', 'width', 'winkler', 'worst_band_cov', 'worst_regime_cov', 'rho', 'val_cov', 'val_width', 'val_winkler',
        'val_worst_band_cov', 'val_worst_regime_cov', 'pol_fail_rate', 'pol_waste', 'pol_cost', 'pol_cost_point', 'pol_fail_rate_point', 'pol_waste_point',
        'latency_ms', 'train_s', 'params']
agg = defaultdict(lambda: defaultdict(list))
for r in rows:
    for k in KEYS:
        if k in r and r[k] is not None: agg[(r['data'], r['method'])][k].append(float(r[k]))
out = {'summary': {}, 'tests': {}, 'ranks': {}, 'n_seeds': {}}
for (fd, m), d in agg.items():
    out['summary'][f'{fd}|{m}'] = {k: [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0] for k, v in d.items()}
    out['n_seeds'][f'{fd}|{m}'] = len(d['RMSE'])
# paired comparisons over (subset, seed) pairs
by = {(r['data'], r['method'], r['seed']): r for r in rows}
methods = sorted({r['method'] for r in rows})
pairs = sorted({(r['data'], r['seed']) for r in rows})
BASE = ['T1-TSK', 'Ens-MLP', 'MCD-MLP', 'HGB-CQR', 'LSTM-CQR', 'IT2-raw', 'IT2-split', 'IT2-MSE', 'CONFIT-pooled', 'CONFIT-AW']
for metric in ['winkler', 'pol_cost', 'width', 'RMSE']:
    res = {}
    for b in BASE:
        P = [(by[(f, 'CONFIT', s)][metric], by[(f, b, s)][metric]) for f, s in pairs if (f, 'CONFIT', s) in by and (f, b, s) in by]
        if len(P) < 5: continue
        a, c = np.array(P).T
        p = float(wilcoxon(a, c).pvalue) if np.any(a != c) else 1.0
        res[b] = dict(n=len(P), wins=int(np.sum(a < c)), mean_diff=float(np.mean(a - c)), p=p)
    # Holm correction across baselines
    ks = sorted(res, key=lambda k: res[k]['p']); m_ = len(ks); prev = 0
    for i, k in enumerate(ks):
        prev = max(prev, min(1.0, (m_ - i) * res[k]['p'])); res[k]['p_holm'] = prev
    out['tests'][metric] = res
# Friedman ranks over complete (subset, seed) blocks for the main comparison
MAIN = ['CONFIT', 'T1-TSK', 'Ens-MLP', 'MCD-MLP', 'HGB-CQR', 'LSTM-CQR']
for metric in ['winkler', 'pol_cost']:
    blocks = [[by[(f, m, s)][metric] for m in MAIN] for f, s in pairs if all((f, m, s) in by for m in MAIN)]
    if len(blocks) >= 3:
        B = np.array(blocks); rk = np.argsort(np.argsort(B, 1), 1) + 1
        st = friedmanchisquare(*B.T)
        out['ranks'][metric] = dict(blocks=len(blocks), mean_rank={m: float(rk[:, i].mean()) for i, m in enumerate(MAIN)}, chi2=float(st.statistic), p=float(st.pvalue))
# pooled policy over seeds (each seed has the same number of validation engines)
Path('results/tables.json').write_text(json.dumps(out, indent=1))
for fd in FDS:
    print(fd)
    for m in methods:
        s = out['summary'].get(f'{fd}|{m}')
        if not s: continue
        print(f"  {m:15s} n={out['n_seeds'][f'{fd}|{m}']} RMSE {s['RMSE'][0]:6.2f} cov {s['cov'][0]:.3f} vcov {s['val_cov'][0]:.3f} W {s['width'][0]:5.1f} IS {s['winkler'][0]:5.1f}"
              f" wb {s['worst_band_cov'][0]:.2f} vwb {s['val_worst_band_cov'][0]:.2f} fail {s['pol_fail_rate'][0]:.3f} waste {s['pol_waste'][0]:5.1f} cost {s['pol_cost'][0]:5.1f} pt {s['pol_cost_point'][0]:5.1f}")
print(json.dumps(out['tests'], indent=0)[:3000]); print(out['ranks'])
