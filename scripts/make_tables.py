"""Markdown tables for the manuscript from results/tables.json, sens.jsonl, state.jsonl and rules.json."""
import json, numpy as np, collections
from pathlib import Path
T = json.load(open('results/tables.json')); SM = T['summary']
FDS = ['FD001', 'FD002', 'FD003', 'FD004']
MAIN = ['CONFIT', 'T1-TSK', 'Ens-MLP', 'MCD-MLP', 'HGB-CQR', 'LSTM-CQR']
ABL = ['CONFIT', 'CONFIT-AW', 'CONFIT-pooled', 'IT2-MSE', 'IT2-split', 'IT2-raw']
g = lambda fd, m, k, i=0: SM[f'{fd}|{m}'][k][i]
out = []
def bold_best(vals, low=True):
    b = min(vals) if low else max(vals); return ['**' + f + '**' if v == b else f for v, f in vals_fmt(vals)]
def vals_fmt(vals): return [(v, f) for v, f in vals]

# Table 5: point accuracy
L = ['| Method | FD001 | FD002 | FD003 | FD004 |', '|---|---|---|---|---|']
best = {fd: min(g(fd, m, 'RMSE') for m in MAIN) for fd in FDS}
for m in MAIN:
    cells = []
    for fd in FDS:
        s = f"{g(fd, m, 'RMSE'):.2f} ± {g(fd, m, 'RMSE', 1):.2f} ({g(fd, m, 'Score'):.0f})"
        cells.append(f'**{s}**' if abs(g(fd, m, 'RMSE') - best[fd]) < 1e-9 else s)
    L.append(f"| {m}{' (proposed)' if m == 'CONFIT' else ''} | " + ' | '.join(cells) + ' |')
out += ['TABLE5', *L, '']

# Table 6: interval quality
L = ['| Subset | Method | Coverage test | Coverage validation | Width (cycles) | Interval score | Worst band coverage | Width–error correlation |', '|---|---|---|---|---|---|---|---|']
for fd in FDS:
    bi = min(g(fd, m, 'winkler') for m in MAIN); bw = min(g(fd, m, 'width') for m in MAIN)
    for m in MAIN:
        IS = f"{g(fd, m, 'winkler'):.1f} ± {g(fd, m, 'winkler', 1):.1f}"; W = f"{g(fd, m, 'width'):.1f}"
        if g(fd, m, 'winkler') == bi: IS = f'**{IS}**'
        if g(fd, m, 'width') == bw: W = f'**{W}**'
        L.append(f"| {fd if m == MAIN[0] else ''} | {m} | {g(fd, m, 'cov'):.3f} | {g(fd, m, 'val_cov'):.3f} | {W} | {IS} | {g(fd, m, 'val_worst_band_cov'):.2f} | {g(fd, m, 'rho'):.2f} |")
out += ['TABLE6', *L, '']

# Table 7: maintenance decision
L = ['| Method | Cost FD001 | Cost FD002 | Cost FD003 | Cost FD004 | Failure rate | Waste (cycles) | Mean cost |', '|---|---|---|---|---|---|---|---|']
rows = MAIN + ['CONFIT point']
for m in rows:
    if m == 'CONFIT point':
        c = [g(fd, 'CONFIT', 'pol_cost_point') for fd in FDS]; f = np.mean([g(fd, 'CONFIT', 'pol_fail_rate_point') for fd in FDS]); w = np.mean([g(fd, 'CONFIT', 'pol_waste_point') for fd in FDS])
        name = 'CONFIT point estimate only'
    else:
        c = [g(fd, m, 'pol_cost') for fd in FDS]; f = np.mean([g(fd, m, 'pol_fail_rate') for fd in FDS]); w = np.mean([g(fd, m, 'pol_waste') for fd in FDS]); name = m
    L.append(f"| {name} | " + ' | '.join(f'{x:.1f}' for x in c) + f' | {f:.3f} | {w:.1f} | {np.mean(c):.1f} |')
out += ['TABLE7', *L, '']

# Table 8: ablation (mean over subsets)
L = ['| Variant | Removed or added element | Coverage validation | Width (cycles) | Interval score | Width–error correlation | Cost |', '|---|---|---|---|---|---|---|']
desc = {'CONFIT': 'full method', 'CONFIT-AW': '+ cycle age weights', 'CONFIT-pooled': '− health state groups', 'IT2-MSE': '− likelihood term', 'IT2-split': '− FOU normalisation', 'IT2-raw': '− conformal calibration'}
for m in ABL:
    mm = lambda k: np.mean([g(fd, m, k) for fd in FDS])
    L.append(f"| {m} | {desc[m]} | {mm('val_cov'):.3f} | {mm('width'):.1f} | {mm('winkler'):.1f} | {mm('rho'):.2f} | {mm('pol_cost'):.1f} |")
out += ['TABLE8', *L, '']

# Table 9: paired tests
L = ['| Compared with | IS wins / 20 | IS mean difference | IS Holm p | Cost wins / 20 | Cost mean difference | Cost Holm p |', '|---|---|---|---|---|---|---|']
for b in ['T1-TSK', 'Ens-MLP', 'MCD-MLP', 'HGB-CQR', 'LSTM-CQR', 'IT2-split', 'IT2-MSE', 'CONFIT-pooled']:
    a, c = T['tests']['winkler'][b], T['tests']['pol_cost'][b]
    fp = lambda p: '< 0.001' if p < 0.001 else f'{p:.3f}'
    L.append(f"| {b} | {a['wins']} | {a['mean_diff']:+.2f} | {fp(a['p_holm'])} | {c['wins']} | {c['mean_diff']:+.2f} | {fp(c['p_holm'])} |")
rk = T['ranks']
L.append(f"| Friedman mean rank of CONFIT among six methods | {rk['winkler']['mean_rank']['CONFIT']:.2f} | | p {rk['winkler']['p']:.1e} | {rk['pol_cost']['mean_rank']['CONFIT']:.2f} | | p {rk['pol_cost']['p']:.1e} |")
out += ['TABLE9', *L, '']

# Table 10: coverage within predicted health states (validation windows)
if Path('results/state.jsonl').exists():
    S = [json.loads(l) for l in open('results/state.jsonl')]
    L = ['| Subset | Method | CRITICAL coverage | DEGRADING coverage | HEALTHY coverage | Worst state | CRITICAL width | Lower bound miss near ℓ |', '|---|---|---|---|---|---|---|---|']
    for fd in FDS:
        rs = [r for r in S if r['data'] == fd]
        if not rs: continue
        for m in ['CONFIT', 'CONFIT-pooled', 'T1-TSK']:
            cv = [np.nanmean([r[f'{m}|{st}|cov'] if r.get(f'{m}|{st}|cov') is not None else np.nan for r in rs]) for st in ['CRITICAL', 'DEGRADING', 'HEALTHY']]
            wd = np.nanmean([r[f'{m}|CRITICAL|width'] for r in rs if r.get(f'{m}|CRITICAL|width') is not None])
            lbm = np.mean([r[f"{'CONFIT' if m != 'T1-TSK' else 'T1-TSK'}|lb_miss_near_lead"] for r in rs]) if m != 'CONFIT-pooled' else np.nan
            L.append(f"| {fd if m == 'CONFIT' else ''} | {m} | {cv[0]:.3f} | {cv[1]:.3f} | {cv[2]:.3f} | {min(cv):.3f} | {wd:.1f} | {'–' if np.isnan(lbm) else f'{lbm:.3f}'} |")
    out += ['TABLE10', *L, f'(runs per subset: {len(rs)})', '']

# Table 11: sensitivity to alpha and rule number
if Path('results/sens.jsonl').exists():
    Ss = [json.loads(l) for l in open('results/sens.jsonl')]; Ss = [s for s in Ss if s['method'] != 'ALL']
    for s in Ss: s['method'] = s['method'].replace('FOUCAL', 'CONFIT')
    L = ['| Method | α | Coverage test | Width | Interval score | One sided bound coverage | Failure rate (ℓ = 15) | Waste (ℓ = 15) |', '|---|---|---|---|---|---|---|---|']
    for m in ['CONFIT', 'T1-TSK', 'Ens-MLP', 'HGB-CQR']:
        for a in [0.05, 0.1, 0.2, 0.3]:
            two = [s for s in Ss if s['method'] == m and abs(s['alpha'] - a) < 1e-9]; one = [s for s in Ss if s['method'] == m + '-LB' and abs(s['alpha'] - a) < 1e-9]
            if not two: continue
            L.append(f"| {m if a == 0.05 else ''} | {a:.2f} | {np.mean([s['cov'] for s in two]):.3f} | {np.mean([s['width'] for s in two]):.1f} | {np.mean([s['winkler'] for s in two]):.1f} | {np.mean([s['lb_cov'] for s in one]):.3f} | {np.mean([s['fail_15'] for s in one]):.3f} | {np.mean([s['waste_15'] for s in one]):.1f} |")
    out += ['TABLE11', *L, f'(runs: {len(set((s["data"], s["seed"]) for s in Ss))})', '']
    L = ['| Rules R | Parameters | Coverage test | Width | Interval score | RMSE |', '|---|---|---|---|---|---|']
    for R_, m in [(4, 'CONFIT-R4'), (8, 'CONFIT-R8'), (16, 'CONFIT'), (32, 'CONFIT-R32')]:
        rs = [s for s in Ss if s['method'] == m and abs(s['alpha'] - 0.1) < 1e-9]
        L.append(f"| {R_} | {R_ * (5 * 28 + 1):,} | {np.mean([s['cov'] for s in rs]):.3f} | {np.mean([s['width'] for s in rs]):.1f} | {np.mean([s['winkler'] for s in rs]):.1f} | {np.mean([s['RMSE'] for s in rs]):.2f} |")
    out += ['TABLE12', *L, '']
    # lead time sweep at alpha 0.1 for the one sided bounds, pooled
    L = ['| Method | ℓ = 10 | ℓ = 15 | ℓ = 20 | ℓ = 30 |', '|---|---|---|---|---|']
    for m in ['CONFIT', 'T1-TSK', 'Ens-MLP', 'HGB-CQR']:
        one = [s for s in Ss if s['method'] == m + '-LB' and abs(s['alpha'] - 0.1) < 1e-9]
        L.append(f'| {m} | ' + ' | '.join(f"{np.mean([s[f'fail_{l}'] for s in one]):.3f} / {np.mean([s[f'waste_{l}'] for s in one]):.1f}" for l in [10, 15, 20, 30]) + ' |')
    out += ['TABLE13', *L, '']
Path('results/tables.md').write_text('\n'.join(out)); print('\n'.join(out))

# Table: engine level risk control against window level bounds (pooled over subsets)
if Path('results/risk_control.json').exists():
    A = json.load(open('results/risk_control.json'))
    gg = lambda m, e, mode, k: np.mean([A[f'{fd}|{m}|{e}|{mode}'][k] for fd in FDS])
    L = ['| Method | Window level, ε = 0.05 | Engine level, ε = 0.05 | Window level, ε = 0.10 | Engine level, ε = 0.10 | Window level, ε = 0.20 | Engine level, ε = 0.20 |', '|---|---|---|---|---|---|---|']
    for m in ['CONFIT', 'IT2-MSE', 'T1-TSK', 'Ens-MLP', 'MCD-MLP', 'HGB-CQR', 'LSTM-CQR']:
        cells = []
        for e in [0.05, 0.1, 0.2]:
            for mode in ['window', 'crc']:
                f_, w_ = gg(m, e, mode, 'fail'), gg(m, e, mode, 'waste'); s = f'{f_:.3f} / {w_:.1f}'
                cells.append(f'**{s}**' if mode == 'window' and f_ > e else s)
        L.append(f'| {m} | ' + ' | '.join(cells) + ' |')
    out += ['TABLE_RC', *L, '']
    L = ['| Subset | Engines held out | Window level fail / waste | Engine level fail / waste | Waste reduction |', '|---|---|---|---|---|']
    for fd in FDS:
        w_, c_ = A[f'{fd}|CONFIT|0.1|window'], A[f'{fd}|CONFIT|0.1|crc']
        L.append(f"| {fd} | {c_['n']:.0f} | {w_['fail']:.3f} / {w_['waste']:.1f} | {c_['fail']:.3f} / {c_['waste']:.1f} | {100 * (1 - c_['waste'] / w_['waste']):.0f} % |")
    out += ['TABLE_RC_FD', *L, '']
if Path('results/engine_balanced.json').exists():
    Bj = json.load(open('results/engine_balanced.json'))
    L = ['| Method | Calibration | Coverage | Width (cycles) | Interval score | Coverage RUL ≤ 50 | Coverage RUL 51–100 | Coverage RUL > 100 |', '|---|---|---|---|---|---|---|---|']
    for m in ['CONFIT', 'T1-TSK', 'Ens-MLP']:
        for v, lab in [('window', 'window level'), ('engine', 'engine balanced')]:
            mm = lambda k: np.mean([Bj[f'{fd}|{m}'][f'{v}_{k}'] for fd in FDS])
            L.append(f"| {m if v == 'window' else ''} | {lab} | {mm('cov'):.3f} | {mm('width'):.1f} | {mm('IS'):.1f} | {mm('cov_le50'):.3f} | {mm('cov_51_100'):.3f} | {mm('cov_gt100'):.3f} |")
    out += ['TABLE_EB', *L, '']
Path('results/tables.md').write_text('\n'.join(out))
