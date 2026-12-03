"""Figures 3 to 6 and the derived tables (bands.json, decision.json, selective.json)."""
import json, pickle, glob, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
R = [json.loads(l) for f in sorted(glob.glob('results/results_*.jsonl')) for l in open(f)]
S = [json.loads(l) for l in open('results/sens.jsonl')]; S = [s for s in S if s['method'] != 'ALL']
COL = {'CONFIT': '#08519c', 'T1-TSK': '#969696', 'Ens-MLP': '#31a354', 'MCD-MLP': '#a1d99b', 'HGB-CQR': '#e6550d', 'LSTM-CQR': '#756bb1'}

# ---------- Fig. 3: one validation engine, CONFIT against T1-TSK ----------
T = pickle.load(open('results/traj_FD001_s0.pkl', 'rb'))
units, y = T['u'], T['y']; lens = {u: (units == u).sum() for u in np.unique(units)}; uu = sorted(lens, key=lens.get)[len(lens) // 2]
s = units == uu; cyc = T['c'][s]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
for ax, m, lab in zip(axs, ['CONFIT', 'T1-TSK'], ['(a) CONFIT', '(b) T1-TSK with split conformal']):
    mv, lo, hi = (v[s] for v in T[m]); lb = T[m + '|lb'][s]
    ax.fill_between(cyc, lo, hi, color=COL[m], alpha=0.18, label='90 % interval Γ(x)')
    ax.plot(cyc, lb, color=COL[m], lw=1.1, ls='--', label='lower bound Λ(x)')
    ax.plot(cyc, y[s], 'k-', lw=1.3, label='true RUL'); ax.plot(cyc, mv, color='#c0392b', lw=0.9, label='point RUL ŷ')
    ax.axhline(15, color='#b8860b', ls=':', lw=1)
    k = np.where(lb <= 15)[0]
    if len(k):
        ax.axvline(cyc[k[0]], color='#b8860b', lw=1.2)
        ax.text(cyc[k[0]] - 3, 128, f'maintain, true RUL {y[s][k[0]]:.0f}', ha='right', fontsize=7.5, color='#7a5a00')
    ax.set_title(lab, fontsize=10); ax.set_xlabel(f'operating cycle (FD001 validation engine {int(uu)})'); ax.set_ylim(0, 140)
axs[0].set_ylabel('RUL (cycles)'); axs[0].legend(fontsize=7, loc='lower left', frameon=False)
plt.tight_layout(); plt.savefig('figures/Fig3_trajectory.png', dpi=300); plt.close()

# ---------- Fig. 4: coverage and width by true RUL band (test engines, pooled) ----------
methods = ['CONFIT', 'T1-TSK', 'Ens-MLP', 'MCD-MLP', 'HGB-CQR', 'LSTM-CQR']; blab = ['≤ 50', '51–100', '> 100']
cov = np.zeros((len(methods), 3)); wid = np.zeros((len(methods), 3)); cnt = np.zeros(3, int)
for i, m in enumerate(methods):
    Y, L, H = [], [], []
    for r in R:
        if r['method'] == m: Y += r['pred']['y']; L += r['pred']['lo']; H += r['pred']['hi']
    Y, L, H = map(np.array, (Y, L, H)); bands = [Y <= 50, (Y > 50) & (Y <= 100), Y > 100]
    for j, b in enumerate(bands):
        cov[i, j] = np.mean((Y[b] >= L[b]) & (Y[b] <= H[b])); wid[i, j] = np.mean(H[b] - L[b]); cnt[j] = b.sum()
fig, axs = plt.subplots(1, 2, figsize=(11, 3.3)); w = 0.13; hatch = ['', '//', '..', 'oo', 'xx', '\\\\']
for i, m in enumerate(methods):
    for ax, v in zip(axs, (cov, wid)):
        ax.bar(np.arange(3) + (i - 2.5) * w, v[i], w, label=m, color=COL[m], hatch=hatch[i], edgecolor='k', lw=0.4)
axs[0].axhline(0.9, color='k', ls='--', lw=1); axs[0].set_ylim(0.5, 1.0); axs[0].set_ylabel('coverage'); axs[0].set_title('(a) Coverage by true RUL band', fontsize=10)
axs[1].set_ylabel('mean width (cycles)'); axs[1].set_title('(b) Interval width by true RUL band', fontsize=10)
for ax in axs: ax.set_xticks(range(3)); ax.set_xticklabels([f'RUL {b}\n(n = {c})' for b, c in zip(blab, cnt)])
axs[1].legend(fontsize=7, ncol=2, frameon=False)
plt.tight_layout(); plt.savefig('figures/Fig4_band_coverage.png', dpi=300); plt.close()
json.dump(dict(methods=methods, cov=cov.tolist(), wid=wid.tolist(), n=cnt.tolist()), open('results/bands.json', 'w'), indent=1)

# ---------- Fig. 5: decision trade off from the sensitivity study ----------
LB = ['CONFIT-LB', 'T1-TSK-LB', 'Ens-MLP-LB', 'HGB-CQR-LB']; ALPHAS = [0.05, 0.1, 0.2, 0.3]; LEADS = [10, 15, 20, 30]
dec = {}
for m in LB:
    for a in ALPHAS:
        rs = [s for s in S if s['method'] == m and abs(s['alpha'] - a) < 1e-9]
        if not rs: continue
        n = np.array([s.get('n_engines', 1) for s in rs], float)
        for L in LEADS:
            F = np.array([s[f'fail_{L}'] for s in rs]); W = np.array([s[f'waste_{L}'] for s in rs])
            dec[f'{m}|{a}|{L}'] = dict(fail=float(np.mean(F)), waste=float(np.mean(W)), runs=len(rs),
                                       lb_cov=float(np.mean([s['lb_cov'] for s in rs])))
json.dump(dec, open('results/decision.json', 'w'), indent=1)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.5))
for m in LB:
    b = m[:-3]; pts = [dec.get(f'{m}|{a}|15') for a in ALPHAS]
    xs = [p['waste'] for p in pts if p]; ys = [p['fail'] for p in pts if p]
    axs[0].plot(xs, ys, '-o', color=COL[b], ms=4, label=b)
    for a, p in zip(ALPHAS, pts):
        if p and b == 'CONFIT': axs[0].annotate(f'α={a}', (p['waste'], p['fail']), (4, 4), textcoords='offset points', fontsize=7, color=COL[b])
axs[0].set_xlabel('mean wasted life per engine (cycles)'); axs[0].set_ylabel('failure rate'); axs[0].set_title('(a) Risk and waste over α (lead time 15)', fontsize=10)
axs[0].legend(fontsize=7.5, frameon=False)
kap = np.linspace(0, 1000, 201); env = {}
for m in LB:
    b = m[:-3]; pts = [dec[f'{m}|{a}|15'] for a in ALPHAS if f'{m}|{a}|15' in dec]
    c = np.array([[p['fail'] * kk + p['waste'] for kk in kap] for p in pts]).min(0)   # lower envelope over the alpha grid
    env[b] = c.tolist(); axs[1].plot(kap, c, color=COL[b], lw=1.5, label=b)
axs[1].set_xlabel('cost ratio κ (failure / wasted cycle)'); axs[1].set_ylabel('lowest cost per engine over α')
axs[1].set_title('(b) Cost of the best α on the grid against κ', fontsize=10)
axs[1].legend(fontsize=7.5, frameon=False)
json.dump(dict(kappa=kap.tolist(), envelope=env), open('results/decision_envelope.json', 'w'))
plt.tight_layout(); plt.savefig('figures/FigS1_alpha_tradeoff.png', dpi=300); plt.close()

# ---------- Fig. 6: selective prediction on the test engines ----------
rates = np.linspace(0, 0.5, 11); sel = {}
fig, axs = plt.subplots(1, 2, figsize=(11, 3.3))
for m in ['CONFIT', 'Ens-MLP', 'MCD-MLP', 'HGB-CQR', 'T1-TSK']:
    covs, rmses = [], []
    for q in rates:
        cv, se = [], []
        for r in R:
            if r['method'] != m: continue
            p = r['pred']; yy, yh, lo, hi = (np.array(p[k]) for k in ('y', 'yh', 'lo', 'hi'))
            keep = np.argsort(hi - lo, kind='stable')[:max(1, int(round(len(yy) * (1 - q))))]
            cv.append(np.mean((yy[keep] >= lo[keep]) & (yy[keep] <= hi[keep]))); se.append(np.sqrt(np.mean((yh[keep] - yy[keep]) ** 2)))
        covs.append(float(np.mean(cv))); rmses.append(float(np.mean(se)))
    sel[m] = dict(rate=rates.tolist(), cov=covs, rmse=rmses)
    axs[0].plot(rates, rmses, '-o', ms=3, color=COL[m], label=m); axs[1].plot(rates, covs, '-o', ms=3, color=COL[m], label=m)
axs[0].set_xlabel('fraction referred to inspection (widest intervals)'); axs[0].set_ylabel('RMSE of retained engines'); axs[0].set_title('(a) Accuracy of automated decisions', fontsize=10)
axs[1].axhline(0.9, color='k', ls='--', lw=1); axs[1].set_xlabel('fraction referred to inspection (widest intervals)'); axs[1].set_ylabel('coverage of retained engines'); axs[1].set_title('(b) Coverage of automated decisions', fontsize=10)
axs[0].legend(fontsize=7.5, frameon=False)
plt.tight_layout(); plt.savefig('figures/Fig5_selective.png', dpi=300); plt.close()
json.dump(sel, open('results/selective.json', 'w'), indent=1)
print('figures done')
