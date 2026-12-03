"""IEEE two column versions of the result figures (7.16 in wide, 7 pt fonts) for paper/ieee.
Run from the repository root after fig_results.py and risk_control.py."""
import json, pickle, glob, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7.5, 'legend.fontsize': 6.3})
OUT = 'paper/ieee/figs'; W = 7.16
COL = {'CONFIT': '#08519c', 'T1-TSK': '#969696', 'Ens-MLP': '#31a354', 'MCD-MLP': '#a1d99b', 'HGB-CQR': '#e6550d', 'LSTM-CQR': '#756bb1'}

# trajectory (Fig. 3)
T = pickle.load(open('results/traj_FD001_s0.pkl', 'rb'))
units, y = T['u'], T['y']; lens = {u: (units == u).sum() for u in np.unique(units)}; uu = sorted(lens, key=lens.get)[len(lens) // 2]
s = units == uu; cyc = T['c'][s]
fig, axs = plt.subplots(1, 2, figsize=(W, 2.2), sharey=True)
for ax, m, lab in zip(axs, ['CONFIT', 'T1-TSK'], ['(a) CONFIT', '(b) T1-TSK with split conformal']):
    mv, lo, hi = (v[s] for v in T[m]); lb = T[m + '|lb'][s]
    ax.fill_between(cyc, lo, hi, color=COL[m], alpha=0.18, label='90 % interval')
    ax.plot(cyc, lb, color=COL[m], lw=1, ls='--', label='lower bound')
    ax.plot(cyc, y[s], 'k-', lw=1.1, label='true RUL'); ax.plot(cyc, mv, color='#c0392b', lw=0.8, label='point RUL')
    ax.axhline(15, color='#b8860b', ls=':', lw=0.9); k = np.where(lb <= 15)[0]
    if len(k):
        ax.axvline(cyc[k[0]], color='#b8860b', lw=1)
        ax.text(cyc[k[0]] - 3, 128, f'maintain, true RUL {y[s][k[0]]:.0f}', ha='right', fontsize=6.3, color='#7a5a00')
    ax.set_title(lab); ax.set_xlabel(f'operating cycle (FD001 validation engine {int(uu)})'); ax.set_ylim(0, 140)
axs[0].set_ylabel('RUL (cycles)'); axs[0].legend(loc='lower left', frameon=False)
plt.tight_layout(pad=0.3); plt.savefig(f'{OUT}/Fig3_trajectory.png', dpi=400); plt.close()

# coverage and width by band (Fig. 4)
B = json.load(open('results/bands.json')); M = B['methods']; blab = ['≤ 50', '51–100', '> 100']
fig, axs = plt.subplots(1, 2, figsize=(W, 2.3)); w = 0.13; hatch = ['', '//', '..', 'oo', 'xx', '\\\\']
for i, m in enumerate(M):
    for ax, v in zip(axs, (B['cov'], B['wid'])):
        ax.bar(np.arange(3) + (i - 2.5) * w, v[i], w, label=m, color=COL[m], hatch=hatch[i], edgecolor='k', lw=0.3)
axs[0].axhline(0.9, color='k', ls='--', lw=0.8); axs[0].set_ylim(0.5, 1.0); axs[0].set_ylabel('coverage'); axs[0].set_title('(a) Coverage by true RUL band')
axs[1].set_ylabel('mean width (cycles)'); axs[1].set_title('(b) Width by true RUL band')
for ax in axs: ax.set_xticks(range(3)); ax.set_xticklabels([f'RUL {b}\n(n = {c})' for b, c in zip(blab, B['n'])])
axs[1].set_ylim(0, 75); axs[1].legend(ncol=3, frameon=False, loc='upper left')
plt.tight_layout(pad=0.3); plt.savefig(f'{OUT}/Fig4_band_coverage.png', dpi=400); plt.close()

# risk control (Fig. 5)
A = json.load(open('results/risk_control.json')); FDS = ['FD001', 'FD002', 'FD003', 'FD004']; EPS = [0.05, 0.10, 0.20]
g = lambda m, e, mode, k: np.mean([A[f'{fd}|{m}|{e}|{mode}'][k] for fd in FDS])
fig, axs = plt.subplots(1, 2, figsize=(W, 2.45))
ax = axs[0]; ax.plot([0, 0.25], [0, 0.25], 'k:', lw=0.9, label='target δ')
for m in COL:
    ax.plot(EPS, [g(m, e, 'crc', 'fail') for e in EPS], '-o', color=COL[m], ms=3, lw=1.2)
    ax.plot(EPS, [g(m, e, 'window', 'fail') for e in EPS], '--s', color=COL[m], ms=2.8, lw=0.9, mfc='white')
for m in COL: ax.plot([], [], color=COL[m], lw=2.5, label=m)
ax.plot([], [], 'k-o', ms=3, label='engine level'); ax.plot([], [], 'k--s', ms=2.8, mfc='white', label='window level')
ax.set_xlabel('target failure rate δ'); ax.set_ylabel('observed failure rate'); ax.set_xlim(0.03, 0.22); ax.set_ylim(0, 0.37)
ax.set_title('(a) Failure rate of the maintenance rule'); ax.legend(ncol=2, frameon=False, loc='upper left')
ax = axs[1]; x = np.arange(len(COL)); w = 0.38; M2 = list(COL)
ax.bar(x - w / 2, [g(m, 0.1, 'window', 'waste') for m in M2], w, color='white', edgecolor=[COL[m] for m in M2], hatch='//', lw=1, label='window level')
ax.bar(x + w / 2, [g(m, 0.1, 'crc', 'waste') for m in M2], w, color=[COL[m] for m in M2], edgecolor='k', lw=0.4, label='engine level')
for i, m in enumerate(M2):
    fw = g(m, 0.1, 'window', 'fail')
    ax.text(i - w / 2, g(m, 0.1, 'window', 'waste') + 0.4, f'{fw:.2f}', ha='center', fontsize=5.8, rotation=90, color='#7f0000' if fw > 0.1 else '#333')
    ax.text(i + w / 2, g(m, 0.1, 'crc', 'waste') + 0.4, f"{g(m, 0.1, 'crc', 'fail'):.2f}", ha='center', fontsize=5.8, rotation=90)
ax.set_xticks(x); ax.set_xticklabels(M2, rotation=20); ax.set_ylabel('wasted life per engine (cycles)'); ax.set_ylim(0, 23)
ax.set_title('(b) Waste at δ = 0.10 (failure rate above bars)'); ax.legend(frameon=False)
plt.tight_layout(pad=0.3); plt.savefig(f'{OUT}/Fig5_risk_control.png', dpi=400); plt.close(); print('ok')
