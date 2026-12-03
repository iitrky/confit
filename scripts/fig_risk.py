"""Fig. 5: engine level risk control against window level calibration (from results/risk_control.json)."""
import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
A = json.load(open('results/risk_control.json')); FDS = ['FD001', 'FD002', 'FD003', 'FD004']; EPS = [0.05, 0.10, 0.20]
COL = {'CONFIT': '#08519c', 'T1-TSK': '#969696', 'Ens-MLP': '#31a354', 'MCD-MLP': '#a1d99b', 'HGB-CQR': '#e6550d', 'LSTM-CQR': '#756bb1'}
M = ['CONFIT', 'T1-TSK', 'Ens-MLP', 'MCD-MLP', 'HGB-CQR', 'LSTM-CQR']
g = lambda m, e, mode, k: np.mean([A[f'{fd}|{m}|{e}|{mode}'][k] for fd in FDS])
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
ax = axs[0]; ax.plot([0, 0.25], [0, 0.25], 'k:', lw=1, label='target ε')
for m in M:
    ax.plot(EPS, [g(m, e, 'crc', 'fail') for e in EPS], '-o', color=COL[m], ms=4, lw=1.4)
    ax.plot(EPS, [g(m, e, 'window', 'fail') for e in EPS], '--s', color=COL[m], ms=3.5, lw=1, mfc='white')
for m in M: ax.plot([], [], color=COL[m], lw=3, label=m)
ax.plot([], [], 'k-o', ms=4, label='engine level control'); ax.plot([], [], 'k--s', ms=3.5, mfc='white', label='window level bound')
ax.set_xlabel('target failure rate ε'); ax.set_ylabel('observed failure rate'); ax.set_xlim(0.03, 0.22); ax.set_ylim(0, 0.37)
ax.set_title('(a) Failure rate of the maintenance rule', fontsize=10); ax.legend(fontsize=6.8, ncol=2, frameon=False, loc='upper left')
ax = axs[1]; x = np.arange(len(M)); w = 0.38
ax.bar(x - w / 2, [g(m, 0.1, 'window', 'waste') for m in M], w, color='white', edgecolor=[COL[m] for m in M], hatch='//', lw=1.2, label='window level bound')
ax.bar(x + w / 2, [g(m, 0.1, 'crc', 'waste') for m in M], w, color=[COL[m] for m in M], edgecolor='k', lw=0.5, label='engine level control')
for i, m in enumerate(M):
    fw = g(m, 0.1, 'window', 'fail')
    ax.text(i - w / 2, g(m, 0.1, 'window', 'waste') + 0.4, f'{fw:.2f}', ha='center', fontsize=6.8, rotation=90, color='#7f0000' if fw > 0.1 else '#333')
    ax.text(i + w / 2, g(m, 0.1, 'crc', 'waste') + 0.4, f"{g(m, 0.1, 'crc', 'fail'):.2f}", ha='center', fontsize=6.8, rotation=90)
ax.set_xticks(x); ax.set_xticklabels(M, rotation=20, fontsize=8); ax.set_ylabel('mean wasted life per engine (cycles)')
ax.set_ylim(0, 22); ax.set_title('(b) Waste at ε = 0.10 (observed failure rate above bars)', fontsize=10); ax.legend(fontsize=7.5, frameon=False)
plt.tight_layout(); plt.savefig('figures/Fig6_risk_control.png', dpi=300); plt.close(); print('ok')
