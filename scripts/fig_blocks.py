"""Fig. 1 (system architecture) and Fig. 2 (FOU and calibration mechanism)."""
import itertools
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import FancyBboxPatch
import os
plt.rcParams['font.family'] = 'DejaVu Sans'
SC = float(os.environ.get('FIG_SCALE', 1.0)); FSC = 1.0 if SC >= 1 else 0.8; OUT = os.environ.get('FIG_OUT', 'figures')   # FIG_SCALE < 1 gives the IEEE two column size
INK = '#2b2b2b'

def box(ax, x, y, w, h, t, c, fs=8.4, bold_title=True):
    fs = fs * FSC
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', fc=c, ec=INK, lw=0.9))
    lines = t.split('\n')
    if bold_title and len(lines) > 1:
        ax.text(x + w / 2, y + h - 0.2, lines[0], ha='center', va='top', fontsize=fs, weight='bold', color=INK)
        ax.text(x + w / 2, y + (h - 0.3) / 2, '\n'.join(lines[1:]), ha='center', va='center', fontsize=fs - 0.6, color=INK)
    else:
        ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=INK)

def arr(ax, a, b, t=None, off=(0, 0.12), ls='-', c=INK):
    ax.annotate('', b, a, arrowprops=dict(arrowstyle='-|>', lw=1.1, color=c, ls=ls, mutation_scale=10))
    if t: ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], t, fontsize=7.4 * FSC, ha='center', color=c)

def path(ax, pts, t=None, tp=None, ls='-', c=INK):
    xs, ys = zip(*pts); ax.plot(xs[:-1], ys[:-1], color=c, lw=1.1, ls=ls)
    ax.annotate('', pts[-1], pts[-2], arrowprops=dict(arrowstyle='-|>', lw=1.1, color=c, ls=ls, mutation_scale=10))
    if t: ax.text(tp[0], tp[1], t, fontsize=7.4 * FSC, color=c, ha='center')

def lane(ax, y, h, t, c):
    ax.add_patch(FancyBboxPatch((0.05, y), 13.9, h, boxstyle='round,pad=0.0,rounding_size=0.05', fc=c, ec='none'))
    ax.text(13.7, y + h - 0.1, t, fontsize=8.2 * FSC, va='top', ha='right', style='italic', color='#555')

# ---------------- Fig. 1: system architecture ----------------
fig, ax = plt.subplots(figsize=(13.5 * SC, 7.7 * SC)); ax.set_xlim(0, 14); ax.set_ylim(0, 8.05); ax.axis('off')
lane(ax, 5.75, 2.25, 'Layer 1  Condition monitoring and representation', '#f3f6fb')
lane(ax, 3.25, 2.35, 'Layer 2  Interval type 2 fuzzy network (trained offline)', '#fdf7ec')
lane(ax, 0.1, 2.5, 'Layer 3  Risk calibration and maintenance decision', '#eef7f0')
# layer 1
box(ax, 0.4, 6.0, 2.4, 1.45, 'Fleet sensor stream\n14 sensors, 3 operating\nsettings, cycle age a', '#ffffff')
box(ax, 3.3, 6.0, 2.6, 1.45, 'Regime normalisation\nk-means on settings\n(K = 6 for FD002, FD004),\nz score per regime', '#ffffff')
box(ax, 6.4, 6.0, 2.6, 1.45, 'Window encoder\nlast T = 30 cycles\nlevel and trend features\n$\\varphi(x) \\in [0, 1]^{D}$, D = 28', '#ffffff')
box(ax, 9.5, 6.0, 4.1, 1.45, 'Engine level data split\ntraining 70 %, validation 10 %,\ncalibration 20 % of engines\n(no engine shared across sets)', '#ffffff')
arr(ax, (2.8, 6.72), (3.3, 6.72)); arr(ax, (5.9, 6.72), (6.4, 6.72)); arr(ax, (9.0, 6.72), (9.5, 6.72))
# layer 2
box(ax, 0.4, 3.25, 3.1, 1.6, 'IT2 Gaussian antecedents\ncentre $m_{r,d}$, widths $\\sigma^{L}_{r,d} \\leq \\sigma^{U}_{r,d}$\nFOU = band between the\nlower and upper MF', '#ffffff')
box(ax, 4.0, 3.25, 2.9, 1.6, 'Rule base, R = 16\nfiring interval $[f^{L}_{r}, f^{U}_{r}]$\nweighted product t norm\nlinear consequent $y_{r}(x)$', '#ffffff')
box(ax, 7.4, 3.25, 2.9, 1.6, 'Exact KM type reduction\nall R + 1 switch points\nend points $[y_{l}, y_{u}]$\ndifferentiable', '#ffffff')
box(ax, 10.8, 3.25, 2.8, 1.6, 'Outputs\npoint RUL $\\hat{y} = (y_{l} + y_{u})/2$\nFOU width $u = y_{u} - y_{l}$\nloss: MSE + $\\eta_{N}$ NLL($u/2$)', '#ffffff')
arr(ax, (3.5, 4.05), (4.0, 4.05)); arr(ax, (6.9, 4.05), (7.4, 4.05)); arr(ax, (10.3, 4.05), (10.8, 4.05))
path(ax, [(7.7, 6.0), (7.7, 5.55), (1.95, 5.55), (1.95, 4.85)], 'φ(x)', (4.8, 5.6))
# layer 3
box(ax, 0.4, 0.3, 3.0, 1.95, 'Linguistic health state\n$h(x)$ from $\\hat{y}$:\nCRITICAL ≤ 50 < DEGRADING\n≤ 100 < HEALTHY', '#ffffff')
box(ax, 3.9, 0.3, 3.3, 1.95, 'Mondrian calibration\n$e = |y - \\hat{y}|\\,/\\,(u + \\gamma)$\nquantile $\\hat{q}_{g}$ per state $g$,\nengine balanced weights $1/N_{j}$', '#ffffff')
box(ax, 7.7, 0.3, 2.75, 1.95, 'Calibrated RUL interval\n$\\Gamma(x) = \\hat{y} \\pm \\hat{q}_{h(x)}(u + \\gamma)$\ncoverage $\\geq 1 - \\alpha$\nwithin each state', '#ffffff')
box(ax, 10.95, 0.3, 2.65, 1.95, 'Engine level risk control\nscore $\\lambda^{*}_{j}$ per engine,\n$\\hat{\\lambda}_{\\delta}$ = order statistic;\nact when $\\hat{y} - \\hat{\\lambda}_{\\delta}(u+\\gamma) \\leq \\ell$\nP(failure) $\\leq \\delta$', '#fff4d6')
path(ax, [(12.2, 3.25), (12.2, 2.9), (1.9, 2.9), (1.9, 2.2)], '$\\hat{y}$, $u$', (7.0, 2.94))
arr(ax, (3.4, 1.27), (3.9, 1.27)); arr(ax, (7.2, 1.27), (7.7, 1.27)); arr(ax, (10.45, 1.27), (10.95, 1.27))
path(ax, [(13.6, 6.3), (13.85, 6.3), (13.85, 2.7), (5.55, 2.7), (5.55, 2.2)], 'calibration engines (held out), model parameters frozen', (9.6, 2.74), ls='--', c='#2f6b3a')
plt.savefig(f'{OUT}/Fig1_architecture.png', dpi=300, bbox_inches='tight'); plt.close()

# ---------------- Fig. 2: FOU mechanism ----------------
if SC < 1: plt.rcParams.update({'font.size': 6.8})
fig = plt.figure(figsize=(13 * SC, 4.0 * SC + 0.6 * (1 - SC))); g = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.05, 1.15], wspace=0.42)
ax = fig.add_subplot(g[0]); x = np.linspace(0, 1, 400); c, sl = 0.55, 0.09; su = sl * 1.8
lo = np.exp(-(x - c) ** 2 / (2 * sl ** 2)); hi = np.exp(-(x - c) ** 2 / (2 * su ** 2))
ax.fill_between(x, lo, hi, color='#9ecae1', alpha=0.7, label='footprint of uncertainty')
ax.plot(x, hi, color='#08519c', lw=1.5, label='upper MF (width $\\sigma^{U}$)'); ax.plot(x, lo, color='#c0392b', lw=1.5, label='lower MF (width $\\sigma^{L}$)')
xv = 0.72; ax.vlines(xv, np.exp(-(xv - c) ** 2 / (2 * sl ** 2)), np.exp(-(xv - c) ** 2 / (2 * su ** 2)), color='k', lw=2)
ax.annotate('membership\ninterval at $\\varphi_{d}$', (xv, 0.4), (0.74, 0.62), fontsize=7.5 * FSC, arrowprops=dict(arrowstyle='->', lw=0.8))
ax.set_title('(a) IT2 antecedent and FOU', fontsize=9.5 * FSC); ax.set_xlabel('feature $\\varphi_{d}$ (scaled)'); ax.set_ylabel('membership grade'); ax.set_ylim(0, 1.4)
ax.legend(fontsize=7 * FSC, loc='upper left', frameon=False)
ax = fig.add_subplot(g[1]); R = 6; rng = np.random.default_rng(3); yr = np.sort(rng.uniform(20, 110, R)); fl = rng.uniform(0.1, 0.5, R); fh = fl + rng.uniform(0.2, 0.6, R)
for i in range(R): ax.plot([yr[i]] * 2, [fl[i], fh[i]], color='#6baed6', lw=4, solid_capstyle='butt')
ax.scatter(yr, fl, color='#c0392b', zorder=3, s=14, label='lower firing $f^{L}_{r}$'); ax.scatter(yr, fh, color='#08519c', zorder=3, s=14, label='upper firing $f^{U}_{r}$')
vals = [np.sum(np.where(cc, fh, fl) * yr) / np.sum(np.where(cc, fh, fl)) for cc in itertools.product([0, 1], repeat=R)]
ax.axvspan(min(vals), max(vals), color='#fdae6b', alpha=0.35, label='KM interval $[y_{l}, y_{u}]$')
ax.axvline((min(vals) + max(vals)) / 2, color='#7f2704', lw=1.2, ls='--', label='point RUL $\\hat{y}$')
ax.set_title('(b) Firing intervals, KM interval', fontsize=9.5 * FSC); ax.set_xlabel('rule consequent $y_{r}$ (cycles)'); ax.set_ylabel('firing strength'); ax.set_ylim(0, 1.15)
ax.legend(fontsize=7 * FSC, loc='upper right', frameon=False)
ax = fig.add_subplot(g[2]); t = np.arange(0, 141); y = np.maximum(125 - np.maximum(t - 15, 0), 0)[::-1][:141]
true = np.clip(140 - t, 0, 125).astype(float); yh = true + 6 * np.sin(t / 9)
u = 6 + 0.12 * np.abs(true - 60); q = np.where(yh <= 50, 1.1, np.where(yh <= 100, 1.4, 1.7))
lo_, hi_ = np.clip(yh - q * (u + 2.5), 0, 125), np.clip(yh + q * (u + 2.5), 0, 125)
ax.fill_between(t, lo_, hi_, color='#c7e9c0', label='calibrated interval $\\Gamma(x)$')
ax.plot(t, true, color=INK, lw=1.3, label='true RUL'); ax.plot(t, yh, color='#08519c', lw=1.1, ls='--', label='point RUL $\\hat{y}$')
ax.axhline(15, color='#b8860b', lw=1, ls=':'); ax.text(2, 18, 'lead time ℓ', fontsize=7.4 * FSC, color='#b8860b')
k = np.where(lo_ <= 15)[0][0]; ax.axvline(t[k], color='#b8860b', lw=1.2)
ax.annotate('maintenance\ntriggered', (t[k], lo_[k]), (t[k] - 80, 25), fontsize=7.4 * FSC, arrowprops=dict(arrowstyle='->', color='#b8860b'), color='#7a5a00')
ax.set_title('(c) Interval and decision rule', fontsize=9.5 * FSC); ax.set_xlabel('operating cycle'); ax.set_ylabel('RUL (cycles)')
ax.legend(fontsize=7 * FSC, loc='upper right', frameon=False); ax.set_ylim(0, 150)
plt.savefig(f'{OUT}/Fig2_mechanism.png', dpi=300, bbox_inches='tight'); plt.close()
print('ok')
