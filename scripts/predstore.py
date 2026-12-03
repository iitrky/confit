"""Store per window predictions of every method on the calibration, validation and test windows,
so that all calibration and decision analyses (engine balanced calibration, conformal risk control,
repeated engine splits) can be computed offline. Writes results/preds/{subset}_s{seed}.npz."""
import sys; sys.path.insert(0, '.')
import time, numpy as np
from pathlib import Path
from confit import train as T, data as Da

FDS = sys.argv[1].split(',') if len(sys.argv) > 1 else ['FD001', 'FD002', 'FD003', 'FD004']
SEEDS = range(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
OUT = Path('results/preds'); OUT.mkdir(parents=True, exist_ok=True)
for fd in FDS:
    for seed in SEEDS:
        f = OUT / f'{fd}_s{seed}.npz'
        if f.exists(): continue
        t0 = time.time(); d = Da.load(fd, seed); C = d['cap']; S = {k: d[k] for k in ('ca', 'va', 'te')}
        z = {}
        for k, v in S.items():
            for a in ('y', 'u', 'c', 'g'): z[f'{k}_{a}'] = np.asarray(v[a])
        for name, it2, nll in [('CONFIT', True, True), ('IT2-MSE', True, False), ('T1-TSK', False, False)]:
            _, out = T.fit_tsk(d, seed, it2=it2, nll=nll)
            for k, v in S.items(): m, w = out(v['F']); z[f'{name}|{k}|m'] = m * C; z[f'{name}|{k}|s'] = w * C
        for name, fit in [('Ens-MLP', T.fit_ens), ('MCD-MLP', T.fit_mcd)]:
            _, out = fit(d, seed)
            for k, v in S.items(): m, s = out(v['F']); z[f'{name}|{k}|m'] = m * C; z[f'{name}|{k}|s'] = s * C
        for name, fit, key in [('HGB-CQR', T.fit_hgb_q, 'F'), ('LSTM-CQR', T.fit_lstm_q, 'X')]:
            _, out = fit(d, seed)
            for k, v in S.items(): z[f'{name}|{k}|q'] = out(v[key]) * C
        np.savez_compressed(f, **z)
        print(fd, seed, f'{time.time() - t0:.0f}s', flush=True)
