import sys, json, pickle, os, traceback; sys.path.insert(0, '.')
from confit import train
from pathlib import Path
FDS = sys.argv[1].split(','); OUT = Path(f'results/results_{"_".join(FDS)}.jsonl')
METHODS = ['CONFIT', 'CONFIT-AW', 'CONFIT-pooled', 'IT2-raw', 'IT2-split', 'IT2-MSE', 'T1-TSK', 'Ens-MLP', 'MCD-MLP', 'HGB-CQR', 'LSTM-CQR']
done = set()
if OUT.exists():
    for l in open(OUT): r = json.loads(l); done.add((r['data'], r['method'], r['seed']))
for s in range(5):
    for fd in FDS:
        for m in METHODS:
            if (fd, m, s) in done: continue
            try: r = train.run(fd, m, s)
            except Exception: traceback.print_exc(); continue
            if m == 'CONFIT' and s == 0: pickle.dump(r['_p'], open(f'checkpoints/confit_{fd}_s0.pkl', 'wb'))
            r = {k: v for k, v in r.items() if not k.startswith('_')}; r.update(data=fd, method=m, seed=s)
            open(OUT, 'a').write(json.dumps(r, default=float) + '\n'); print(fd, m, s, round(r['RMSE'], 2), round(r['cov'], 3), round(r['winkler'], 1), round(r['pol_cost'], 1), flush=True)
