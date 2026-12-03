"""Quick check that the installation works: trains CONFIT on FD001 (seed 0) with few epochs and prints test metrics (about 10 s on one CPU core)."""
import sys; sys.path.insert(0, '.')
from confit import train
r = train.run('FD001', 'CONFIT', 0, fast=True)
print({k: round(float(r[k]), 3) for k in ('RMSE', 'cov', 'width', 'winkler', 'val_cov', 'val_width', 'params')})
assert 0.7 < r['val_cov'] <= 1.0 and r['RMSE'] < 25, 'unexpected result'
print('smoke test passed')
