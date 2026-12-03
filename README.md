# CONFIT: risk controlled interval type 2 fuzzy prognostics for turbofan engine maintenance

Code, data and per run results for the paper

> G. Arul Dalton and A. Ramachandran, "Risk Controlled Interval Type 2 Fuzzy Prognostics for Turbofan Engine Maintenance," submitted to *IEEE Transactions on Fuzzy Systems*, 2026.

CONFIT trains an interval type 2 (IT2) Takagi Sugeno fuzzy network through exact, differentiable Karnik Mendel type reduction, so that the width of its footprint of uncertainty (FOU) follows the prediction error. The learned FOU then scales

1. **conformal remaining useful life (RUL) intervals** with a finite sample coverage guarantee in each linguistic health state (CRITICAL, DEGRADING, HEALTHY), and
2. **engine level risk control** of a lead time maintenance rule, whose expected failure rate lies between δ − 1/(n_E + 1) and a chosen target δ.

Every interval is traced to readable fuzzy rules. A full mapping from equations, Algorithm 1, tables and figures to the code is in [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md).

## Quick start

```bash
git clone https://github.com/iitrky/confit.git && cd confit
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
(cd data && sha256sum -c SHA256SUMS) # check the data copy
python scripts/smoke_test.py        # about 10 s on one CPU core
```

Use the model on a subset:

```python
from confit import train
r = train.run('FD001', 'CONFIT', seed=0)      # train, calibrate, evaluate
print(r['RMSE'], r['cov'], r['width'], r['winkler'])
```

## Reproduce the paper

```bash
bash reproduce.sh
```

runs every step below in order (one CPU core, no GPU; all steps are resumable or deterministic).

| Step | Command | Output | Paper |
|---|---|---|---|
| Main experiment, 4 subsets × 11 methods × 5 seeds | `python scripts/run_all.py FD001,FD003` and `FD002,FD004` | `results/results_*.jsonl` | Tables III, IV, ablations |
| Sensitivity (α, lead time, cost, rules) | `python scripts/sens.py FD001,FD002,FD003,FD004 5` | `results/sens.jsonl` | Section VI |
| Coverage within health states, trajectories | `python scripts/state.py` | `results/state.jsonl`, `results/traj_*.pkl` | Table V, Fig. 3 |
| Stored predictions | `python scripts/predstore.py` | `results/preds/*.npz` | input to the next two steps |
| Engine level risk control, engine balanced calibration | `python scripts/risk_control.py && python scripts/risk_control.py aggregate` | `results/risk_control.json`, `results/engine_balanced.json` | Table VI, Fig. 5 |
| Non uniform truncation sensitivity test | `python scripts/truncation.py` | `results/truncation.json` | Section VI-E |
| Statistics (Wilcoxon + Holm, Friedman) | `python scripts/analyze.py && python scripts/make_tables.py` | `results/tables.json`, `results/tables.md` | all tables |
| Linguistic rules | `python scripts/explain.py` | `results/rules.json` | Table VII |
| Figures | `python scripts/fig_blocks.py`, `fig_results.py`, `fig_risk.py`, `fig_ieee.py` | `figures/`, `paper/ieee/figs/` | Figs. 1–5 |

All results reported in the paper are already in `results/`, so the tables and figures can be rebuilt without retraining.

## Repository layout

| Path | Content |
|---|---|
| `confit/data.py` | C-MAPSS loading, regime clustering and normalisation, windows, level and trend features, engine level splits |
| `confit/model.py` | IT2 Takagi Sugeno network with exact, differentiable Karnik Mendel type reduction (JAX) |
| `confit/train.py` | training (MSE + FOU likelihood), Mondrian and weighted conformal calibration, all baselines, metrics, maintenance policy |
| `scripts/` | experiments, analyses and figures (table above), `smoke_test.py` |
| `data/` | NASA C-MAPSS FD001 to FD004 with `SHA256SUMS` |
| `results/` | every run as one JSON line, stored predictions and derived tables |
| `checkpoints/` | trained CONFIT networks (seed 0) |
| `figures/` | figures at journal size |
| `docs/IMPLEMENTATION.md` | equation, algorithm and hyperparameter to code mapping |
| `paper/ieee/` | IEEEtran LaTeX source of the manuscript (`pdflatex main.tex` twice); `buildrefs.py` regenerates `refs.tex` from the verified list in `paper/refs.py` |

## Methods compared

CONFIT, CONFIT-AW (cycle age weighting), CONFIT-pooled (no health states), IT2-raw (uncalibrated KM interval), IT2-split (unnormalised scores), IT2-MSE (no likelihood term), T1-TSK (type 1 rule base with split conformal), Ens-MLP (deep ensemble), MCD-MLP (Monte Carlo dropout), HGB-CQR (gradient boosting with conformalized quantile regression) and LSTM-CQR.

## Data

The Turbofan Engine Degradation Simulation Data Set (C-MAPSS) is provided by the NASA Ames Prognostics Center of Excellence (A. Saxena and K. Goebel, 2008) and is redistributed here unchanged for reproducibility; please cite the original source.

## Licence and citation

Code is released under the MIT licence (see `LICENSE`). If you use it, please cite the paper and `CITATION.cff`.
