# CONFIT implementation details

This document maps every part of the paper *Risk Controlled Interval Type 2 Fuzzy Prognostics for Turbofan Engine Maintenance* (IEEE Transactions on Fuzzy Systems submission) to the code that produces it. Equation, section, table and figure numbers refer to the submitted manuscript.

## 1. Software and hardware

| Item | Value |
|---|---|
| Language | Python 3.10 or newer |
| Learning framework | JAX + Optax (fuzzy networks, MLPs, LSTM) |
| Other libraries | NumPy, pandas, SciPy, scikit-learn (k-means, HistGradientBoosting), Matplotlib |
| Hardware | one CPU core, no GPU (all reported timings) |
| Test bed | sandboxed Linux container, Python virtual environment, fixed seeds 0 to 4 |
| Runtime | about 0.6 h of summed training time for the 220 main runs (field `train_s` in `results/results_*.jsonl`), plus data loading and the offline analyses; about 8 s for the smoke test |

## 2. Package `confit/`

### 2.1 `confit/data.py` — preprocessing, segmentation and input representation (Section IV-A)

| Paper element | Code |
|---|---|
| 14 informative sensors (T24 … W32) | `SENS`, `NAMES` |
| Operating regimes: k-means, K = 6 on FD002 and FD004, one regime on FD001 and FD003 | `load()`, `KMeans(6, …)` on `o1, o2, o3` |
| Engine level split 70 / 10 / 20 % (training / validation / calibration), seed dependent, no engine shared | `load()`: `va_u`, `ca_u`, `tr_u` |
| z score per regime with training engine statistics only | `mu`, `sd` in `load()` |
| Windows of T = 30 cycles, stride 2 for training, stride 1 elsewhere, short engines padded | `build()` |
| Piecewise linear RUL target, cap Y_max = 125 (Eq. 1) | `r = np.minimum(..., cap)` |
| Official test set: last window of each truncated engine with true RUL | `build(..., last_only=True, true_rul=rul)` |
| Level and trend features φ(x) ∈ [0,1]^D, D = 28 (Eq. 4) | `feats()`: mean of the last 5 cycles and least squares slope, min–max scaled on training engines |

Data path: `data/` (or the environment variable `CONFIT_DATA`).

### 2.2 `confit/model.py` — interval type 2 Takagi Sugeno network (Section IV-B)

| Paper element | Code |
|---|---|
| Parameters m_{r,d}, σ^L, σ^U = σ^L(1 + softplus(ρ)), importance β = softplus(ν), consequents w_r, b_r (Eq. 5) | `init()`: keys `c`, `ls`, `dl`, `a`, `w`, `b` |
| Lower and upper Gaussian grades and weighted product t norm, firing interval [f^L_r, f^U_r] (Eq. 6) | `firing()` (log domain, common scale) |
| First order consequents y_r = w_rᵀφ + b_r | `consequents()` |
| Exact KM end points y_l, y_u by enumerating all R + 1 switch points, differentiable (Eqs. 7–8) | `km()` |
| Point RUL ŷ = (y_l + y_u)/2 and FOU width u = y_u − y_l (Eq. 9) | `forward()` |

Type 1 TSK (T1-TSK baseline, Proposition 2) is the same model with `it2=False`, which sets σ^U = σ^L.

### 2.3 `confit/train.py` — training, calibration, baselines, metrics

| Paper element | Code |
|---|---|
| α = 0.10, width floor γ = 0.02 × 125 = 2.5 cycles | `ALPHA`, `GAMMA` |
| Linguistic health states CRITICAL ≤ 50 < DEGRADING ≤ 100 < HEALTHY | `STATES`, `health_state()` |
| Loss: MSE + η_N Gaussian NLL with ς = u/2 + ε and stop gradient on ŷ + η_β sparsity (Eq. 10) | `fit_tsk()` → `loss()` (`lam`, `1e-4` term) |
| k-means initialisation of R = 16 centres, Adam, cosine decay, gradient clipping, early stopping on validation RMSE | `fit_tsk()`, `adam_loop()` |
| Normalised score e = \|y − ŷ\| / (u + γ) (Eq. 11) | `sc_all` in `run()` |
| Conformal quantile ⌈(n+1)(1−α)⌉ order statistic | `qhat()` |
| Mondrian (per state) quantile, fallback to pooled when n_g < 30 (Eq. 12, Theorem 1) | `grp()`, `qs` in `run()` |
| Weighted quantile (engine balanced, cycle age weighted) (Eq. 13) | `wquantile()`, `age_weights()` |
| Lead time maintenance policy, failures and waste | `policy()` |
| Metrics: RMSE, MAE, asymmetric score, coverage, width, interval score (Eq. 17), worst state / regime coverage, Spearman ρ | `evaluate()` |
| Baselines | `fit_ens()` (Ens-MLP), `fit_mcd()` (MCD-MLP), `fit_hgb_q()` (HGB-CQR), `fit_lstm_q()` (LSTM-CQR), `fit_tsk(it2=False)` (T1-TSK) |
| Ablations | `run()` method names `IT2-raw`, `IT2-split`, `IT2-MSE`, `CONFIT-pooled`, `CONFIT-AW` |
| One entry point per (subset, method, seed) | `run(fd, method, seed, fast=False)` |

### 2.4 Algorithm 1 to code

| Algorithm 1 line | Code |
|---|---|
| 1 cluster settings, z score, windows, features | `data.load()` |
| 2–3 cut windows, compute φ(x), initialise by k-means | `data.load()`, `train.fit_tsk()` |
| 4–8 Adam epochs with Eqs. 5–10, keep best validation RMSE | `train.adam_loop()` |
| 9–12 calibration scores and per state quantiles | `train.run()` |
| 13–14 engine scores λ*_j | `scripts/risk_control.py: engines()` |
| 15 λ̂_δ order statistic (Eq. 15, Theorem 2) | `scripts/risk_control.py` |
| Output interval Γ(x), state h(x), rules, decision | `train.run()`, `scripts/explain.py` |

## 3. Scripts and the results they produce

| Script | Produces | Used in the paper |
|---|---|---|
| `scripts/run_all.py FD001,FD003` and `FD002,FD004` | `results/results_*.jsonl` (4 subsets × 11 methods × 5 seeds), `checkpoints/` | Tables III, IV, ablations (VI-E) |
| `scripts/analyze.py` | `results/tables.json` (means, std, Wilcoxon + Holm, Friedman ranks) | Tables III, IV, statistics in Section VI |
| `scripts/make_tables.py` | `results/tables.md` | all tables |
| `scripts/state.py` | `results/state.jsonl`, `results/traj_*.pkl` | Table V, Fig. 3 |
| `scripts/sens.py FD001,FD002,FD003,FD004 5` | `results/sens.jsonl` | sensitivity (α, ℓ, cost ratio, R) |
| `scripts/predstore.py` | `results/preds/*.npz` (calibration, validation, test predictions of every method) | input of the offline analyses |
| `scripts/risk_control.py` then `scripts/risk_control.py aggregate` | `results/risk_control.json`, `results/engine_balanced.json`, `results/rc/` | Table VI, Fig. 5, Theorem 2 check, CONFIT-EB |
| `scripts/truncation.py` | `results/truncation.json` | truncation sensitivity test (Section VI-E) |
| `scripts/explain.py` | `results/rules.json` | Table VII |
| `scripts/fig_blocks.py` | Fig. 1 (system model), Fig. 2 (mechanism) | Figs. 1–2 |
| `scripts/fig_results.py`, `scripts/fig_risk.py` | `figures/` | journal-size figures |
| `scripts/fig_ieee.py` | `paper/ieee/figs/Fig3–Fig5` | Figs. 3–5 of the IEEE version |

## 4. Hyperparameters

| Name | Symbol | Value |
|---|---|---|
| Window length | T | 30 cycles |
| RUL cap | Y_max | 125 cycles |
| Features | D | 28 (14 levels, 14 trends) |
| Rules | R | 16 (sensitivity 8–32) |
| Parameters of CONFIT | | R(5D + 1) = 2,256 |
| Optimiser | | Adam, lr 3 × 10⁻³, cosine decay, clip 1.0, batch 512, 80 epochs |
| Likelihood weight | η_N | 10⁻³ |
| Sparsity weight | η_β | 10⁻⁴ |
| Width floor | γ | 2.5 cycles |
| Scale floor | ε | 0.01 |
| Miscoverage | α | 0.10 |
| State thresholds | τ₁, τ₂ | 50, 100 cycles |
| Minimum state size | | 30 calibration windows |
| Lead time | ℓ | 15 cycles |
| Failure targets | δ | 0.05, 0.10, 0.20 |
| Engine splits for risk control | | 300 per seed, 1,500 per subset |
| Truncation test | | 400 repetitions per run, laws uniform, Beta(3,1), Beta(1,3), C-MAPSS like |
| Seeds | | 0, 1, 2, 3, 4 |
| Ens-MLP | | 5 MLPs 64–64, 60 epochs |
| MCD-MLP | | dropout 0.2, 30 passes |
| HGB-CQR | | pinball loss at α/2, 0.5, 1 − α/2 |
| LSTM-CQR | | 48 hidden units, 30 epochs |

## 5. Data integrity

`data/SHA256SUMS` lists the checksums of the twelve C-MAPSS files. Run `(cd data && sha256sum -c SHA256SUMS)` before any experiment.

## 6. Determinism

All randomness is seeded (`numpy.random.RandomState(seed)`, `jax.random.PRNGKey(seed)`, k-means `random_state`). Results can differ in the last digit across CPU types because of floating point reduction order in JAX.
