#!/usr/bin/env bash
# Reproduces every number, table and figure of the paper on one CPU core. Run from the repository root.
set -euo pipefail
(cd data && sha256sum -c SHA256SUMS)
python scripts/smoke_test.py
python scripts/run_all.py FD001,FD003            # main experiment (resumable)
python scripts/run_all.py FD002,FD004
python scripts/sens.py FD001,FD002,FD003,FD004 5 # sensitivity study
python scripts/state.py                          # per state coverage, trajectories
python scripts/predstore.py                      # stored predictions for offline analyses
python scripts/risk_control.py                   # engine level risk control, engine balanced calibration
python scripts/risk_control.py aggregate
python scripts/truncation.py                     # non uniform truncation sensitivity test
python scripts/analyze.py                        # tables and statistical tests
python scripts/make_tables.py
python scripts/explain.py                        # linguistic rules
python scripts/fig_blocks.py && python scripts/fig_results.py && python scripts/fig_risk.py && python scripts/fig_ieee.py
FIG_SCALE=0.68 FIG_OUT=paper/ieee/figs python scripts/fig_blocks.py
echo "done: results/ and figures/ regenerated"
