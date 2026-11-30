#!/bin/bash
# Reproduces every result in results/ (about 3.5 hours on 2 cores), then stats.json and figures/.
set -e
cd "$(dirname "$0")"
python3 run_regtest.py
python3 posture_static_3d.py
python3 run_simulations.py det
python3 tka_timeseries.py
python3 run_simulations.py tka
for k in primary anthro recruit fit comply jitter all; do python3 run_simulations.py $k; done
for s in male female; do python3 run_scaled_sensitivity.py $s; done
PROC_N=20 python3 run_simulations.py procmc
python3 make_stats.py
python3 make_figures.py 1 2 3 4
