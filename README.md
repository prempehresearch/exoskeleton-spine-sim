# Passive back-support exoskeleton and lumbar loading in orthopaedic surgeons

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24698496.svg)](https://doi.org/10.5281/zenodo.24698496)

Code, inputs, and simulation outputs for the manuscript:

> Prempeh AGA, Jildeh TR. *Can a Passive Exoskeleton Protect the Orthopaedic Surgeon's Back? A Musculoskeletal Simulation Study.* (submitted)

The model estimates L4-L5 compression in a standing surgeon with and without a passive back-support exoskeleton. Every number, table, and figure in the manuscript can be regenerated from this repository.

## Model summary

- Three-dimensional, quasi-static model of the L4-L5 joint with 23 trunk muscles (Hill-type force bounds).
- Muscle forces are solved by static optimization: minimize the sum of normalized muscle forces raised to an exponent (2 in the primary model), subject to moment equilibrium in all three planes.
- Muscle force is resolved along each muscle's line of action. In the primary model the erector spinae, multifidus, quadratus lumborum, psoas, and rectus abdominis act parallel to the disc axis, and the external and internal obliques act at 45 degrees to it (Schultz and Andersson 1981). Every simulation also records compression under a lower-bound assumption (axial share taken from each muscle's moment-arm vector) and an upper-bound assumption (all muscle force along the disc axis).
- The exoskeleton is a passive sagittal-plane extension torque that engages at 15 degrees of trunk flexion and reaches 25 Nm nominal torque at 45 degrees, scaled by a transmission factor (0.95 in the primary model).
- Surgical cases are posture sequences sampled every 5 seconds. Outcomes are cumulative compressive dose (MN·s) and peak compression (N).
- Monte Carlo populations of simulated surgeons vary body size, case duration, muscle recruitment, device fit, wear consistency, and posture.

## Repository layout

| Path | Contents |
|---|---|
| `model/` | Body segment parameters, muscle parameters, posture library, surgical procedure library (15 orthopaedic procedures with cited operative times) |
| `simulation/` | Inverse dynamics, Hill-type muscle model, static optimization, joint reactions |
| `analysis/` | Time-series simulation loop and Monte Carlo sampling |
| `run_simulations.py` | Main runner for the deterministic, population, and procedure analyses |
| `posture_static_3d.py` | Static loads in the five canonical postures and the flexion sweep (Table 1, Figure 1) |
| `tka_timeseries.py` | Time course for the mean surgeon in primary total knee arthroplasty (Figure 3) |
| `run_scaled_sensitivity.py` | Male and female populations with sex-specific segment fractions and height-scaled lever arms |
| `make_stats.py` | Computes every number reported in the manuscript from `results/` and writes `stats.json` |
| `make_figures.py` | Builds Figures 1 to 4 (greyscale TIFF, 1200 dpi) from `results/` and `stats.json` |
| `run_regtest.py` | Deterministic regression check (about 30 seconds) |
| `run_all.sh` | Runs the full pipeline end to end |
| `results/` | Simulation outputs used in the manuscript (CSV) |
| `figures/` | Manuscript figures |

## Reproducing the results

Requires Python 3.11 or later.

```bash
pip install -r requirements.txt
python3 run_regtest.py        # should print "Regression test passed."
./run_all.sh                  # full pipeline, about 3.5 hours on 2 cores
```

Set `N_WORKERS` to use more processor cores, for example `N_WORKERS=8 ./run_all.sh`. Each simulated surgeon draws from its own random stream derived from a fixed master seed (42), so results do not depend on the number of workers.

To rebuild the statistics and figures from the included outputs without rerunning the simulations:

```bash
python3 make_stats.py
python3 make_figures.py 1 2 3 4
```

## Output files

All files in `results/` are comma-separated. Dose is in MN·s, compression in N, and reductions in percent. Columns ending in `_lower` and `_upper` give the same quantity under the lower-bound and upper-bound line-of-action assumptions.

| File | Contents |
|---|---|
| `postures_static_3d.csv` | Static loads in postures P1 to P5 for a surgeon of 82 kg and 1.77 m (Table 1) |
| `flexion_sweep_3d.csv` | Compression from 0 to 60 degrees of flexion without and with the device (Figure 1) |
| `deterministic.csv` | Population-mean surgeon: 15 procedures at cited durations, torque series, capacity-scaling checks, reference case (Appendix Tables A3, A5, A6) |
| `var_*.csv` | 60-minute reference case, 100 simulated surgeons per variability scenario (Table 2, Figure 2) |
| `tka_mc.csv` | Primary total knee arthroplasty, 100 simulated surgeons (Table 3) |
| `tka_timeseries_meansurgeon.csv` | Time course for the mean surgeon in primary total knee arthroplasty (Figure 3) |
| `proc_mc.csv` | The other 14 procedures, 20 simulated surgeons each |
| `scaled_EnsembleB_fitted_worn_{male,female}.csv` | Male and female populations with sex-specific segment fractions |

## License

Code is released under the MIT License (see `LICENSE`). Simulation outputs in `results/` and figures in `figures/` are released under CC BY 4.0.

## Citation

If you use this code, please cite the manuscript above and this repository (see `CITATION.cff`). The archived version used for the manuscript is v1.0.0, https://doi.org/10.5281/zenodo.24698497. The DOI https://doi.org/10.5281/zenodo.24698496 always resolves to the latest version.

## Contact

Toufic R. Jildeh, MD, Department of Orthopaedic Surgery, Michigan State University (jildehto@msu.edu)
