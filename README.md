# Projected quantum isolation kernels for label-free stress monitoring

Code for the paper "Projected Quantum Isolation Kernels for Label-Free Stress Monitoring: Noise
Invariance, Shot Cost, and Encoding Limits" (under double-blind review). Every number, table and figure
in the paper is produced by the scripts in this repository.

## Contents

| Path | What it is |
|---|---|
| `*.py` | Feature extraction, pipeline, analyses and figures (see below); results are written to `Output/` |
| `requirements.txt` | Pinned libraries the results depend on |
| `requirements-lock-windows.txt` | Complete environment used for the paper |
| `LICENSE` | Apache License 2.0 |

## Requirements

Python 3.11 (the paper used 3.11.9 on Windows). No GPU, quantum hardware or IBM account is needed:
the IBM device models are the offline fake backends of `qiskit-ibm-runtime`.

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the libraries the results depend on and installs the CPU build of PyTorch;
`requirements-lock-windows.txt` is the complete environment used for the paper. Keep `qiskit` and
`qiskit-ibm-runtime` at the pinned versions: the calibration snapshots of the fake backends ship inside
`qiskit-ibm-runtime`, and the routing of the entangling circuit depends on the `qiskit` version.

## Data

WESAD (Schmidt et al., ICMI 2018) and SWELL-KW (Koldijk et al., ICMI 2014) are public and are not
redistributed here; obtain them from their authors. Build the five feature tables (60 s windows, 5 s hop,
never across a condition boundary):

```
python qad_build_features.py --wesad-root <folder containing S2/S2.pkl ... S17/S17.pkl> --out Dataset
python qad_build_features.py --swell-raw-root <folder with the SWELL-KW .S00 files> --out Dataset
python fix_eda_csv.py --data-dir Dataset
```

The tables behind the paper were built with an earlier version of the extractor and then corrected with
`fix_eda_csv.py`, which sets the SCR amplitudes to 0 in windows without a skin-conductance response; the
current extractor already does this, so the last command changes nothing on a fresh build. The extractor
uses `neurokit2` for R-peak detection and EDA decomposition when it is installed and a SciPy fallback
otherwise; which was used for the original tables was not recorded, so rebuilt tables may differ slightly
and the results may differ in the last digits. `python qad_build_features.py --selftest` checks the
extractor without data.

## Reproducing the results

```
# 1. All model runs (most of the runtime).
#    --dry-run lists the commands; --only <stage> runs one stage
#    (readout, main, tost, noise, noisegrid, shots, negctrl, modep, sensitivity).
python run_plan.py

# 2. Analyses that start from the feature tables
python pq_invariance_check.py        # about 20 minutes
python device_noise.py
python check_deepsvdd.py

# 3. Analyses of the run outputs
python endpoints.py
python detection_rate.py
python extra_checks.py
python negctrl_summary.py
python shots_scaling.py
python shots_scaling_b.py --jobs 3   # 15-60 minutes
python bandwidth_figure.py
python test_copula.py --real --all-cells --skip-synthetic --data-dir Dataset
python test_copula.py --real --all-cells --skip-synthetic --data-dir Dataset --onboard-minutes 2
python bench_inference.py            # timings depend on the CPU

# 4. Figures and the table of the paper's values
python method_overview.py
python paper_numbers.py              # last: writes Output/paper/numbers.csv and Fig. 2
```

All results are written to `Output/`. `run_plan.py` skips model runs whose outputs already exist, so an
interrupted run can be resumed.

## Where each result comes from

| In the paper | Script |
|---|---|
| Feature tables | `qad_build_features.py`, then `fix_eda_csv.py` |
| Fig. 1 | `method_overview.py` |
| Table I; Table II except Deep SVDD; equivalence results in Section V-D | `endpoints.py` (after stage `main`) |
| Table II, Deep SVDD row | `check_deepsvdd.py` |
| Fig. 2; primary-design numbers (power, subjects needed, S2, alarms running at onset) | `paper_numbers.py` |
| Detection rate and latency | `detection_rate.py` |
| Latency with the counter reset | `extra_checks.py` |
| Sensitivity variants (non-overlapping windows, tail reserve, mean pooling) | stage `sensitivity` |
| Feature-level check (92 predictions, 23 placements) | `pq_invariance_check.py` |
| Pipeline noise effects, one-factor grid, capping effects | stages `noise`, `noisegrid` |
| Readout diagnostic | stage `readout` |
| Negative controls, Fig. 3 | stage `negctrl`, then `negctrl_summary.py` |
| IBM device noise models | `device_noise.py` |
| Table III, shot-effect rows and slopes | stage `shots`, then `shots_scaling.py` |
| Table III, gap and flip rows; limitation 7 | `shots_scaling_b.py` |
| Timing | `bench_inference.py` |
| Fig. 4, legacy-map values, aliasing shares | stage `sensitivity`, then `bandwidth_figure.py` |
| Out-of-range shares | `test_copula.py --real` |
| Onboarding mode, two and five minutes (limitation 5) | stage `modep` |
| All reported values in one table | `paper_numbers.py` |

## Finding a number from the paper

After all runs, `Output/paper/numbers.csv` (written by `paper_numbers.py`) holds the values reported in
the paper, each with the value as printed, the unrounded value and the result file it comes from
(column `source`).

## Deviations from the analysis plan

The analysis plan was finalised before the first run. Changes made afterwards:

- The Deep SVDD baseline was replaced: the original code measured the distance to the mean autoencoder
  code without the Deep SVDD objective. `qad_core.py` still produces that arm (`UC:DeepSVDD`), which is
  not reported; the Deep SVDD row of Table II comes from `check_deepsvdd.py`.
- The twelve secondary contrasts were grouped into one Holm family after unadjusted results had been
  seen, the most conservative reading of the plan.
- The Wilcoxon robustness check of the primary endpoint was added with `endpoints.py`, after the first runs.
- The feature-level check (`pq_invariance_check.py`) and the IBM device-noise run (`device_noise.py`)
  were added later; their predictions were written down before each ran.
- The latency analysis with the debounce counter reset at condition boundaries (`extra_checks.py`) was
  added after the first results; it is exploratory.
- `noise_penalty.py`: a pandas column-name error was fixed after its first table, and the capping effect
  and the noise-plus-capping difference were added as descriptive outputs.
- `bandwidth_figure.py`: the aliasing share first counted only qubits with theta > +pi/2; it now counts
  |theta| > pi/2. Descriptive only.
- `pq_invariance_check.py`: a plotting error was fixed after all cases had been computed; cases, levels,
  seeds and thresholds are unchanged.
- Comments in the scripts were edited for publication and one descriptive column was renamed; no
  computation changed.

## Seeds

Main runs: 42, 7, 123, 2, 11 (metrics averaged over seeds within subject). One-factor grid, shots,
negative controls and device noise: 42. Legacy-map sweep (Fig. 4): 42, 7, 123.