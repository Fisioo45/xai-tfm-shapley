# Impute or recontextualize? Shapley explanations of tabular foundation models

Code and results for the paper *"Impute or Recontextualize? Shapley Explanations of Tabular Foundation
Models Answer Different Questions"*.

The study explains three tabular foundation models (TabPFN v2, TabPFN-3.5, TabICLv2) and two
gradient-boosted tree baselines (XGBoost, CatBoost) with Shapley values under two removal paradigms:

- **imputation**: the fitted model is kept and absent features are filled in from background rows;
- **remove-and-recontextualize (RaR)**: absent features are dropped from the context and the query, and
  the model is refit in context (for XGBoost: actual retraining).

## Contents

| Folder | What it holds |
| --- | --- |
| `experiments/` | all code: data generation, models, value functions, Shapley estimators, runners, analysis, figures |
| `results/` | the analysed results reported in the paper: metric tables (CSV), statistical summaries, figures |

The raw coalition values of every run (the input to all analysis scripts) are archived on Zenodo:
**https://doi.org/10.5281/zenodo.23414969**. With them, every number and figure in the paper can be
recomputed on a CPU without running any model.

## Experiments and scripts

| Paper | Experiment | Run (GPU) | Analysis (CPU) | Figures |
| --- | --- | --- | --- | --- |
| Sections 5.1-5.3 | E1/E2: synthetic grid, 120 conditions | `run_e1e2.py` | `analyze_e1e2.py`, `stats_e1e2.py` | `figures_e1e2.py` |
| Sections 3.4, 5.3 | Proposition 1 and oracle comparison (linear family) | none | `proposition_check.py`, `oracle_check.py` | none |
| Sections 5.4-5.5 | E3: stability, E5: context ensembling | `run_e3.py` | `analyze_e3.py` | `figures_e3.py` |
| Section 5.6 | E4: 12 OpenML datasets | `run_e4.py` | `analyze_e4.py` | `figures_e4.py` |
| Section 5.7 | E6: RaR vs existing conditional Shapley estimators (synthetic + real) | `run_e6.py` | `analyze_e6.py` | none |

Shared modules: `common.py` (synthetic data, models, value functions, chunked prediction) and
`shapley_estimators.py` (exact Shapley values, KernelSHAP, permutation sampling), and
`conditional_baselines.py` (Gaussian and empirical conditional sampling, masked surrogate, path-dependent TreeSHAP).

## Installation

Python 3.10 or 3.11 and a CUDA GPU are recommended (all runs used one NVIDIA RTX 4060 with 8 GB).

    pip install -r requirements.txt

TabPFN-3.5 weights are released under a non-commercial licence and are downloaded on first use; this
requires a Prior Labs API key in the environment variable `TABPFN_TOKEN` (see the TabPFN documentation).
This repository's own code is MIT-licensed.

## Reproducing the results

All commands are run from inside `experiments/`. Runs can be stopped at any time and resumed with the same
command; finished files are skipped.

**From the archived raw results (CPU, minutes).** Download and unzip the Zenodo archive into
`experiments/results/`, then:

    python analyze_e1e2.py && python stats_e1e2.py && python figures_e1e2.py
    python oracle_check.py && python proposition_check.py
    python analyze_e3.py && python figures_e3.py
    python analyze_e4.py && python figures_e4.py
    python analyze_e6.py

Outputs are written to `experiments/analysis/` and should match `results/`.

**From scratch (GPU).** Each runner has a `--smoke` option for a short test run.

    python run_e1e2.py      # 120 conditions, about 50-60 GPU-hours on an RTX 4060
    python run_e3.py        # 68 units, about 24 GPU-hours
    python run_e4.py        # 36 conditions, about 14 GPU-hours; datasets download from OpenML
    python run_e6.py --part syn    # 36 synthetic conditions; needs no earlier run, analysis needs E1/E2
    python run_e6.py --part real   # 36 real-data conditions; analysis needs E4

`--max-hours N` stops a run cleanly after N hours. Every run writes `run_config.json` with all settings
and package versions, and `run_log.txt` with progress.

## Citation

See `CITATION.cff`. [Full reference to be added after publication.]
