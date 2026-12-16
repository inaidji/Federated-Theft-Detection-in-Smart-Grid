# Federated learning for electricity theft detection: a leakage-free benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25302647.svg)](https://doi.org/10.5281/zenodo.25302647)

This repository contains the code, configurations and per-run results for the paper:

> [AUTHORS]. *[FINAL TITLE]*. Energy Conversion and Management: X, [YEAR]. DOI: [DOI]

It simulates federated training of an LSTM theft detector with 64 building-level clients built from the public TDD2022 dataset. The protocol is leakage-free: calendar weeks are assigned to training, validation and test before windowing, windows never cross role boundaries, and scaling is fitted on training hours only. The repository compares six aggregation rules (FedAvg, FedProx, FedAdam, coordinate-wise trimmed mean, coordinate-wise median and Krum) across seven experiments: IID, building-level and Dirichlet partitions, model poisoning, generalisation, scalability, differential privacy, and a FedDP-style baseline. There are 477 runs in total. Every table and figure in the paper's results section is regenerated from the files in `results/` by one script.

## 1. Installation

You need Python 3.11. A CUDA GPU is recommended for training; the result files and the table script need only a CPU.

```
git clone https://github.com/inaidji/Federated-Theft-Detection-in-Smart-Grid.git
cd Federated-Theft-Detection-in-Smart-Grid
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -r requirements.txt
```

## 2. Data

The dataset is not redistributed here. Download TDD2022 (Zidi et al., Mendeley Data, DOI [10.17632/c3c7329tjj.3](https://data.mendeley.com/datasets/c3c7329tjj/3)) and put its CSV file (560,640 rows) in `data/raw/`.

The loader expects the column names of the published file:
- the ten `...[kW](Hourly)` channels;
- `Class`, the building type;
- `theft`, one of `Normal` or `Theft1`–`Theft6`.

It assumes the rows are in the published order. It checks the row count and that every building type splits into four complete 8,760-hour series. On first use it caches the 64 series in `data/series_cache.npz`.

## 3. Checks

```
python tests/test_all.py
```

The test file holds 36 checks. They cover the aggregator mathematics against reference implementations, the absence of shared hours between training and test windows, scaling fitted on training hours only, the partitions and heterogeneity statistics, and the DP accountant.

## 4. Reproducing the paper

| Exp. | Question | Configuration | Runs |
|------|----------|---------------|------|
| E1 | Accuracy under heterogeneity | `configs/exp1_main.yaml`, `configs/exp1_central.yaml` | 85 |
| E2 | Hyperparameter sensitivity | `configs/exp2_sensitivity.yaml` | 66 |
| E3 | Malicious clients | `configs/exp3_clean.yaml`, `configs/exp3_robustness.yaml` | 180 |
| E4 | Generalisation | `configs/exp4_generalization.yaml`, `configs/exp4b_unseen_theft.yaml` | 99 |
| E5 | Scalability and client failures | `configs/exp5_scalability.yaml` | 24 |
| E6 | Differential privacy | `configs/exp6_privacy.yaml` | 12 |
| E7 | FedDP-style voting classifier | `scripts/run_exp7.sh` | 12 |

To run one configuration:

```
python -m fltheft.run --config configs/base.yaml --set algo=trimmed trim_beta=0.2 seed=1
```

To run a whole experiment grid (resumable: finished runs are skipped):

```
python -m fltheft.sweep configs/exp1_main.yaml --workers 3
python -m fltheft.report results/exp1_main
```

To run all experiments in sequence, use `bash scripts/run_all.sh`. On one RTX 5060 GPU, with three runs sharing it, the full study took about three days (about 210 run-hours).

To rebuild every results table (LaTeX) and figure (PDF) of the paper from `results/`:

```
python scripts/paper_artifacts.py      # writes paper_outputs/tables and paper_outputs/figures
```

Runs are deterministic given their seeds on the same hardware and software. Other GPUs or library versions can change the last digits.

## 5. Contents of `results/`

Each run produces `results/<experiment>/<run>.json` with:
- the full configuration and the software and hardware environment;
- the client-by-class table and heterogeneity statistics of the partition;
- per-round validation metrics and test checkpoints every ten rounds;
- final test metrics at threshold 0.5 and at the validation-selected threshold, including confusion matrices, per-theft-type detection rates, false alarms per 1,000 normal readings, PPV at low prevalence and calibration;
- per-building metrics;
- the membership-inference AUC;
- communication bytes and timings.

`<run>_preds.npz` holds the per-window test scores used for McNemar's tests. `results/<experiment>/report/` holds the aggregated tables (`summary.csv`, `runs.csv`) and the paired statistical tests.

## 6. Code layout

| Path | Content |
|------|---------|
| `fltheft/data.py` | loading, week-blocked split before windowing, per-client scaling on training hours, windows labelled by their last hour |
| `fltheft/partition.py` | natural (one client per building), IID and Dirichlet label-skew partitions; Jensen–Shannon heterogeneity |
| `fltheft/model.py` | LSTM detector (128 → 64 → 64 → 1; 126,593 parameters) |
| `fltheft/client.py` | local training (with the FedProx proximal term) and malicious clients (label flipping, sign flipping, Gaussian) |
| `fltheft/aggregators.py` | FedAvg, FedAdam (Reddi et al.), trimmed mean (k = ⌊βK⌋ ≥ 1 enforced), median, Krum |
| `fltheft/privacy.py` | DP-FedAvg and the Rényi-DP accountant |
| `fltheft/metrics.py` | all evaluation metrics and the membership-inference attack |
| `fltheft/fl.py`, `fltheft/run.py` | simulation loop, centralised baseline, final evaluation |
| `fltheft/voting.py` | FedDP-style voting classifier (E7) |
| `fltheft/sweep.py`, `fltheft/report.py` | experiment grids, aggregated tables and paired tests |
| `scripts/paper_artifacts.py` | all tables and figures of the paper |

## 7. Licence and citation

The code is released under the MIT licence (see `LICENSE`). The result files are released under CC BY 4.0. If you use this work, please cite the paper (see `CITATION.cff`), this archive (doi:10.5281/zenodo.25302647) and the TDD2022 dataset.
