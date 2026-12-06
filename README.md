# Website Fingerprinting on Tor: k-NN, Random Forest and SVM

Team OOD, 2026 Machine Learning course project.

Website fingerprinting (WF) infers which website a Tor user visits from encrypted
traffic alone. Tor hides content and destination and sends fixed 512-byte cells, but
the direction and timing of packets still form a pattern for each site. We build a
leakage-controlled feature set from these signals, train and tune three classifiers
(k-NN, Random Forest, RBF SVM), and evaluate them in a closed world (95 monitored
sites) and an open world (95 sites plus unmonitored traffic, 96 classes).

## Team

| Part | Members | Role |
|---|---|---|
| A. Data and features | Jaeeun Baek, Heeseo Yoon | preprocessing, leakage analysis, feature extraction and selection |
| B. Models | Chanmi Park, Dayeon Heo | model implementation, tuning, final models |
| C. Experiments | Soyi Lee, Jimin Shin | evaluation, robustness experiments, compute cost, figures |

## Repository layout

```
.
├── README.md               this file: overview, setup, full run order
├── requirements.txt        pinned library versions
├── partA_final/            Part A: raw traces -> 758-column feature matrix + shared split
├── partB/                  Part B: three models, tuning, final models (top-50 features)
└── partC/                  Part C: experiments, analysis (RESULTS.md) and figures
```

Each part has its own README with details:
[Part A](partA_final/README.md) · [Part B](partB/README.md) ·
[Part C](partC/README.md) · [Results and analysis](partC/RESULTS.md)

How the parts connect:

```
mon_standard.pkl, unmon_standard10.pkl
        │  Part A preprocessing + features (first 40 packets removed)
        ▼
partA_final/outputs/features/features_k40_tNone.npz
   29,000 traces x 758 features, labels, top-50 column list, official train/test split
        │  Part B final models (partB/final_config.json)
        ▼
partB/final_test/   models/*.joblib (6), predictions.npz, results.csv
        │  Part C experiments
        ▼
partC/outputs/, partC/figures/, partC/RESULTS.md
```

## Data

The course dataset is not in this repository (`*.pkl` is git-ignored).

| File | Content |
|---|---|
| `mon_standard.pkl` | 19,000 monitored traces: 95 sites x 10 subpages x 20 visits |
| `unmon_standard10.pkl` | 10,000 unmonitored traces |

**95 sites, not 100.** One course notice describes the open world as 100 monitored
sites (101 classes). The provided dataset, the first data notice and our preprocessing
all give 95 monitored sites (950 subpage URLs, 10 per site), so every result in this
repository uses 95 sites: 95 classes in the closed world and 96 in the open world. We
treat the 100/101 figure as an error in that notice.

Put both files in a folder `data/` at the repository root (or pass the folder with
`--data`). Use the 10,000-trace unmonitored file; the 3,000-trace version does not
match the official split.

Generated files that are also not in Git (`*.npz`, `*.joblib`, `*.zip`):
the feature matrix, Part B's six fitted models and their test predictions. The steps
below rebuild all of them from the two pkl files.

## Setup

Python 3.13 or 3.14.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
```

`partB/src/train_final.py` checks the scikit-learn version and the SHA-256 of the
feature file, and stops if either differs from `partB/final_config.json`
(`--skip-hash` turns off the feature-file check, see step 2).

## Reproduce everything

Run from the repository root. Times are for a laptop-class CPU. The commands are
written for bash; on Windows use Git Bash, or in PowerShell write each multi-line
command on one line without the trailing `\`.

**1. Features (about 2 minutes).** Rebuilds Part A's feature file from the raw data
with Part A's preprocessing, feature code and split. It must end with
`ALL CHECKS PASSED`.

```bash
python partC/src/make_features.py --data data
# writes partA_final/outputs/features/features_k40_tNone.npz
```

**2. Part B final models.** Part C reads the six fitted models and their test
predictions from `partB/final_test/` (the folder already holds the committed
`results.csv`, `run.json` and manifests).

Default: the team's original fitted models. Download the
[team Drive](https://drive.google.com/drive/folders/1N8QRp40IgKeQtlDlFo00O9lnKunDKSSb)
folder and copy `predictions.npz` and `models/` from it into `partB/final_test/`.
These models give the reported numbers exactly on any platform.

Optional: retrain the models (about 1 minute). This trains the six frozen
configurations (3 models x 2 scenarios) on the official split and evaluates them on
the test set.

```bash
python partB/src/train_final.py \
  --npz partA_final/outputs/features/features_k40_tNone.npz \
  --config partB/final_config.json \
  --out partB/reproduced_test \
  --skip-hash
```

`train_final.py` compares the SHA-256 of the feature file with
`partB/final_config.json`. The file rebuilt in step 1 holds the same values but is
not byte-identical to Part A's original, so without `--skip-hash` the script stops
with `Feature archive differs from the approved CV input`. With the option it prints
a warning, continues, and records the hash of the file it used in `run.json`. Leave
the option out when using Part A's original file. `--out` must be a folder that does
not exist yet (delete `partB/reproduced_test` before running again).

To run Part C on the retrained models instead of the team's, copy them over:

```bash
cp partB/reproduced_test/predictions.npz partB/final_test/
cp -r partB/reproduced_test/models partB/final_test/
```

On x86-64 the retrained Random Forest differs slightly from the reported one, so its
Part C numbers will not match `partC/RESULTS.md` exactly (see the note on Random
Forest below).

**3. Part C experiments (about 40 minutes in total; `09_compute_cost.py` alone takes
about 12).**

```bash
python partC/src/01_reproduce.py       # saved models vs retrained, baselines, timing
python partC/src/02_curves.py          # ROC / PR curves, comparison at fixed FPR
python partC/src/03_base_rate.py       # precision at realistic base rates (needs 02)
python partC/src/04_unseen_subpage.py  # subpages never seen in training
python partC/src/05_error_analysis.py  # error types, per-site results
python partC/src/06_learning_curve.py  # training size per site
python partC/src/07_unmon_training.py  # amount of unmonitored training data
python partC/src/08_num_sites.py       # number of monitored sites
python partC/src/make_report.py        # report.html per experiment + outputs/index.html
python partC/src/09_compute_cost.py    # fit / predict cost, all cores vs one core
```

`09_compute_cost.py` overwrites `partC/outputs/09_compute_cost/` with timings from
the machine it runs on. The committed values, RESULTS §8 and fig06-08 were measured
on the Apple M5 MacBook, so timings and those figures differ on other machines.

Figures: open `partC/notebooks/visualization.ipynb` and run all cells (a few seconds);
it writes the 13 figures `fig01 ... fig12` (including `fig02b`) to `partC/figures/`.

**Optional: the development notebooks.** Part A's analysis notebooks
(`partA_final/notebooks/01-03`, leakage ablation, feature importance, top-N selection)
and Part B's earlier tuning notebooks (`partB/notebooks/01-03`) document how the final
choices were made. They were run on Google Colab (Python 3.13, scikit-learn 1.6.1);
see the part READMEs for their own run instructions. They are not needed to reproduce
the final results.

## Setup of the experiments

- **Leakage control.** 99.98% of monitored traces share the same first 14 packet
  directions, which almost no unmonitored trace has (TA notice). The difference
  persists up to about packet 35, so all features are computed after removing the
  first 40 packets.
- **Features.** 758 columns from Part A: 58 statistics and three sequences (direction 500, burst 100, cumulative 100). Part A's official set has 258 columns (758 minus the raw direction sequence, which lowered open-world TPR). All final models use Part A's top-50 columns, ranked by RF importance; all 50 lie within the 258, and the top-50 vs 258 comparison is in Part B. Column order is stored in partB/final_config.json; k-NN and SVM standardise them inside the model.
- **Split.** 80:20, stratified by site and subpage, seed 42: 23,200 train / 5,800 test
  (closed world: the monitored 15,200 / 3,800). Every part uses this split.
- **Scenarios.** Closed world: 95 classes. Open world: 96 classes (unmonitored = -1).
  Following the course notice, the open world is evaluated as multi-class only.
- **Model selection.** Hyperparameters were chosen by 3-fold CV on the training set
  only (`partB/final_cv/`).
- **Metrics.** Accuracy and macro-F1. Open world also: TPR = monitored test traces
  assigned to their exact site; FPR = unmonitored test traces assigned to any site;
  precision = site predictions that name the exact site.

## Compute resources

No GPU was used in any experiment.

| Experiment | Machine | CPU | RAM |
|---|---|---|---|
| Part A: preprocessing, feature extraction and selection | Google Colab (T4 runtime, GPU unused) | Intel Xeon 2.00 GHz, 2 vCPU | 12 GB |
| Part B: tuning (CV) and final models | Apple MacBook (M5) | Apple M5, 10 cores | 24 GB |
| Part C: compute cost (RESULTS §8, `09_compute_cost.py`) | Apple MacBook (M5) | Apple M5, 10 cores | 24 GB |
| Part C: experiments 01-08, incl. robustness (RESULTS §9) | Windows 11 desktop | AMD Ryzen 7 5700X3D, 16 threads | 32 GB |
| Reproducibility check, step 1 | Google Colab | Intel Xeon, 2 vCPU | 12 GB |
| Reproducibility check, steps 2-3 | Linux cloud container | Intel Xeon 2.10 GHz, 2 vCPU | 8 GB |

Data size: 29,000 traces (19,000 monitored + 10,000 unmonitored), 758 features per
trace (20 MB compressed); the final models use 50 of them.

## Results

Official test set, final models (`partB/final_test/results.csv`).

| Model | Closed accuracy | Open accuracy | Open TPR | Open FPR | Open precision |
|---|---|---|---|---|---|
| k-NN (k=1, Manhattan) | 86.37% | 77.81% | 84.61% | 35.10% | 74.11% |
| Random Forest (200 trees) | **87.76%** | **83.26%** | 76.05% | **3.05%** | **92.72%** |
| RBF SVM | 85.68% | 82.41% | **80.71%** | 14.35% | 83.75% |

- Random Forest has the best closed-world accuracy and by far the fewest false alarms.
  The open-world accuracy difference between RF and SVM is not statistically
  significant; RF trades a lower TPR for a much lower FPR
  ([paired tests](partB/final_statistics/README.md)).
- The test split was inspected during development (Part B notebooks), so the test
  scores are results on a previously inspected benchmark, not a fully independent
  evaluation. The final settings themselves were selected by training-only CV.

The full analysis (curves, base rates, unseen subpages, learning curves, compute cost)
is in [partC/RESULTS.md](partC/RESULTS.md).

## Reproducibility check

Checked on 2026-12-05 from a fresh copy of the repository, following this README.

| Step | Environment | Result |
|---|---|---|
| 1. `make_features.py` from the raw pkl files | Google Colab, Linux x86-64, Python 3.13.18, numpy 2.4.6, scikit-learn 1.6.1 | `ALL CHECKS PASSED` (10/10 with `partB/final_test/predictions.npz` in place; on a fresh clone the three Part B checks are skipped and 7 are shown). Feature matrix, labels, split and top-50 columns are identical to Part A's file. Took about 2 minutes |
| 2. `train_final.py` | Linux x86-64, Python 3.13.18, fresh venv from `requirements.txt` | k-NN and SVM: predictions identical to the reported models (0 of 3,800 / 5,800 rows differ). Random Forest: see note. Took about 1 minute |
| 3. Loading the team's six saved models | same as step 2 | predictions identical to `partB/final_test/predictions.npz` for all six models (0 rows differ); reported numbers reproduced exactly |

Part C ran `01_reproduce.py` on Windows 11 (x86-64, Python 3.14.5) with the same result
for the saved models (`partC/outputs/01_reproduce/`).

Checked again on 2026-12-06 on Windows 11 (x86-64, AMD Ryzen 7 5700X3D, Python 3.14.5,
fresh venv from `requirements.txt`), following steps 1-3 of this README from a fresh
clone:

| Step | Result |
|---|---|
| 1. `make_features.py` | `ALL CHECKS PASSED`. Took 45 seconds |
| 2. `train_final.py --skip-hash` | k-NN and SVM: 0 rows differ from the reported models. Random Forest: 109 of 3,800 (closed) and 164 of 5,800 (open) rows differ, as in the note below. Took about 1 minute |
| 3. Part C `01`-`09` and `make_report.py` with the team's saved models | all ten scripts finished without error; every metric in `partC/outputs/01`-`08` is identical to the committed files, only the timing columns differ. Took 40 minutes |
| Figures notebook | all cells ran, 13 figures written. Took 12 seconds |

**Note on Random Forest.** k-NN and SVM give identical predictions on every machine
we tried. Random Forest, retrained with the same versions and seed, gives slightly
different trees on different CPU architectures: the reported models were trained on
an Apple Silicon Mac, while retraining on x86-64 machines (Linux and Windows) gives
closed accuracy 88.05% and open accuracy 83.47% (TPR 76.18%, FPR 2.70%), about
0.2-0.3 percentage points higher. Both x86-64 machines agree with each other exactly.
To reproduce the reported numbers exactly, use the team's saved models (step 2,
default option); loading them gives the reported predictions on any platform.
