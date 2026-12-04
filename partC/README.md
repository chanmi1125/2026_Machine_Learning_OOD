# Part C: Experiments and Evaluation

Team OOD, Website Fingerprinting course project.

Part C takes Part A's features and Part B's final models and runs the experiments
that go beyond the single result table: threshold curves, realistic base rates,
unseen subpages, error breakdown, and sensitivity to training size, unmonitored
training size and the number of monitored sites. All experiments use Part A's
top-50 features, Part B's final hyperparameters and the same metric definitions,
so the numbers are comparable across Parts A, B and C.

Open `outputs/index.html` in a browser for an overview of every experiment
(in Korean). Each experiment folder has its own `report.html`.

## Folder layout

```
partC/
  README.md
  src/
    make_features.py        raw pkl -> features_k40_tNone.npz (Part A preprocessing and features)
    common.py               paths, data loading, metrics, CSV / JSON writers (shared)
    01_reproduce.py         reproduce Part B results, baselines, timing
    02_curves.py            open-world ROC / PR curves, fixed-FPR comparison, top-k
    03_base_rate.py         precision at realistic monitored shares
    04_unseen_subpage.py    test on subpages never seen in training
    05_error_analysis.py    error types, per-site results, trace properties
    06_learning_curve.py    training visits per site
    07_unmon_training.py    number of unmonitored training traces, class_weight
    08_num_sites.py         number of monitored sites
    09_compute_cost.py      fit / predict time (all cores vs one core), latency, model size, scaling
    make_report.py          builds report.html per experiment and outputs/index.html
  RESULTS.md                analysis of the project results, with all figures
  RESULTS_ko.md             Korean version of RESULTS.md (same content)
  notebooks/
    visualization.ipynb     presentation figures (PNG) from all outputs, no training
  figures/                  fig01 ... fig12 PNG, written by notebooks/visualization.ipynb
  outputs/
    index.html
    01_reproduce/ ... 08_num_sites/    CSV tables, result.json, report.html
```

## Input

| File | From | In Git |
|---|---|---|
| `mon_standard.pkl`, `unmon_standard10.pkl` | course dataset | no |
| `partA_final/outputs/features/features_k40_tNone.npz` | written by `make_features.py` | no |
| `partA_final/outputs/preprocessed/meta.csv` | Part A | yes |
| `partB/final_config.json` | Part B (feature order, hyperparameters) | yes |
| `partB/final_test/predictions.npz` | Part B handoff (`partB_final_for_partC_v2.zip`) | no |
| `partB/final_test/models/*.joblib` (6 files) | Part B handoff | no |

`make_features.py` rebuilds the feature file from the two raw pkl files with Part A's
preprocessing (`SKIP_K=40`) and Part A's split. It ends with a self-check against
`meta.csv` and Part B's test rows and must print `ALL CHECKS PASSED`.

## How to run

From the repository root, Python 3.14 (commands for Windows PowerShell):

```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.5.5 scipy==1.18.1 scikit-learn==1.9.1 joblib==1.6.0

.\.venv\Scripts\python.exe partC\src\make_features.py --data <folder with the two pkl files>

.\.venv\Scripts\python.exe partC\src\01_reproduce.py
.\.venv\Scripts\python.exe partC\src\02_curves.py
.\.venv\Scripts\python.exe partC\src\03_base_rate.py
.\.venv\Scripts\python.exe partC\src\04_unseen_subpage.py
.\.venv\Scripts\python.exe partC\src\05_error_analysis.py
.\.venv\Scripts\python.exe partC\src\06_learning_curve.py
.\.venv\Scripts\python.exe partC\src\07_unmon_training.py
.\.venv\Scripts\python.exe partC\src\08_num_sites.py
.\.venv\Scripts\python.exe partC\src\make_report.py
.\.venv\Scripts\python.exe partC\src\09_compute_cost.py
```

03 reads the output of 02, and `make_report.py` reads all outputs. The other scripts
are independent. Each script writes its CSV tables and a `result.json` (settings,
tables, elapsed time) into its own folder under `outputs/`.

Measured on Windows 11, AMD Ryzen 7 5700X3D (16 logical CPUs), 32 GB RAM, no GPU:
about 32 minutes for the eight experiments in total (01: 4 min, 02: 0.6 min,
04: 9 min, 06: 5 min, 07: 8 min, 08: 5 min, 03 and 05: under 1 s).
The exact environment is saved in `outputs/01_reproduce/environment.json`.

## Setup

- Data: 19,000 monitored traces (95 sites x 10 subpages x 20 visits) and 10,000
  unmonitored traces. Official split: train 23,200 / test 5,800 (closed world uses
  the monitored part, 15,200 / 3,800).
- Scenarios: closed world (95 classes) and open-world multi-class (96 classes,
  unmonitored = -1). No separate binary classifier is trained, following the course
  notice on the early-packet pattern.
- Features: Part A's top 50 (first 40 packets removed). Models and hyperparameters:
  Part B's `final_config.json`, seed 42.
- Metrics (same as Parts A and B): accuracy, macro-F1; in the open world
  TPR = monitored traces assigned to their exact site, FPR = unmonitored traces
  assigned to any site, precision = site predictions that name the exact site.
  Part C adds the detection rate (monitored traces assigned to any site) and a
  detection-based precision. Tables state which precision is used.
- Confidence score for the curves (02), taken from the 96-class model itself.
  Score > 0 equals the model's own decision.
  - Random Forest: highest site probability minus unmonitored probability
  - SVM: highest site decision value minus unmonitored decision value
  - k-NN (k=1): distance to the nearest unmonitored training trace minus distance
    to the nearest monitored training trace
- Experiments 01, 02, 03 and 05 use Part B's saved models and predictions.
  Experiments 04, 06, 07 and 08 retrain with Part B's hyperparameters on new splits.

## Outputs

| Folder | Main files | Content |
|---|---|---|
| `01_reproduce` | `results.csv`, `timing.csv`, `environment.json` | Part B saved models vs retrained, baselines, fit / predict time (5 repeats) |
| `02_curves` | `curve_points.csv`, `summary.csv`, `fixed_fpr.csv`, `topk.csv`, `trace_table_*.csv` | ROC / PR points, AUC, models at the same FPR, top-k accuracy, per-trace table |
| `03_base_rate` | `base_rate.csv` | precision and alarms per 10,000 visits for monitored shares from 65.5% to 0.01% |
| `04_unseen_subpage` | `folds.csv`, `summary.csv`, `per_site.csv` | 5-fold with 2 subpages per site held out, and a regular 5-fold control |
| `05_error_analysis` | `error_types.csv`, `per_site.csv`, `confused_pairs.csv`, `by_property.csv`, `agreement.csv` | where the errors are |
| `06_learning_curve` | `runs.csv`, `summary.csv` | 1, 2, 4, 8, 16 training visits per subpage (3 draws) |
| `07_unmon_training` | `runs.csv`, `summary.csv` | 0 to 8,000 unmonitored training traces (3 draws), `class_weight='balanced'` |
| `08_num_sites` | `runs.csv`, `summary.csv` | 10, 25, 50, 75, 95 monitored sites (5 draws) |
| `09_compute_cost` | `inference.csv`, `training.csv`, `scaling.csv`, `environment.json` | cost on Apple M5: all cores vs one core, single-trace latency, model complexity, 1/8 to full training size |

`09_compute_cost` takes about 10 minutes on an Apple M5. `notebooks/visualization.ipynb` reads
all outputs and writes `partC/figures/` (run all cells, a few seconds); [RESULTS.md](RESULTS.md) explains every figure.

Every folder also has `result.json` and `report.html`.

## Results

Official test set unless stated otherwise. These are results on the previously
inspected official benchmark (see Part B's note on test exposure).

### Reproduction and baselines (01)

Part B's six saved models give exactly Part B's predictions on this machine
(0 different rows).

| Model | Closed acc | Open TPR | Open FPR | Predict (ms / trace) |
|---|---|---|---|---|
| k-NN | 86.37% | 84.61% | 35.10% | 0.08 to 0.11 |
| Random Forest | 87.76% | 76.05% | 3.05% | 0.03 |
| SVM (RBF) | 85.68% | 80.71% | 14.35% | 1.4 to 2.3 |

Baselines: random guess 1.05% (closed); predicting everything as unmonitored gives
34.48% open-world accuracy.

### Curves and comparison at the same FPR (02)

| Model | Detection ROC AUC | TPR at FPR 1% | TPR at FPR 10% |
|---|---|---|---|
| Random Forest | 0.966 | 64.9% | 83.3% |
| k-NN | 0.937 | 45.0% | 76.4% |
| SVM | 0.910 | 13.8% | 76.0% |

- TPR is exact-site TPR. AUC is computed for detection (monitored vs unmonitored),
  because the exact-site curve does not reach (1, 1).
- At the same FPR, RF is ahead of the other two everywhere. Part B's table compares
  the models at three different FPRs, which hides this.
- Top-3 accuracy in the open world: RF 91.6%, SVM 89.3%.

### Precision at realistic base rates (03)

Exact-site precision of each model's own decision when monitored visits are rarer
than in the test set (65.5%).

| Monitored share | k-NN | Random Forest | SVM |
|---|---|---|---|
| 65.5% (test set) | 74.1% | 92.7% | 83.8% |
| 10% | 20.6% | 70.5% | 37.0% |
| 1% | 2.4% | 19.9% | 5.3% |

FPR decides usefulness in practice: at a 1% monitored share, four of five RF alarms
are wrong, and almost all k-NN alarms are.

### Unseen subpages (04)

5-fold, mean ± standard deviation over folds.

| Model | Closed acc, seen subpages | Closed acc, unseen subpages | Open TPR, seen | Open TPR, unseen |
|---|---|---|---|---|
| k-NN | 86.1 ± 0.3% | 55.2 ± 6.8% | 84.1% | 52.1% |
| Random Forest | 88.1 ± 0.2% | 56.6 ± 6.7% | 76.0% | 43.4% |
| SVM | 85.4 ± 0.2% | 57.1 ± 7.0% | 80.3% | 49.7% |

- The official test measures revisits of pages seen in training. On pages never
  seen, accuracy drops by about 30 percentage points for every model.
- FPR hardly changes (RF 2.4% to 2.3%): the models do not raise more false alarms,
  they fail to recognise the site.

### Error breakdown (05)

Open world, share of monitored test traces (false alarms: share of unmonitored).

| Model | Confused with another site | Missed as unmonitored | False alarms |
|---|---|---|---|
| k-NN | 11.1% | 4.3% | 35.1% |
| Random Forest | 4.4% | 19.6% | 3.0% |
| SVM | 8.1% | 11.2% | 14.3% |

RF's lower TPR comes from sending uncertain traces to the unmonitored class, not
from mixing up sites. k-NN with k=1 almost never rejects.

### Learning curve (06)

Closed-world test accuracy by training traces per site.

| Traces per site | 10 | 20 | 40 | 80 | 160 (full) |
|---|---|---|---|---|---|
| k-NN | 65.1% | 72.6% | 78.6% | 83.1% | 86.4% |
| Random Forest | 67.0% | 74.6% | 81.0% | 84.7% | 88.1% |
| SVM | 59.4% | 68.9% | 76.4% | 81.5% | 85.7% |

Training accuracy stays at 99.3 to 100% at every size, and test accuracy still rises
by 3 to 4 points from 80 to 160, so the models are limited by data (variance),
not by model capacity.

### Unmonitored training size (07)

Random Forest, open world.

| Unmonitored training traces | 0 | 1,000 | 2,000 | 4,000 | 8,000 (official) |
|---|---|---|---|---|---|
| TPR | 87.7% | 87.3% | 85.8% | 82.2% | 75.9% |
| FPR | 100% | 46.0% | 21.6% | 8.8% | 2.5% |

The amount of unmonitored training data works like a threshold: more of it lowers
FPR and TPR together. With `class_weight='balanced'` RF moves to TPR 88.3% /
FPR 87.9% and SVM to TPR 82.2% / FPR 21.2%.

### Number of monitored sites (08)

| Sites | 10 | 25 | 50 | 75 | 95 |
|---|---|---|---|---|---|
| Closed acc, Random Forest | 94.3% | 91.5% | 90.3% | 88.7% | 88.1% |
| Open FPR, Random Forest | 0.1% | 0.6% | 1.5% | 2.1% | 2.7% |
| Open FPR, SVM | 2.1% | 5.4% | 9.1% | 12.2% | 14.4% |
| Open FPR, k-NN | 6.1% | 14.1% | 23.4% | 30.1% | 35.1% |

Closed-world accuracy falls as sites are added (k-NN 94.5% to 86.4%, SVM 94.8% to
85.7%). The full tables are in `outputs/08_num_sites/summary.csv`.

## Caveats

- 02, 03: thresholds are read off the test curve to illustrate the trade-off. They
  are not tuned settings.
- 02: the SVM decision value is a coarse confidence score (23 of 5,800 rows differ
  from Part B's prediction at threshold 0), so the SVM curve at low FPR reflects the
  score as much as the model.
- 04: the fold standard deviation on unseen subpages is about 7 points. Differences
  of 1 to 2 points between models are not meaningful. The top-50 features were
  selected using all subpages, a mild selection bias.
- 08: unmonitored training stays at 8,000 traces, so the unmonitored share is larger
  when there are fewer sites. The open-world FPR trend mixes both effects.
- The first 40 packets are removed, but collection differences between monitored and
  unmonitored traces may remain, so open-world numbers can be optimistic.

## Reproducibility notes

- All randomness uses seed 42. Library versions match Part B's `run.json`.
- k-NN and SVM retrained on this machine reproduce Part B's predictions exactly.
  Random Forest does not: with the same versions and seed, 109 of 3,800 (closed) and
  164 of 5,800 (open) predictions differ after retraining, while Part B's saved
  models loaded here give 0 differences. The difference arises at training time
  (macOS ARM64 vs Windows x64).
- Random Forest also shifts with the order of training rows: the same 8,000
  unmonitored traces give open TPR 75.9% / FPR 2.5% in 07 and 76.2% / 2.7% in 08.
  Differences of about 0.5 points in RF results should not be interpreted.
- `features_k40_tNone.npz` rebuilt by `make_features.py` is not byte-identical to
  Part A's original file (different SHA-256), so `partB/src/train_final.py` rejects
  it. The values are verified by reproducing Part B's predictions instead.
