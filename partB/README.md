# Part B: Models, Tuning and Feature Set Comparison

## Final Part B models

All six final models use the 50 columns in Part A's `selected_idx`, in the
stored order. The final fit uses every official training row for each scenario
(15,200 monitored rows in closed world and 23,200 rows in open world).
Evaluation uses Part A's official test rows in their original order (3,800 and
5,800 rows respectively). Use `final_config.json` and `final_test/results.csv`
for final results. The [report notes](REPORT_NOTES.md) summarize the evaluation
for the presentation.

### Legacy results and test exposure

`notebooks/01_models.ipynb` (starting settings),
`notebooks/02_tuning.ipynb` (earlier tuning), and
`notebooks/03_feature_comparison.ipynb` (exploratory comparison) are historical.
The corresponding files in `outputs/`, including `best_params.json` and
`03_feature_comparison.csv`, preserve those results. For example, earlier
settings used closed RF `max_features=0.3`, open k-NN `k=3`, and open SVM
`C=1000`.

During development, notebook 03 compared four feature sets per model on the
official test split, notebook 02 printed test scores after tuning, and Part A
compared its top-50 list to all columns on the same test split. The final
decision was made separately using the matched training-only CV below. It
supported the same direction, with 50 columns improving the primary score
by 1.50–14.90 percentage points. The final test scores are results on the
previously inspected official benchmark.

| Model | Closed world | Open-world multi-class |
|---|---|---|
| k-NN | k=1, Manhattan, uniform weights | k=1, Manhattan, uniform weights |
| Random Forest | 200 trees, max_features=sqrt, min_samples_leaf=1 | 200 trees, max_features=0.1, min_samples_leaf=1 |
| RBF SVM | C=100, gamma=scale | C=100, gamma=0.1 |

### Why 50 features

On matched training-only 3-fold CV, all three classifiers improved closed-world
accuracy and open-world macro-F1 with 50 features. The accuracy gains for
k-NN, RF and SVM were 6.33, 1.50 and 9.43 percentage points respectively. The
macro-F1 gains were 5.88, 12.29 and 14.90 points. A common feature input also
makes model differences easier to interpret. Open-world false positive rates
increased by 2.27, 1.84 and 7.73 points respectively. Part A ranked features
using RF importance, which can favor RF. This CV compares the two fixed lists
supplied by Part A. Since the 50-column list was selected earlier within the
official training data, some CV validation rows may have contributed to the
list. The final parameters were frozen before test evaluation.

### Measured compute cost

The table uses the median of three recorded CV fold times for fit, prediction
and scoring together, in seconds. Each row compares the same folds and the
same parameters, using the approved 50-column model's parameters for both
widths. The CV run used eight concurrent workers and one estimator job per
worker where supported. These are observed batch timings, which can vary with
parallel scheduling and hardware. The 50-column runs were faster in all six
comparisons. The final test run measured fit and prediction separately on the
full split for 50 columns in `final_test/results.csv`.

| Scenario | Model | 50 columns (s) | 258 columns (s) |
|---|---|---:|---:|
| Closed | k-NN | 0.22 | 1.62 |
| Closed | RF | 13.01 | 18.77 |
| Closed | SVM | 2.08 | 9.88 |
| Open | k-NN | 0.22 | 1.63 |
| Open | RF | 9.37 | 28.65 |
| Open | SVM | 3.30 | 57.49 |

### Reproduce from the repository root

Use Python 3.14 and the original Part A feature archive
`partA_final/outputs/features/features_k40_tNone.npz`. The original archive is
distributed separately. `final_config.json` pins its SHA-256, column order and
model parameters. Use fresh output paths for each execution.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.5 scipy==1.18.1 scikit-learn==1.9.1 joblib==1.6.0

# Optional paired CV reproduction. The approved final settings are already saved.
python partB/src/cv_compare.py \
  --npz partA_final/outputs/features/features_k40_tNone.npz \
  --out partB/reproduced_cv --jobs 8

python partB/src/train_final.py \
  --npz partA_final/outputs/features/features_k40_tNone.npz \
  --config partB/final_config.json --out partB/reproduced_test

python partB/src/export_final.py \
  --config partB/final_config.json --results partB/reproduced_test \
  --archive partB/partB_final_for_partC.zip
```

### Part C handoff

The local ZIP contains six `models/*.joblib` estimators, `final_config.json`
with feature order and parameters, `predictions.npz`, `results.csv`,
`run.json` and `manifest.json` with file checksums. Prefer the bundled
predictions for confusion matrices. For each prefix `closed` or `open`, the NPZ
holds `<prefix>_row_id`, `<prefix>_y_true` and one prediction array per model
(`kNN`, `RandomForest`, `SVM`) in the same row order.
For inference, pass the original 50 columns in the configuration order.
The k-NN and SVM pipelines apply their saved scalers internally. Load the
provided estimators with the recorded scikit-learn version.

## Baseline experiments

Team OOD, Website Fingerprinting course project.

Part B trains and tunes three classifiers (k-NN, Random Forest, SVM) on the feature
matrix produced by Part A, and compares feature sets across models. All experiments use
Part A's shared train/test split so that Parts A, B and C report comparable numbers.

## Folder layout

```
partB/
  README.md
  src/
    wf_models.py                   data loading, feature sets, models, metrics (shared)
  notebooks/
    01_models.ipynb                model implementation, test results with starting params
    02_tuning.ipynb                grid search, best params, tuning curves, RF tree curve
    03_feature_comparison.ipynb    3 models x 4 feature sets x 2 scenarios
  outputs/                         created by the notebooks
```

## Input

`features_k40_tNone.npz` from Part A (`partA_final/outputs/features/`). It holds the
feature matrix (29,000 traces x 758 features, first 40 packets removed), labels, the
feature groups, Part A's top-50 selection (`selected_idx`) and the shared split
(`train_idx` 23,200 / `test_idx` 5,800, stratified by site and subpage, seed 42).
No raw pkl file is needed.

## How to run

Colab: copy this folder to `MyDrive/2602_ML_OOD/partB` (Part A is expected at
`MyDrive/2602_ML_OOD/partA_final`), then run the notebooks in order: 01, 02, 03.
03 reads `outputs/best_params.json` written by 02.

Local:

```bash
pip install numpy pandas scikit-learn matplotlib nbconvert ipykernel
cd notebooks
export WF_NPZ=/path/to/features_k40_tNone.npz
jupyter nbconvert --to notebook --execute --inplace 01_models.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_tuning.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_feature_comparison.ipynb
```

| Variable | Meaning | Colab default |
|---|---|---|
| `WF_NPZ` | Part A feature file | `.../2602_ML_OOD/partA_final/outputs/features/features_k40_tNone.npz` |
| `WF_B_DIR` | this folder | `.../2602_ML_OOD/partB` |
| `WF_B_OUT` | output folder | `$WF_B_DIR/outputs` |

## Setup

- Scenarios: closed world (monitored only, 95 classes) and open-world multi-class
  (95 sites + unmonitored as -1, 96 classes). Open-world binary is not run, following the
  course notice on the shared early-packet pattern.
- Models and inputs:

| Model | Features | Preprocessing | Why |
|---|---|---|---|
| k-NN | top 50 (`selected`) | standardised | distance-based; many weak features blur distances |
| Random Forest | official 258 (`combined`, no dir_seq) | none | picks useful features itself |
| SVM (RBF) | top 50 (`selected`) | standardised | kernel distance, same reason as k-NN |

- Metrics (same as Part A): accuracy, macro-F1; open world also TPR (monitored traces
  assigned to their exact site), FPR (unmonitored traces assigned to any site), precision.
- Tuning: 3-fold stratified CV on a 6,000-trace stratified subsample of the training set,
  then refit on the full training set. Test data is never used for tuning.

## Outputs

| File | Notebook | Content |
|---|---|---|
| `01_model_results.csv`, `01_model_accuracy.png` | 01 | test results with starting params |
| `01_predictions.npz` | 01 | test labels and predictions per scenario and model (for Part C) |
| `best_params.json` | 02 | best params per scenario and model, read by 03 |
| `02_tuning_results.csv` | 02 | CV and test results with best params |
| `02_cv_<scenario>_<model>.csv` | 02 | full grid search tables |
| `02_tuning_curves.png`, `02_rf_trees_curve.*` | 02 | parameter choice evidence |
| `03_feature_comparison.csv`, `03_feature_comparison.png` | 03 | model x feature set results |

## Results

Test set (5,800 traces; closed world uses its 3,800 monitored traces). Best params from 02.

### Tuned models (02)

| Model | Features | Closed acc | Open acc | Open TPR | Open FPR | Open precision | Best params (closed / open) |
|---|---|---|---|---|---|---|---|
| k-NN | selected 50 | 0.864 | 0.784 | 0.846 | 33.5% | 0.747 | k=1 manhattan / k=3 manhattan, distance |
| Random Forest | combined 258 | **0.876** | 0.794 | 0.696 | **2.0%** | **0.942** | max_features 0.3 / sqrt, 200 trees |
| SVM (RBF) | selected 50 | 0.857 | **0.832** | 0.810 | 12.6% | 0.844 | C=100 / C=1000, gamma=scale |

- Random forest has the best closed-world accuracy and by far the lowest FPR: it rarely
  calls an unmonitored trace a monitored site. k-NN has the highest TPR but labels a third
  of unmonitored traces as some site, because its single nearest neighbour is often a
  monitored trace.
- RF accuracy keeps rising up to 200 trees and gains only 0.3 pp from 200 to 300
  (`02_rf_trees_curve.png`), so 200 trees were used.
- RF `max_features` peaks at 0.3 and drops at 0.5; SVM is flat for C ≥ 10 with
  gamma = 0.1 or scale (`02_tuning_curves.png`).

### Feature set comparison (03, accuracy)

| Scenario | Model | statistical (58) | sequence (200) | combined (258) | selected (50) |
|---|---|---|---|---|---|
| closed | k-NN | 0.773 | 0.691 | 0.823 | **0.864** |
| closed | Random Forest | 0.845 | 0.816 | 0.876 | **0.878** |
| closed | SVM | 0.800 | 0.657 | 0.806 | **0.857** |
| open | k-NN | 0.698 | 0.639 | 0.752 | **0.784** |
| open | Random Forest | 0.778 | 0.721 | 0.794 | **0.834** |
| open | SVM | 0.781 | 0.626 | 0.765 | **0.832** |

- Part A's top-50 set is the best set for all three models in both scenarios. The gain is
  largest for k-NN and SVM (+4 to +7 pp over combined), which treat every feature equally
  in their distance, so removing weak features helps most.
- Combining statistical and sequence features beats either group alone, except SVM in the
  open world, where 258 standardised features blur the kernel distance.
- With the top-50 set, RF reaches open TPR 0.761 at FPR 2.8% (combined: 0.696 at 2.0%).
- Caveat: the top 50 were ranked with random forest importance on a validation split of
  the training data (Part A), so the set may slightly favour RF; the test set was not used.

## Reproducibility notes

- All randomness uses seed 42; the split comes from Part A's npz.
- Random forest scores can differ in the third decimal across scikit-learn versions.
