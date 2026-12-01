# Part A: Data Preprocessing, Leakage Analysis and Features

Team OOD, Website Fingerprinting course project.

Part A turns the raw Tor traces into a checked, leakage-controlled feature matrix that
Parts B (models) and C (experiments) use directly. It covers data checks and
preprocessing, the leakage analysis requested by the TA notice, feature extraction,
feature selection and importance analysis.

## Folder layout

```
partA_final/
  README.md
  notebooks/
    01_preprocessing_eda.ipynb     raw data checks, preprocessing, EDA, leakage check
    02_leakage_ablation.ipynb      SKIP_K x MAX_TIME ablation
    03_feature_analysis.ipynb      skip sweep, feature sets, groups, importance,
                                   selection, sequence length, final npz
  src/
    wf_features.py                 feature extraction module used by 02 and 03
  tools/
    run_all.sh                     runs 01, 02, 03 in order
  outputs/                         created by the notebooks (not in git)
    preprocessed/                  preprocessed.pkl and figures from 01
    features/                      features_k40_tNone.npz, ablation results from 02
    features/analysis/             CSV tables, figures and results_summary.md from 03
```

## How to run

Data: put `mon_standard.pkl` and `unmon_standard10.pkl` in one folder.

Colab: copy this folder to `MyDrive/2602_ML_OOD/partA_final` and the pkl files to
`MyDrive/2602_ML_OOD/data`, then run the notebooks in order (01, 02, 03). The notebooks
mount Drive and use these default paths.

Local:

```bash
pip install numpy pandas scikit-learn matplotlib nbclient nbformat ipykernel
```

```bash
WF_DATA_DIR=/path/to/pkl WF_PRE_DIR=$PWD/outputs/preprocessed WF_FEAT_DIR=$PWD/outputs/features WF_SRC_DIR=$PWD/src bash tools/run_all.sh
```

| Variable | Meaning | Colab default |
|---|---|---|
| `WF_DATA_DIR` | folder with the pkl files | `.../2602_ML_OOD/data` |
| `WF_PRE_DIR` | output of notebook 01 | `.../partA_final/outputs/preprocessed` |
| `WF_FEAT_DIR` | output of notebooks 02 and 03 | `.../partA_final/outputs/features` |
| `WF_SRC_DIR` | folder of `wf_features.py` | `.../partA_final/src` |
| `WF_N_TREES`, `WF_N_TREES_DIAG` | random forest sizes | 300 and 60 (02 uses 100) |

The full run took 15 minutes on 4 CPUs and about 40 minutes on a standard Colab runtime;
it needs about 5.5 GB of RAM at peak. Use `unmon_standard10_3000.pkl` if memory is short.

## Pipeline

1. **Preprocessing (01).** Every raw trace starts with a `+0.0` value whose direction is
   unknown; it is dropped. Times are made relative to the first packet and directions are
   stored as +1 (outgoing) and -1 (incoming). Short (<100) and truncated (≥9,900) traces
   are flagged, not removed.
2. **Leakage control (01, 02, 03).** 99.98% of monitored traces share one 14-packet
   direction prefix (1 of 10,000 unmonitored traces does). The gap between the groups does
   not stop at packet 14: it stays above 0.10 up to position 35. The ablation and the skip
   sweep show that open-world scores fall much faster than closed-world scores until about
   packet 40 and at the same rate afterwards. All features are therefore computed after
   removing the first 40 packets (`SKIP_K=40`). The collection time limit (unmonitored
   traces end at 55.4 s, 8.71% of monitored traces run longer) has a negligible effect and
   is not applied (`MAX_TIME=None`).
3. **Features (src/wf_features.py).** 58 statistics in 9 groups (volume, ratio, window,
   concentration, trans_time, iat, pps, ordering, burst_stats) and three sequences
   (dir_seq 500, burst_seq 100, cumul 100), 758 columns in total.
4. **Analysis (03).** Feature set comparison, group ablation, group permutation importance,
   top-N selection on validation and sequence length tuning.

## Results

Random forest, 300 trees, 80:20 split stratified by (site, subpage), seed 42, `SKIP_K=40`.
Open world has 96 classes (95 sites plus unmonitored as -1). TPR is the share of monitored
test traces assigned to their exact site; FPR is the share of unmonitored test traces
assigned to any site.

| Feature set | Features | Closed acc | Open acc | Open TPR | Open FPR |
|---|---|---|---|---|---|
| STAT | 58 | 0.840 | 0.779 | 0.683 | 3.9% |
| SEQ (burst + cumul) | 200 | 0.814 | 0.722 | 0.589 | 2.6% |
| COMBINED | 758 | 0.865 | 0.777 | 0.669 | 1.8% |
| **COMBINED without dir_seq** | **258** | **0.869** | **0.794** | **0.697** | **2.1%** |

- The 258-feature set is the official set. Adding dir_seq lowers open TPR by 2.7 pp.
- cumul carries most of the information: alone it reaches 0.758 on validation, and
  permuting the whole group costs 71.0 pp of accuracy.
- Top-50 features chosen on validation reach 0.880 closed accuracy on test
  (all 758: 0.865). This subset is meant for k-NN and SVM.
- Sequence length: cumul keeps improving up to 300 points, burst_seq is best at 25.
- An independent implementation (`part_a_features/` in this repository) gives closed
  0.874, TPR 0.697, FPR 2.0% for the same 258-feature set.

Full tables: `outputs/features/analysis/results_summary.md` and the interpretation cells at
the end of each notebook.

## Using the features (Parts B and C)

`outputs/features/features_k40_tNone.npz` holds `X` (29,000 x 758, float32), labels
(`site`, `y_open` with unmonitored = -1, `is_mon`, `subpage`), feature and group names,
`selected_idx` (top 50) and the shared split (`train_idx`, `test_idx`). Copy the
`load_features` function from section 11 of notebook 03.

```python
STAT = ['volume', 'ratio', 'window', 'concentration', 'trans_time',
        'iat', 'pps', 'ordering', 'burst_stats']
Xtr, ytr, Xte, yte, names = load_features('features_k40_tNone.npz',
                                          STAT + ['burst_seq', 'cumul'], 'open')
```

- `cols='combined'` returns all 758 columns including dir_seq; pass the group list above
  for the official 258-feature set, or `cols='selected'` for the top 50.
- `scenario='closed'` keeps monitored traces only (95 classes).
- Every model must be trained and evaluated on `train_idx` and `test_idx` so that results
  are comparable. Standardise the features for k-NN and SVM.
- Do not add features that read the direction of specific early packets (TA notice).

## Reproducibility notes

- The outputs were produced with the Colab library versions: Python 3.13,
  scikit-learn 1.6.1, numpy 2.4.6, pandas 2.2.3. With these versions the notebooks give
  the same numbers locally and on Colab, and `features_k40_tNone.npz` is byte-identical.
- Other scikit-learn versions change random forest scores in the third decimal. The top-N
  choice in section 7 of notebook 03 is then close to the tolerance and can switch from
  50 to 100; the feature matrix and the split do not change.
- Notebook 03 also copies `wf_features.py` into `WF_FEAT_DIR` so that the npz and the code
  that produced it stay together.
