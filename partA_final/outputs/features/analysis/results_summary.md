# Part A Feature Analysis Summary

- Setting: `SKIP_K=40`, `MAX_TIME=None`, RF (`N_TREES=300`, diag `60`), seed 42
- Split: train 23200 (fit 18560 / val 4640) / test 5800, stratified by (site, subpage); unmon label = -1
- Decisions (C, E, F) use validation only; reported numbers (A, B, E-final) use test.

## A. Skip sweep (leakage)

![](figures/A_skip_sweep.png)

### Full model by SKIP_K (test)

| skip_k | closed_acc | TPR | FPR | mon_unmon_AUC |
|---|---|---|---|---|
| 0 | 0.9245 | 0.9255 | 0.0000 | 1.0000 |
| 14 | 0.9211 | 0.8358 | 0.0060 | 0.9850 |
| 22 | 0.8763 | 0.7271 | 0.0160 | 0.9561 |
| 30 | 0.8687 | 0.6966 | 0.0150 | 0.9440 |
| 40 | 0.8553 | 0.6658 | 0.0215 | 0.9291 |
| 50 | 0.8532 | 0.6618 | 0.0310 | 0.9254 |
| 100 | 0.8213 | 0.6211 | 0.0275 | 0.9107 |

### Leaky groups (mon/unmon AUC drop > 0.05 between skip 0 and 40)

| group | n_features | auc_skip0 | auc_skip40 | auc_drop | leaky |
|---|---|---|---|---|---|
| dir_seq | 500 | 1.0000 | 0.7705 | 0.2295 | True |
| window | 4 | 0.8128 | 0.6216 | 0.1913 | True |
| burst_seq | 100 | 1.0000 | 0.8669 | 0.1331 | True |
| cumul | 100 | 0.9255 | 0.8643 | 0.0612 | True |
| ordering | 4 | 0.7651 | 0.7517 | 0.0134 | False |
| burst_stats | 8 | 0.8440 | 0.8313 | 0.0127 | False |
| iat | 15 | 0.7964 | 0.7845 | 0.0119 | False |
| pps | 5 | 0.6755 | 0.6649 | 0.0106 | False |
| volume | 3 | 0.6918 | 0.6893 | 0.0025 | False |
| trans_time | 12 | 0.7661 | 0.7643 | 0.0017 | False |
| concentration | 5 | 0.6522 | 0.6509 | 0.0013 | False |
| ratio | 2 | 0.5290 | 0.5461 | -0.0171 | False |

### Group AUC by SKIP_K

| skip_k | volume | ratio | window | concentration | trans_time | iat | pps | ordering | burst_stats | dir_seq | burst_seq | cumul |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.692 | 0.529 | 0.813 | 0.652 | 0.766 | 0.796 | 0.675 | 0.765 | 0.844 | 1.000 | 1.000 | 0.926 |
| 14 | 0.695 | 0.555 | 0.642 | 0.651 | 0.770 | 0.803 | 0.667 | 0.748 | 0.825 | 0.944 | 0.973 | 0.893 |
| 22 | 0.689 | 0.545 | 0.693 | 0.652 | 0.762 | 0.789 | 0.669 | 0.752 | 0.833 | 0.858 | 0.941 | 0.889 |
| 30 | 0.692 | 0.548 | 0.664 | 0.643 | 0.755 | 0.788 | 0.653 | 0.750 | 0.834 | 0.828 | 0.889 | 0.882 |
| 40 | 0.689 | 0.546 | 0.622 | 0.651 | 0.764 | 0.784 | 0.665 | 0.752 | 0.831 | 0.770 | 0.867 | 0.864 |
| 50 | 0.691 | 0.553 | 0.605 | 0.648 | 0.761 | 0.784 | 0.662 | 0.745 | 0.829 | 0.757 | 0.849 | 0.860 |
| 100 | 0.690 | 0.549 | 0.620 | 0.644 | 0.751 | 0.777 | 0.664 | 0.734 | 0.813 | 0.698 | 0.817 | 0.836 |

## B. Feature set comparison (test)

![](figures/B_feature_sets.png)

| feature_set | n_features | closed_acc | closed_macroF1 | open_acc | TPR | FPR | precision | mon_unmon_AUC |
|---|---|---|---|---|---|---|---|---|
| STAT | 58 | 0.8403 | 0.8390 | 0.7791 | 0.6832 | 0.0385 | 0.8939 | 0.9346 |
| SEQ | 700 | 0.8111 | 0.8090 | 0.7081 | 0.5689 | 0.0275 | 0.9283 | 0.8932 |
| SEQ (burst+cumul) | 200 | 0.8145 | 0.8122 | 0.7219 | 0.5892 | 0.0260 | 0.9279 | 0.8993 |
| COMBINED | 758 | 0.8650 | 0.8644 | 0.7774 | 0.6695 | 0.0175 | 0.9503 | 0.9391 |
| COMBINED (no dir) | 258 | 0.8695 | 0.8690 | 0.7940 | 0.6966 | 0.0210 | 0.9413 | 0.9447 |

## C. Group ablation (closed, val)

![](figures/C_group_ablation.png)

| group | n_features | alone_acc | without_acc | drop_when_removed |
|---|---|---|---|---|
| cumul | 100 | 0.7576 | 0.8270 | 0.0227 |
| burst_seq | 100 | 0.6003 | 0.8405 | 0.0092 |
| burst_stats | 8 | 0.5609 | 0.8438 | 0.0059 |
| ordering | 4 | 0.5572 | 0.8447 | 0.0049 |
| dir_seq | 500 | 0.5431 | 0.8470 | 0.0026 |
| volume | 3 | 0.4599 | 0.8447 | 0.0049 |
| iat | 15 | 0.4398 | 0.8493 | 0.0003 |
| trans_time | 12 | 0.3954 | 0.8454 | 0.0043 |
| pps | 5 | 0.2398 | 0.8526 | -0.0030 |
| concentration | 5 | 0.2148 | 0.8438 | 0.0059 |
| window | 4 | 0.1421 | 0.8447 | 0.0049 |
| ratio | 2 | 0.0822 | 0.8421 | 0.0076 |

## D. Importance

![](figures/D_importance.png)

### Group permutation importance (val)

| group | perm_drop_mean | perm_drop_std | gini_sum |
|---|---|---|---|
| cumul | 0.7103 | 0.0051 | 0.4045 |
| burst_seq | 0.0486 | 0.0022 | 0.1518 |
| iat | 0.0316 | 0.0005 | 0.0690 |
| burst_stats | 0.0169 | 0.0007 | 0.0603 |
| window | 0.0160 | 0.0012 | 0.0256 |
| dir_seq | 0.0144 | 0.0009 | 0.1253 |
| trans_time | 0.0138 | 0.0019 | 0.0476 |
| ratio | 0.0068 | 0.0008 | 0.0241 |
| concentration | 0.0061 | 0.0029 | 0.0250 |
| ordering | 0.0035 | 0.0008 | 0.0267 |
| pps | 0.0024 | 0.0006 | 0.0166 |
| volume | 0.0015 | 0.0006 | 0.0236 |

### Top-15 features (Gini)

| feature | gini | group |
|---|---|---|
| out_ratio | 0.0121 | ratio |
| in_ratio | 0.0120 | ratio |
| burst_in_mean | 0.0119 | burst_stats |
| n_out | 0.0118 | volume |
| out_conc_mean | 0.0118 | concentration |
| burst_0 | 0.0097 | burst_seq |
| burst_out_mean | 0.0092 | burst_stats |
| burst_in_count | 0.0089 | burst_stats |
| burst_out_std | 0.0086 | burst_stats |
| burst_out_count | 0.0085 | burst_stats |
| cumul_2 | 0.0085 | cumul |
| out_conc_std | 0.0085 | concentration |
| cumul_1 | 0.0084 | cumul |
| cumul_3 | 0.0084 | cumul |
| iat_in_max | 0.0082 | iat |

## E. Feature selection

![](figures/E_selection_curve.png)

| N | val_closed_acc | selected |
|---|---|---|
| 10 | 0.6757 | False |
| 20 | 0.8326 | False |
| 30 | 0.8507 | False |
| 50 | 0.8546 | True |
| 100 | 0.8549 | False |
| 200 | 0.8559 | False |
| 300 | 0.8569 | False |
| 758 | 0.8461 | False |

**Selected top-50**: test closed acc 0.8800 (all 758: 0.8650). List: `selected_features.json`

## F. Sequence length tuning (closed, val, alone)

![](figures/F_seq_length.png)

| sequence | length | val_closed_acc | recommended |
|---|---|---|---|
| dir | 100 | 0.4911 | False |
| dir | 250 | 0.5385 | True |
| dir | 500 | 0.5431 | False |
| dir | 1000 | 0.5411 | False |
| burst | 25 | 0.6299 | True |
| burst | 50 | 0.6158 | False |
| burst | 100 | 0.6003 | False |
| burst | 200 | 0.5786 | False |
| cumul | 50 | 0.7467 | False |
| cumul | 100 | 0.7576 | False |
| cumul | 200 | 0.7697 | False |
| cumul | 300 | 0.7806 | True |
