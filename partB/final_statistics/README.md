# Exploratory comparisons of the final test predictions

This analysis reads the saved predictions from the official v2 ZIP. No model
was fitted or retuned. Every difference is model A minus model B, in
percentage points. Positive accuracy and macro-F1 differences favor A.
Negative FPR differences favor A.

## Accuracy

| Scenario | Model A vs model B | Difference | Paired 95% CI | Holm p |
|---|---|---:|---:|---:|
| Closed | k-NN vs RF | −1.39 | [−2.24, −0.53] | 0.00374 |
| Closed | k-NN vs SVM | +0.68 | [−0.21, +1.61] | 0.157 |
| Closed | RF vs SVM | +2.08 | [+1.16, +3.00] | 0.0000528 |
| Open | k-NN vs RF | −5.45 | [−6.60, −4.29] | 7.30e−20 |
| Open | k-NN vs SVM | −4.60 | [−5.62, −3.59] | 2.35e−18 |
| Open | RF vs SVM | +0.84 | [−0.14, +1.81] | 0.093 |

At the 0.05 level, RF had higher closed-world accuracy than either competitor.
The closed-world k-NN–SVM difference was inconclusive. In open world, RF and SVM
both had higher accuracy than k-NN. The results did not establish that RF had
higher open-world accuracy than SVM.

## Open-world macro-F1, FPR and TPR

| Model A vs model B | Macro-F1 difference [95% CI] | FPR difference [95% CI] | Exact-site TPR difference [95% CI] |
|---|---:|---:|---:|
| k-NN vs RF | −3.83 [−4.90, −2.77] | +32.05 [+30.01, +34.20] | +8.55 [+7.42, +9.73] |
| k-NN vs SVM | −2.98 [−3.92, −2.04] | +20.75 [+18.61, +22.87] | +3.89 [+2.92, +4.87] |
| RF vs SVM | +0.85 [−0.20, +1.88] | −11.30 [−12.90, −9.79] | −4.66 [−5.87, −3.47] |

The open-world RF–SVM accuracy and macro-F1 differences are statistically
inconclusive. RF was more conservative on this benchmark. Its FPR was
11.30 points lower, alongside an exact-site TPR 4.66 points lower
(76.05% vs 80.71%). RF is suitable when false alarms are more costly and the
corresponding loss in exact-site detection is acceptable. These intervals
are exploratory and have no multiple-comparison adjustment.

## Method and limitations

- Two-sided exact binomial McNemar tests compare paired correct/incorrect
  predictions for accuracy only. The exact method is used for all six pairs,
  including when the discordant count is small. Holm adjusts the three p-values
  within closed world and the three within open world separately. The
  significance level is 0.05.
- Paired row bootstrap with 10,000 replicates per scenario and NumPy seed 42.
  Every replicate resamples the same row IDs for all three models. The 2.5th
  and 97.5th percentiles give the 95% interval. Open-world macro-F1 includes
  unmonitored label −1. FPR uses only rows whose true label is −1. Exact-site
  TPR uses only monitored rows and requires the correct site label.
- The official test split had already been inspected during development.
  These are exploratory comparisons on a previously viewed benchmark.
  The split includes repeated visits to the same subpage, so rows may be
  dependent. Row-level intervals can therefore be too narrow, and the
  accuracy p-values may overstate the evidence. Treat the results as evidence
  about this benchmark and avoid broad claims of model superiority.

## Reproduce

From the repository root with NumPy and SciPy installed, choose a fresh output
file. The script verifies the saved prediction payload against the ZIP manifest.

```bash
python partB/src/compare_test_predictions.py \
  --archive partB/partB_final_for_partC_v2.zip \
  --out partB/final_statistics/reproduced_pairwise_test.csv
```

The [result CSV](pairwise_test.csv) includes discordant counts, the McNemar
method, raw and Holm-adjusted p-values, point differences and intervals.
