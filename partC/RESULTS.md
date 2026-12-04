# Results and Analysis

Team OOD, 2026 Machine Learning course project.

This document analyses the results of the course project: what the data and features
contribute, how the three models compare, why they behave differently, what they
cost to run, and how far the results carry over to more realistic conditions.

## 1. Problem and setup

**Website fingerprinting (WF)** infers which website a Tor user visits from the
encrypted traffic alone. Tor hides the content and the destination, and every
packet is a fixed 512-byte cell. The direction and timing of the packets are still
visible, and every site produces a characteristic loading pattern.

- **Data:** 19,000 monitored traces (95 sites x 10 subpages x 20 visits) and
  10,000 unmonitored traces, each a sequence of packet directions and timestamps.
- **Scenarios:**
  - **Closed world:** the user only visits the 95 monitored sites (95 classes).
  - **Open world:** the user may visit any site (96 classes: the 95 sites plus one
    unmonitored class). Due to the identical direction pattern in monitored traces, the open world is evaluated as a multi-class problem, not as a binary monitored/unmonitored task.
- **Split:** 80:20, stratified by site and subpage (seed 42). This gives 23,200
  training and 5,800 test traces. The closed world uses the monitored part,
  15,200 training and 3,800 test traces.

| Metric | Meaning |
|---|---|
| Accuracy, macro-F1 | over all test traces; open-world macro-F1 includes the unmonitored class |
| TPR | monitored test traces assigned to their exact site |
| FPR | unmonitored test traces assigned to any monitored site (false alarms) |
| Precision | predictions of a site that name the exact correct site |

## 2. Data and features

**Leakage control.** In 99.98% of monitored traces the first 14 packet directions
are identical, but only 1 in 10,000 unmonitored traces shares this pattern. A single
rule on packet 7 would separate monitored from unmonitored traffic almost
perfectly, but the pattern is an artefact of how the dataset was collected, not a
property of the websites. Removing only these 14 packets is not enough: the
direction difference between the two groups persists up to about packet 35. To
find where the leakage ends, the first *k* packets were removed for a range of *k*
and a Random Forest was trained on all 758 features each time. The skip sweep
reports performance on Part A's test split.

| First packets removed | Closed test acc | Open TPR | Open FPR | Mon/unmon AUC |
|---:|---:|---:|---:|---:|
| 0 | 92.4% | 92.6% | 0.0% | 1.000 |
| 14 | 92.1% | 83.6% | 0.6% | 0.985 |
| 40 | 85.5% | 66.6% | 2.2% | 0.929 |
| 100 | 82.1% | 62.1% | 2.8% | 0.911 |

From 14 to 40 skipped packets, open-world TPR fell 17.0 points and closed-world accuracy fell 6.6 points. Beyond 40, the drops were closer (4.5 and 3.4 points), supporting the choice to skip 40 packets to reduce the influence of the known artefact.

**Features.** Packet sizes carry no information on Tor (every cell is 512 bytes),
so all features come from directions and timestamps:

- 58 statistical features in 9 groups: volume, direction ratio, first/last 30
  packets, outgoing concentration, transmission time, inter-arrival time, packets
  per second, packet ordering, burst statistics.
- Three sequences: the direction sequence, the burst sequence, and the
  interpolated cumulative-direction curve (`cumul`).

**What carries the information.** On the validation split, the cumulative curve
dominates:

- Permuting the whole `cumul` group costs 71.0 points of accuracy; the next group,
  burst sequence, costs 4.9.
- `cumul` alone reaches 75.8% closed-world accuracy.

The cumulative curve summarises the shape of the whole page load: how much is
downloaded, in which phases, and when the client issues requests. This is what
makes sites distinguishable.

**Feature selection.** Ranking features by Random Forest importance and keeping
the top 50 gives 85.5% validation accuracy, compared with 84.6% for all 758. The
top 50 mix 16 `cumul` points with inter-arrival, burst and volume statistics.
Statistical and sequence features complement each other; neither group alone
reaches the combined score.

## 3. Model selection

Three models were compared, each representing a different learning principle:

| Model | Principle | Selected setting |
|---|---|---|
| k-NN | label of the nearest training trace (instance-based) | k=1, Manhattan distance |
| Random Forest | highest average class probability across 200 decision trees (ensemble) | `max_features`: sqrt (closed), 0.1 (open) |
| SVM (RBF) | maximum-margin boundary in a kernel space | C=100; gamma: scale (closed), 0.1 (open) |

Hyperparameters were chosen by 3-fold cross-validation inside the training split.
The selection metric was accuracy for the closed world and macro-F1 for the open
world. The top-50 and 258-feature sets (the latter excludes the raw direction
sequence) were tuned separately on the same folds. The top-50 list was fixed in
Part A, and some rows used to rank features also appeared in the CV validation
folds, so the comparison is subject to feature-selection bias.

- Top 50 was better for every model. Closed-world accuracy improved by 6.3
  points (k-NN), 1.5 (RF) and 9.4 (SVM). Open-world macro-F1 improved from
  57.5% to 63.4% (k-NN), from 49.6% to 61.9% (RF) and from 49.3% to 64.2% (SVM).
  Open-world FPR also increased for all three models.
- The gain is largest for the two distance-based models. k-NN and SVM weight every
  feature equally in their distance, so many weak features blur the distances. RF
  picks useful features at each split by itself.

All final models therefore use the same 50 features. This also makes the model
comparison below a comparison of learning methods on identical inputs.

## 4. Final performance

![](figures/fig01_performance_summary.png)

| Model | Closed acc | Closed macro-F1 | Open acc | Open macro-F1 | Open TPR | Open FPR | Open precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| k-NN | 86.4% | 86.4% | 77.8% | 79.1% | **84.6%** | 35.1% | 74.1% |
| Random Forest | **87.8%** | **87.7%** | **83.3%** | **82.9%** | 76.1% | **3.05%** | **92.7%** |
| SVM (RBF) | 85.7% | 85.6% | 82.4% | 82.1% | 80.7% | 14.35% | 83.8% |

Test split: 3,800 monitored traces in the closed world; 3,800 monitored and 2,000
unmonitored traces in the open world.

- **Closed world:** the three models are within 2.1 points of each other. Random
  guessing among 95 sites gives 1.05%, so all three clearly learn site-specific
  traffic shapes. RF is ahead of both others (paired McNemar test, Holm-adjusted
  p < 0.01). The k-NN vs SVM difference is not significant.
- **Open world:** accuracy alone hides the real difference. The RF–SVM gaps in
  accuracy and macro-F1 are not statistically significant, but the models make
  **different kinds of mistakes**:
  - RF is conservative: lowest FPR (3.05%) and highest precision, with lower TPR
    (76.1%).
  - SVM sits in between: TPR 80.7%, FPR 14.35%.
  - k-NN detects the most monitored traces (TPR 84.6%) but raises an alarm on more
    than a third of unmonitored traffic.
- The choice between RF and SVM is therefore a trade-off between missed
  detections and false alarms, not a question of one model being better overall.
  Sections 5 and 6 show which side of that trade-off matters in practice.

## 5. TPR–FPR trade-off

<img src="figures/fig02_tpr_vs_fpr.png" width="41%"> <img src="figures/fig02b_roc_pr_curves.png" width="57%">

Left: exact-site TPR against FPR (log scale). Right: the standard ROC and
precision-recall curves for detection, where a trace counts as detected when it is
assigned to any monitored site. RF also has the highest average precision (0.982, vs
0.965 for k-NN and 0.944 for SVM).

Each model's default decision is one point (the marker). Thresholding the model's
own confidence score traces a curve, which compares the models at the same FPR.
The confidence score is defined per model:

- RF: highest site probability minus the unmonitored probability.
- SVM: highest site decision value minus the unmonitored decision value.
- k-NN: distance to the nearest unmonitored training trace minus distance to the
  nearest monitored one.

| Model | Detection ROC AUC | TPR at FPR 1% | TPR at FPR 10% |
|---|---:|---:|---:|
| Random Forest | 0.966 | 64.9% | 83.3% |
| k-NN | 0.937 | 45.0% | 76.4% |
| SVM | 0.910 | 13.8% | 76.0% |

- RF has the highest exact-site TPR at the tested FPR targets, reaching 84.2% at 14.1% FPR compared with SVM’s default 80.7% TPR at 14.35% FPR.
- k-NN (k=1) has no "uncertain" region. Every trace takes the label of its single
  nearest neighbour. Monitored traces outnumber unmonitored ones in training
  (15,200 vs 8,000), so that neighbour is often monitored, hence the high FPR.
- SVM's curve collapses at low FPR because its one-vs-one decision values give a
  coarse confidence score: many traces receive almost the same score, so the most
  confident alarms cannot be ranked well. This reflects the score as much as the
  model.
- The thresholds are read off the curve to illustrate the trade-off; they are not
  tuned settings.

## 6. Base rate

![](figures/fig03_precision_vs_base_rate.png)

The test split is 65.5% monitored traffic. At monitored share π, exact-site precision is π × TPR / [π × D + (1 − π) × FPR], where D is the share of monitored traces assigned to any monitored site.

| Share of monitored visits | k-NN | Random Forest | SVM | RF at FPR 0.1% |
|---|---:|---:|---:|---:|
| 65.5% (test split) | 74.1% | 92.7% | 83.8% | 99.7% |
| 10% | 20.6% | 70.5% | 37.0% | 97.0% |
| 1% | 2.4% | 19.9% | 5.3% | 75.3% |
| 0.1% | 0.2% | 2.4% | 0.6% | 23.3% |

- This is the base-rate fallacy in WF. A 3% FPR sounds small, but when
  monitored visits are 1% of traffic, 4 of 5 RF alarms are wrong. For k-NN, almost
  every alarm is wrong.
- At a 1% base rate, RF's strict operating point (test FPR 0.1%) gives an estimated
  exact-site precision of 75.3% and an exact-site TPR of 30.3%. The precision
  estimate is uncertain because the FPR is based on just two false alarms among
  2,000 unmonitored test traces.
- An attacker who cannot afford to miss a visit (for example, to shortlist users
  for closer inspection) would accept more false alarms and choose a high-TPR
  operating point. The right model and threshold depend on this cost ratio. This
  is the practical meaning of the precision/recall trade-off.

## 7. Error analysis

![](figures/fig04_open_world_outcomes.png)

- Most monitored traces that RF gets wrong are assigned to the unmonitored class
  (19.6% of monitored traces). Another 4.4% are assigned to a different monitored site.
- k-NN almost never rejects (4.3% missed) and makes the most site confusions
  (11.1%). With k=1 the model has no notion of confidence.
- SVM is in between on both kinds of error (11.2% missed, 8.1% confused).
- In the open world, all three models are correct on 67.0% of test traces and wrong on 7.9%.
- RF had the largest drop in exact-site TPR from the shortest to the longest
  monitored length quartile (78.8% to 69.1%). Its unmonitored prediction rate
  rose from 16.2% to 26.8% across those quartiles. k-NN and SVM change little
  across the same quartiles (82.8% to 82.3% and 77.6% to 78.7%).

![](figures/fig05_confusion_per_site_recall.png)

- The closed-world confusion matrix is strongly diagonal. Errors concentrate in a
  few site pairs; for example, k-NN confuses sites 32 and 89 in both directions.
- Per-site recall ranges from 100% down to about 60% for all three models.
- The hard sites are largely the same for every model. Per-site recall
  correlates at 0.80–0.88 between models, and 6 of the 10 hardest sites are shared
  by all three. The difficulty lies in the traffic itself (sites with similar page
  structure), not in one model's weakness.

## 8. Computational cost

All timings were measured on an Apple M5 (10 logical CPUs, macOS ARM64, Python 3.14,
scikit-learn 1.9.1). Fit and batch prediction use medians over three runs, single-call latency uses the median over 200 traces, and scaling uses one run per size. The saved models reproduce the final predictions exactly.

**Equal conditions matter.** The final configuration runs k-NN and RF on all 10
cores (`n_jobs=-1`). scikit-learn's SVC (libsvm) has no parallel option and always
uses one core. Comparing those raw timings flatters RF, so every model was also
timed on one core (`n_jobs=1`, with BLAS/OpenMP limited to one thread).

### 8.1 Where each model spends its time

![](figures/fig06_time_breakdown.png)

Light bars: one core. Dark bars: all 10 cores.

Open world (23,200 training traces, 5,800 test traces):

| Model | Fit, 1 core | Fit, 10 cores | Predict test split, 1 core | Batch cost per trace | Single-call latency | Model size |
|---|---:|---:|---:|---:|---:|---:|
| k-NN | 0.009 s | 0.009 s | 2.28 s | 0.39 ms | 0.59 ms | 3.9 MB |
| Random Forest | 36.6 s | 4.0 s | 0.34 s | **0.06 ms** | 7.5 ms | 68.7 MB |
| SVM | 9.9 s | 9.9 s | 18.8 s | 3.24 ms | 3.4 ms | 11.7 MB |

The three models put their cost in different places:

- **k-NN does no work at training time.** It only stores the 23,200 standardised
  training vectors. Each prediction computes 23,200 Manhattan distances in 50
  dimensions.
- **RF is the most expensive model to train on one core** (37 s, almost 4x SVM).
  It grows 200 unpruned trees (mean depth 34, about 2 million nodes in total).
  Training parallelises almost perfectly: 10 cores give a 9.1x speed-up. At
  prediction time each tree follows a single root-to-leaf path, so RF is the
  **fastest in batch prediction**: k-NN takes about 6.7× as long and SVM about 55× as long per trace. RF has the largest model file (68.7 MB on disk).
- **SVM is expensive at prediction.** It keeps 76% of the training traces (17,679
  of 23,200) as support vectors, and 72% in the closed world. Every prediction
  compares the trace with all of them through the RBF kernel, across
  96 x 95 / 2 = 4,560 one-vs-one classifiers, which is where the time goes.
- **Batch vs single-call.** Open-world RF averages 0.06 ms per trace in a batch, while its median single-call latency is 7.5 ms, the highest of the three.
- In [Part B’s local CV timing](../partB/README.md#evaluation-and-measured-compute-cost), open-world SVM fit plus prediction took 57.5 s per fold with 258 features and 3.3 s with 50.

### 8.2 Performance against cost

![](figures/fig07_performance_vs_cost.png)

- RF scores highest on closed-world accuracy and open-world macro-F1 and has the lowest batch prediction cost.
- k-NN has the lowest single-call latency and shortest fit time. RF takes longest to fit on one core (36.6 s in the open world) and takes 4.0 s with parallelism.

### 8.3 Scaling with training size

![](figures/fig08_scaling_training_size.png)

Open world, one core, stratified subsamples from 1/8 to all of the training split.
The exponent is the slope of the log-log plot between 2,900 and 23,200 traces:

| Model | Fit time grows as | Predict time grows as | Why |
|---|---|---|---|
| k-NN | negligible | n^0.99 (linear) | one distance per stored trace |
| Random Forest | n^1.06 (about n log n) | n^0.29 (nearly flat) | trees only get slightly deeper with more data |
| SVM | n^1.45 (superlinear) | n^0.94 (linear) | quadratic optimisation in libsvm; support vectors grow with n (2,806 to 17,679) |

- These exponents describe the measured range of 2,900–23,200 training traces.
- The learning curve (Section 9.1) shows that more training traces would improve
  accuracy. Doubling the data roughly doubles k-NN's prediction time and RF's
  training time. It multiplies SVM's training time by about 2.7 and doubles its
  prediction time. RF's prediction time hardly changes.
- WF attacks must be **retrained regularly**, because website content changes
  over time. RF's parallel training keeps retraining affordable. SVM scales worst
  at both training and prediction time.

## 9. Robustness

The experiments in this section were run on a different machine from Section 8:
a Windows PC (Ryzen 7 5700X3D, 16 threads, 32 GB RAM) instead of the Apple M5.
Part B's saved models give exactly the same predictions there, and the retrained
k-NN and SVM models match as well. Only the retrained Random Forest differs slightly:
with the full training data, its open-world FPR is 2.45–2.70% and its closed-world
accuracy 88.1%, compared with 3.05% and 87.8% in Section 4. These small differences
do not affect the trends discussed below.

### 9.1 Learning curve

![](figures/fig09_learning_curve.png)

Training traces per site varied from 10 to 160 (all); mean ± std over 3 random
draws.

- Training accuracy is 99–100% at every size. Closed-world test accuracy still
  improves at the largest size tested. For RF, it rises from 84.7% at 80 traces
  per site to 88.1% at 160.
- SVM benefits most from extra data, rising from 59.4% to 85.7%.

### 9.2 Amount of unmonitored training data

![](figures/fig10_unmonitored_training_size.png)

The unmonitored training set varied from 0 to 8,000 traces; the monitored training
set stays at 15,200.

- Unmonitored training data acts like a decision threshold. The more there is,
  the more feature space the unmonitored class claims. FPR falls steeply (RF: 46.0%
  with 1,000 traces, 2.5% with 8,000) while TPR falls slowly (87.3% to 75.9%).
- RF uses the extra data most efficiently. k-NN improves the slowest, because a
  nearest neighbour is only replaced when an unmonitored trace lies even closer.
- Re-weighting the classes (`class_weight='balanced'`) undoes the effect (RF: TPR
  88.3%, FPR 87.9%), so the natural class counts are the better operating point
  for a precision-oriented attacker.

### 9.3 Number of monitored sites

![](figures/fig11_number_of_sites.png)

Random subsets of 10 to 95 monitored sites; mean ± std over 5 subsets.

- With more sites, more classes compete for the same feature space. Closed-world
  accuracy falls (RF: 94.3% with 10 sites, 88.1% with 95) and false alarms rise.
- Across the tested range, RF's FPR rose from 0.1% to 2.7%, the smallest increase.
  k-NN rose from 6.1% to 35.1% and SVM from 2.1% to 14.4%.
- The unmonitored training set stays at 8,000 traces, so its share also shrinks as
  sites are added; both effects are mixed in the FPR trend.

### 9.4 Subpages never seen in training

![](figures/fig12_unseen_subpages.png)

5-fold design: in each fold, 2 of the 10 subpages of every site are held out of
training entirely. This is compared with a regular 5-fold split in which every
subpage appears in training. Both schemes reuse the final feature list and model
settings, which were selected without these subpage holdouts.

- The standard split tests new visits to subpages that also appear in training.
  On subpages never seen in training, closed-world accuracy falls by about 30
  points for every model (RF: 88.1% to 56.6%), while FPR barely changes.
- The models learn **page-level** fingerprints more than **site-level** ones. A
  real attacker would need to crawl as many subpages per site as possible.
- On unseen subpages, the mean closed-world accuracies differ by up to about
  2 points, and each model's fold standard deviation is about 7 points.

## 10. Conclusion

| If the priority is | Choose | Why |
|---|---|---|
| Few false alarms (realistic, low base rate) | Random Forest | lowest FPR; highest exact-site TPR at the tested FPR targets; best precision under realistic base rates |
| Highest exact-site TPR at the default decision | k-NN | 84.6% exact-site TPR at 35.1% FPR |
| Cheapest model building | k-NN | near-zero training time, but its FPR is too high for open-world use |
| Large-scale or frequently retrained deployment | Random Forest | fastest batch prediction, parallel training, and slowest growth in batch prediction time |

**Main findings.**

1. After the initial 40-packet cut, hand-crafted direction and timing features identify
   95 sites with 86–88% accuracy, and the cumulative traffic curve carries most of
   the information.
2. In the open world, the models differ mainly in how they trade missed detections
   for false alarms. RF has the highest exact-site TPR at the tested FPR targets.
3. Under realistic base rates, FPR decides the usefulness of the attack; even 3%
   is too high when monitored visits are rare.
4. The models put their cost in different stages (k-NN at prediction, RF at
   training, SVM at both). RF has the fastest batch prediction, and k-NN has the lowest single-call latency.
5. Performance depends strongly on what the training set covers: more visits per
   site still help, and pages never seen in training lose about 30 points.

**Limitations.**

- One dataset, collected in one setting. Section 9.4 shows how much performance
  depends on the coverage of the training data.
- The first 40 packets are removed to avoid the known collection artefact, but
  other collection differences between monitored and unmonitored traces may
  remain, so open-world numbers may be optimistic.
- The official test split was inspected during development, so the final scores should be read as benchmark results with prior exposure.
- Statistical tests treat repeated visits to the same subpage as independent, so
  confidence intervals may be too narrow.
- Timings are wall-clock measurements on one machine. The ratios between models
  are the meaningful part, not the absolute values.

**Future work.**

- **Deep learning on raw sequences** (for example, a 1D CNN in the style of Deep
  Fingerprinting) to test whether learned features beat the hand-crafted ones.
  With 200 traces per site spread over 10 subpages, data size would be the main
  constraint.
- **Open-world calibration:** choose the decision threshold on a validation split
  for a target precision at a realistic base rate, instead of using each model's
  default point.
- **Coverage:** more subpages and visits per site, which the learning curve and
  the unseen-subpage experiment identify as the largest lever.
- **Defences:** evaluate the attack against traffic-splitting or padding defences
  such as TrafficSliver.

## 11. Distinctiveness

- **Leakage analysis.** The skip sweep motivated removing the first 40 packets to reduce the influence of the known collection artefact (Section 2).
- **Statistical comparison instead of a single ranking.** Paired McNemar tests with
  Holm correction separate real differences from noise. RF and SVM are presented
  as a trade-off, not as winner and loser (Section 4).
- **Evaluation at equal FPR and realistic base rates.** The models are compared on
  full TPR–FPR curves, and precision is recomputed for rare monitored visits. This
  links the metrics to what an attacker can actually use (Sections 5 and 6).
- **Fair cost comparison.** Timing every model on one core reverses the apparent
  RF–SVM training-time ranking, and shows where each model spends its time and how
  it scales with more data (Section 8).
- **Robustness beyond the standard split.** The learning curve, the amount of
  unmonitored training data, the number of sites and unseen subpages test how far
  the results carry to other conditions (Section 9).
