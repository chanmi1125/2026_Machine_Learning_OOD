# Part B report notes

- All six final models use the same 50 ordered features supplied by Part A.
  Closed-world model selection uses accuracy and open-world selection uses
  macro-F1. The final parameters came from a matched, stratified 3-fold CV
  comparison within the official training split.
- The official test split was already inspected during development. Earlier
  B-team notebooks scored feature combinations on it and reported test
  scores after tuning. Part A also compared its top-50 list and all
  features on this split. The final training-only CV supported the same
  choice across all models, by 1.50–14.90 percentage points on the primary
  metrics. Present final test scores as results on the official benchmark
  with prior exposure.
- In open-world CV, the 50 features improved macro-F1 and exact-site TPR
  while increasing FPR for all models. On the official test, RF had the
  lowest FPR at 3.05%, alongside 83.26% accuracy and 82.95% macro-F1.
- Part A's RF importance ranking and feature-count selection used monitored
  data and predated the B-team CV. Present the results as a comparison of
  supplied fixed feature sets. See the [README](README.md#why-50-features)
  for overlap and the independently reported sensitivity check.
- Use [final test results](final_test/results.csv) for reported scores and
  [CV winners](final_cv/best_cv.csv) for model selection evidence. The
  notebooks and `outputs/` retain earlier experiments.
