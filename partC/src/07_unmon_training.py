"""실험 7: unmon 학습량에 따른 open-world 결과 변화

원래 설정은 unmon 8,000개 vs 사이트당 160개 (50배 차이)
monitored 학습 데이터는 고정, unmon만 0, 160, 500, 1,000, 2,000, 4,000, 8,000개로 변경
(각 3회 추출, 0과 8,000은 1회)
0개면 모델에 unmon 클래스가 없어 모든 trace를 어떤 사이트로든 예측
추가: 8,000개 전부 + class_weight='balanced' (RF, SVM만, kNN은 해당 옵션 없음)
test는 공식 test 고정

결과: outputs/07_unmon_training/
  runs.csv          설정 x 추출 x 모델
  summary.csv       추출 평균, 표준편차
  result.json       설정 + 결과 표 묶음
"""
import numpy as np

from common import write_json, MODEL_NAMES, SEED, Data, make_model, open_metrics, summarize, write_csv

SIZES = [0, 160, 500, 1000, 2000, 4000, 8000]
DRAWS = 3


def main():
    d = Data()
    tr, te, y = d.split("open")
    mon_tr, un_tr = tr[d.is_mon[tr]], tr[~d.is_mon[tr]]
    runs = []

    def run(name, rows, n_unmon, seed, variant, extra=None):
        p = make_model(name, dict(d.params("open", name), **(extra or {}))).fit(d.X[rows], y[rows]).predict(d.X[te])
        runs.append(dict(model=name, variant=variant, n_train_unmonitored=n_unmon,
                         unmonitored_per_site_trace=n_unmon / 160, seed=seed, **open_metrics(y[te], p)))
        print(name, variant, n_unmon, seed, f"TPR {runs[-1]['TPR']:.3f} FPR {runs[-1]['FPR']:.3f}", flush=True)

    for n in SIZES:
        for seed in range(DRAWS if 0 < n < len(un_tr) else 1):
            rows = np.r_[mon_tr, np.random.default_rng(SEED + seed).permutation(un_tr)[:n]]
            for name in MODEL_NAMES:
                run(name, rows, n, seed, "default")
    for name in ("RandomForest", "SVM"):
        run(name, tr, len(un_tr), 0, "class_weight=balanced", {"class_weight": "balanced"})
    write_csv("07_unmon_training/runs.csv", runs)
    write_csv("07_unmon_training/summary.csv",
              summarize(runs, ["model", "variant", "n_train_unmonitored"], skip=("seed", "unmonitored_per_site_trace")))


if __name__ == "__main__":
    main()
    write_json("07_unmon_training", dict(seed=SEED, n_train_unmonitored=SIZES, draws=DRAWS))
