"""실험 6: learning curve (사이트당 학습 데이터 양에 따른 성능)

공식 train은 서브페이지당 방문 16회 (사이트당 160개)
서브페이지당 v = 1, 2, 4, 8, 16회만 무작위로 골라 학습 (사이트당 10 ~ 160개)
open에서는 unmon 학습 8,000개도 같은 비율로 축소
test는 공식 test 고정, 크기마다 3회 추출 (전체는 1회)

결과: outputs/06_learning_curve/
  runs.csv          크기 x 추출 x 시나리오 x 모델 (train / test 점수, 시간)
  summary.csv       추출 평균, 표준편차
  result.json       설정 + 결과 표 묶음
"""
import time

import numpy as np

from common import write_json, MODEL_NAMES, SEED, UNMON_LABEL, Data, make_model, scenario_metrics, summarize, write_csv

VISITS = [1, 2, 4, 8, 16]
DRAWS = 3


def main():
    d = Data()
    runs = []
    mon_tr, un_tr = d.train[d.is_mon[d.train]], d.train[~d.is_mon[d.train]]
    group = d.site[mon_tr] * 10 + d.subpage[mon_tr]
    for v in VISITS:
        for seed in range(DRAWS if v < 16 else 1):
            rng = np.random.default_rng(SEED + seed)
            order = np.lexsort((rng.random(len(mon_tr)), group))        # 서브페이지 안에서 무작위 순서
            rank = np.empty(len(mon_tr), dtype=int)
            rank[order] = np.arange(len(mon_tr)) % 16                   # 서브페이지마다 학습 방문이 16번
            keep_m = mon_tr[rank < v]
            keep_u = rng.permutation(un_tr)[: len(un_tr) * v // 16]
            for sc in ("closed", "open"):
                _, te, y = d.split(sc)
                tr = keep_m if sc == "closed" else np.r_[keep_m, keep_u]
                for name in MODEL_NAMES:
                    m = make_model(name, d.params(sc, name))
                    t0 = time.perf_counter(); m.fit(d.X[tr], y[tr]); fit_s = time.perf_counter() - t0
                    t0 = time.perf_counter(); p = m.predict(d.X[te]); pred_s = time.perf_counter() - t0
                    train_acc = float((m.predict(d.X[tr]) == y[tr]).mean())
                    runs.append(dict(scenario=sc, model=name, visits_per_subpage=v, train_traces_per_site=10 * v,
                                     n_train=len(tr), n_train_unmonitored=int((y[tr] == UNMON_LABEL).sum()) if sc == "open" else 0,
                                     seed=seed, train_accuracy=train_acc, **scenario_metrics(y[te], p, sc),
                                     fit_s=fit_s, predict_s=pred_s))
                    print(v, seed, sc, name, f"train {train_acc:.3f} test {runs[-1]['accuracy']:.4f}", flush=True)
    write_csv("06_learning_curve/runs.csv", runs)
    write_csv("06_learning_curve/summary.csv",
              summarize(runs, ["scenario", "model", "visits_per_subpage", "train_traces_per_site", "n_train"],
                        skip=("seed", "n_train_unmonitored")))


if __name__ == "__main__":
    main()
    write_json("06_learning_curve", dict(seed=SEED, visits_per_subpage=VISITS, draws=DRAWS))
