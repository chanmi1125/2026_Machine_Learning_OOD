"""실험 8: monitored 사이트 수에 따른 난이도

95개 중 N = 10, 25, 50, 75, 95개를 무작위 선택 (각 5회, 95는 1회)
공식 split에서 선택한 사이트만 남김, open에서는 unmon 학습 / test trace 전부 유지
하이퍼파라미터는 B팀 것 그대로

결과: outputs/08_num_sites/
  runs.csv          N x 추출 x 시나리오 x 모델
  summary.csv       추출 평균, 표준편차
  result.json       설정 + 결과 표 묶음
"""
import numpy as np

from common import write_json, MODEL_NAMES, SEED, Data, make_model, scenario_metrics, summarize, write_csv

N_SITES = [10, 25, 50, 75, 95]
DRAWS = 5


def main():
    d = Data()
    runs = []
    for n in N_SITES:
        for seed in range(DRAWS if n < 95 else 1):
            chosen = np.random.default_rng(SEED + seed).choice(95, n, replace=False)
            for sc in ("closed", "open"):
                tr, te, y = d.split(sc)
                tr, te = (r[np.isin(d.site[r], chosen) | ~d.is_mon[r]] for r in (tr, te))
                for name in MODEL_NAMES:
                    p = make_model(name, d.params(sc, name)).fit(d.X[tr], y[tr]).predict(d.X[te])
                    runs.append(dict(scenario=sc, model=name, n_sites=n, seed=seed, n_train=len(tr), n_test=len(te),
                                     test_monitored_share=float(d.is_mon[te].mean()), **scenario_metrics(y[te], p, sc)))
                    print(n, seed, sc, name, f"{runs[-1]['accuracy']:.4f}", flush=True)
    write_csv("08_num_sites/runs.csv", runs)
    write_csv("08_num_sites/summary.csv", summarize(runs, ["scenario", "model", "n_sites"],
                                                    skip=("seed", "n_train", "n_test", "test_monitored_share")))


if __name__ == "__main__":
    main()
    write_json("08_num_sites", dict(seed=SEED, n_sites=N_SITES, draws=DRAWS))
