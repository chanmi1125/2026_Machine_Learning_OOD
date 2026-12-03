"""실험 4: 학습 때 못 본 서브페이지

공식 test는 서브페이지마다 방문 20회 중 4회를 뺀 것이라 학습한 페이지 재방문 성능
서브페이지를 통째로 빼고 test

  unseen_subpage        5-fold, fold마다 사이트별 서브페이지 10개 중 2개(방문 20회 전부)를 test,
                        나머지 8개로 학습
  seen_subpage_control  대조군, 같은 크기로 서브페이지마다 20회 중 4회씩 빼는 5-fold (공식 split 방식)

monitored 19,000개 전부 사용, open에서는 unmon 10,000개를 5등분해 두 방식에 동일 적용
하이퍼파라미터와 feature 50개는 B팀 것 그대로 (전체 서브페이지를 보고 정해진 값이라 약간 유리할 수 있음)

결과: outputs/04_unseen_subpage/
  folds.csv         방식 x fold x 시나리오 x 모델
  summary.csv       5 fold 평균, 표준편차
  per_site.csv      사이트별 recall (두 방식 비교)
  result.json       설정 + 결과 표 묶음
"""
import time

import numpy as np
from sklearn.model_selection import StratifiedKFold

from common import write_json, MODEL_NAMES, SEED, Data, make_model, scenario_metrics, summarize, write_csv

K = 5


def main():
    d = Data()
    rng = np.random.default_rng(SEED)
    mon, un = np.flatnonzero(d.is_mon), np.flatnonzero(~d.is_mon)
    pairs = rng.permutation(10).reshape(K, 2)
    un_fold = rng.permutation(len(un)) % K
    ctrl = np.empty(len(mon), dtype=int)
    skf = StratifiedKFold(K, shuffle=True, random_state=SEED)
    for k, (_, te) in enumerate(skf.split(mon, d.site[mon] * 10 + d.subpage[mon])):
        ctrl[te] = k
    schemes = {"unseen_subpage": lambda k: np.isin(d.subpage[mon], pairs[k]),
               "seen_subpage_control": lambda k: ctrl == k}
    folds, hits = [], {}
    for scheme, held_out in schemes.items():
        for k in range(K):
            m_te = held_out(k)
            for sc in ("closed", "open"):
                tr, te = mon[~m_te], mon[m_te]
                if sc == "open":
                    tr, te = np.r_[tr, un[un_fold != k]], np.r_[te, un[un_fold == k]]
                y = d.y_open if sc == "open" else d.site
                for name in MODEL_NAMES:
                    t0 = time.perf_counter()
                    p = make_model(name, d.params(sc, name)).fit(d.X[tr], y[tr]).predict(d.X[te])
                    folds.append(dict(scheme=scheme, scenario=sc, model=name, fold=k,
                                      held_out_subpages=" ".join(map(str, sorted(pairs[k]))) if scheme == "unseen_subpage" else "",
                                      n_train=len(tr), n_test=len(te), **scenario_metrics(y[te], p, sc),
                                      fit_predict_s=time.perf_counter() - t0))
                    h = hits.setdefault((sc, name, scheme), np.zeros(95))
                    np.add.at(h, y[te][p == y[te]][y[te][p == y[te]] >= 0], 1)
                    print(scheme, k, sc, name, f"{folds[-1]['accuracy']:.4f}", flush=True)
    write_csv("04_unseen_subpage/folds.csv", folds)
    write_csv("04_unseen_subpage/summary.csv", summarize(folds, ["scheme", "scenario", "model"]))
    per_site = []
    for sc in ("closed", "open"):
        for name in MODEL_NAMES:
            seen, unseen = hits[sc, name, "seen_subpage_control"] / 200, hits[sc, name, "unseen_subpage"] / 200
            per_site += [dict(scenario=sc, model=name, site=s, recall_seen_subpage_control=seen[s],
                              recall_unseen_subpage=unseen[s], drop=seen[s] - unseen[s]) for s in range(95)]
    write_csv("04_unseen_subpage/per_site.csv", per_site)


if __name__ == "__main__":
    main()
    write_json("04_unseen_subpage", dict(seed=SEED, folds=K, held_out_subpages_per_fold=2))
