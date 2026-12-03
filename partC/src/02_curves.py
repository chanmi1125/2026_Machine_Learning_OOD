"""실험 2: open-world ROC / PR 곡선

binary 모델 없이 96-class 모델 출력에서 확신도 점수 하나를 계산
점수 > 0 이 모델의 원래 사이트 예측과 같아지도록 정의
  RandomForest : 최고 사이트 확률 - unmon 확률
  SVM          : 최고 사이트 decision 값 - unmon decision 값
  kNN (k=1)    : 가장 가까운 unmon 학습 trace 거리 - 가장 가까운 monitored 학습 trace 거리
                 (표준화 후 맨해튼 거리)
점수가 기준 t보다 크면 그 사이트, 아니면 unmon으로 판정하고 t를 움직여 곡선 생성
점수 단위가 모델마다 달라 점수끼리는 비교 불가, 곡선끼리만 비교 가능

모델은 B팀 저장본(partB/final_test/models) 사용

결과: outputs/02_curves/
  curve_points.csv  기준별 탐지율, TPR(정확한 사이트), FPR, precision 두 종류
  summary.csv       탐지 기준 ROC AUC, average precision, 기준 0에서 B팀 예측과 일치하는 행 수
  fixed_fpr.csv     같은 FPR에서의 모델 비교
  topk.csv          top-1/2/3/5/10 정확도 (RF, SVM)
  trace_table_open.csv, trace_table_closed.csv   test trace별 정답, 예측, 점수, trace 정보
  result.json       설정 + 결과 표 묶음
"""
import joblib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

from common import write_json, MODELS, MODEL_NAMES, PRED, UNMON_LABEL, Data, load_meta, write_csv

FPR_TARGETS = [0.001, 0.005, 0.01, 0.02, 0.0305, 0.05, 0.10, 0.1435, 0.20, 0.351]


def class_scores(name, model, X):
    """(n, 클래스 수) 점수 행렬과 클래스 라벨, kNN은 None"""
    if name == "RandomForest":
        return model.predict_proba(X), model.classes_
    if name == "SVM":
        return model.decision_function(X), model.classes_
    return None, None


def open_score(name, model, d, tr, te):
    """open test trace별 확신도 점수와 가장 유력한 사이트"""
    if name == "kNN":
        sc = model.named_steps["sc"]
        Xtr, Xte, ytr = sc.transform(d.X[tr]), sc.transform(d.X[te]), d.y_open[tr]
        mon = ytr != UNMON_LABEL
        nn_m = NearestNeighbors(n_neighbors=1, metric="manhattan", n_jobs=-1).fit(Xtr[mon])
        nn_u = NearestNeighbors(n_neighbors=1, metric="manhattan", n_jobs=-1).fit(Xtr[~mon])
        dm, im = nn_m.kneighbors(Xte)
        du, _ = nn_u.kneighbors(Xte)
        return du[:, 0] - dm[:, 0], ytr[mon][im[:, 0]]
    S, classes = class_scores(name, model, d.X[te])
    u = classes == UNMON_LABEL
    best = S[:, ~u].argmax(axis=1)
    return S[:, ~u].max(axis=1) - S[:, u][:, 0], classes[~u][best]


def curve(score, site_hat, y):
    """점수 값 v마다 한 줄, 점수가 v 이상인 trace를 경보로 간주"""
    mon = y != UNMON_LABEL
    correct = mon & (site_hat == y)
    order = np.argsort(-score, kind="stable")
    s = score[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    c_mon, c_cor, c_un = np.cumsum(mon[order])[last], np.cumsum(correct[order])[last], np.cumsum(~mon[order])[last]
    alarms = c_mon + c_un
    return dict(score_at_least=s[last], detection_rate=c_mon / mon.sum(), TPR_exact_site=c_cor / mon.sum(),
                FPR=c_un / (~mon).sum(), precision_exact_site=c_cor / alarms, precision_detect=c_mon / alarms,
                n_alarms=alarms)


def true_rank(S, classes, y):
    """정답 클래스의 순위 (1 = 1등), 동점이면 predict()처럼 번호가 작은 클래스 우선"""
    col = np.searchsorted(classes, y)
    s_true = S[np.arange(len(y)), col][:, None]
    tie_before = (S == s_true) & (np.arange(S.shape[1])[None, :] < col[:, None])
    return 1 + (S > s_true).sum(axis=1) + tie_before.sum(axis=1)


def main():
    d, B, meta = Data(), np.load(PRED), load_meta()
    tr, te, y = d.split("open")
    yte, mon = y[te], y[te] != UNMON_LABEL
    points, summary, fixed, topk = [], [], [], []
    table = [dict(row_id=int(r), y_true=int(t), subpage=meta[r]["subpage"], visit=meta[r]["visit"],
                  raw_len=meta[r]["raw_len"], n_packets=meta[r]["n_packets"], duration=meta[r]["duration"],
                  is_short=meta[r]["is_short"], is_truncated=meta[r]["is_truncated"]) for r, t in zip(te, yte)]

    for name in MODEL_NAMES:
        model = joblib.load(MODELS / f"open_{name}.joblib")
        score, site_hat = open_score(name, model, d, tr, te)
        ref = B[f"open_{name}"]
        at0 = np.where(score > 0, site_hat, UNMON_LABEL)
        c = curve(score, site_hat, yte)
        n_orig = int((score > 0).sum())
        for i in range(len(c["FPR"])):
            points.append(dict(model=name, **{k: float(v[i]) for k, v in c.items()},
                               is_model_own_point=int(c["n_alarms"][i] == n_orig)))
        summary.append(dict(model=name, detection_roc_auc=roc_auc_score(mon, score),
                            detection_average_precision=average_precision_score(mon, score),
                            test_monitored_share=float(mon.mean()),
                            rows_agree_with_partB_at_threshold_0=int((at0 == ref).sum()), n_test=len(ref),
                            max_exact_site_TPR_when_everything_is_an_alarm=float(c["TPR_exact_site"][-1])))
        for target in FPR_TARGETS:
            ok = np.flatnonzero(c["FPR"] <= target)
            i = ok[-1] if len(ok) else None
            fixed.append(dict(model=name, target_FPR=target,
                              **({k: float(v[i]) for k, v in c.items()} if i is not None else {})))
        for row, p, s, h in zip(table, ref, score, site_hat):
            row.update({f"pred_{name}": int(p), f"score_{name}": float(s), f"best_site_{name}": int(h)})

        # top-k: monitored test trace 대상, 시나리오 전체 클래스 중 순위
        for sc in ("closed", "open"):
            m = model if sc == "open" else joblib.load(MODELS / f"closed_{name}.joblib")
            _, te_s, y_s = d.split(sc)
            keep = y_s[te_s] != UNMON_LABEL
            S, classes = class_scores(name, m, d.X[te_s][keep])
            if S is None:
                continue
            rank = true_rank(S, classes, y_s[te_s][keep])
            topk.append(dict(scenario=sc, model=name, n_monitored_test=int(keep.sum()),
                             **{f"top{k}": float((rank <= k).mean()) for k in (1, 2, 3, 5, 10)}))
            if sc == "open":
                for row, r in zip([t for t, k in zip(table, keep) if k], rank):
                    row[f"true_site_rank_{name}"] = int(r)
        print(name, "done", flush=True)

    write_csv("02_curves/curve_points.csv", points)
    write_csv("02_curves/summary.csv", summary)
    write_csv("02_curves/fixed_fpr.csv", fixed)
    write_csv("02_curves/topk.csv", topk)
    write_csv("02_curves/trace_table_open.csv", table)
    _, te_c, y_c = d.split("closed")
    write_csv("02_curves/trace_table_closed.csv", [
        dict(row_id=int(r), y_true=int(t), subpage=meta[r]["subpage"], visit=meta[r]["visit"],
             raw_len=meta[r]["raw_len"], n_packets=meta[r]["n_packets"], duration=meta[r]["duration"],
             is_short=meta[r]["is_short"], is_truncated=meta[r]["is_truncated"],
             **{f"pred_{n}": int(B[f"closed_{n}"][i]) for n in MODEL_NAMES})
        for i, (r, t) in enumerate(zip(te_c, y_c[te_c]))])


if __name__ == "__main__":
    main()
    write_json("02_curves", dict(models='partB saved models', fpr_targets=FPR_TARGETS, rule='predict best site if score > t, else unmonitored'))
