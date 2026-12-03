"""실험 1: B팀 최종 결과 재현 + 기준선 + 시간 측정

- B팀 저장 모델(joblib)을 불러와 예측이 predictions.npz와 같은지 확인
- 같은 설정으로 이 PC에서 다시 학습해 비교 (5회 반복, 시간 측정)
- 기준선: 무작위 추측, 전부 다수 클래스로 예측, 학습 비율대로 무작위 예측

결과: outputs/01_reproduce/
  results.csv       시나리오 x 모델 x 출처별 지표
  timing.csv        학습 / 예측 시간(5회), 모델 파일 크기
  environment.json  PC 사양, 라이브러리 버전
  result.json       설정 + 결과 표 묶음
"""
import ctypes
import json
import os
import platform
import statistics
import time

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.metrics import precision_score, recall_score

from common import write_json, MODELS, MODEL_NAMES, OUT, PRED, SEED, UNMON_LABEL, Data, evaluate, make_model, open_metrics, write_csv

REPEATS = 5
SCEN = {"closed": "closed_world", "open": "open_world_multi"}


def metrics(y, p, scenario):
    if scenario == "open":
        return open_metrics(y, p)
    r = {k: float(v) for k, v in evaluate(y, p, False).items()}
    r["macro_precision"] = float(precision_score(y, p, average="macro", zero_division=0))
    r["macro_recall"] = float(recall_score(y, p, average="macro", zero_division=0))
    return r


def main():
    d, B = Data(), np.load(PRED)
    results, timing = [], []
    for sc in ("closed", "open"):
        tr, te, y = d.split(sc)
        assert np.array_equal(te, B[f"{sc}_row_id"]) and np.array_equal(y[te], B[f"{sc}_y_true"])
        base = dict(scenario=SCEN[sc], n_train=len(tr), n_test=len(te))

        # 기준선
        results.append(dict(base, model="uniform random guess (expected)", source="baseline",
                            accuracy=1 / len(np.unique(y[tr]))))
        for strat in ("most_frequent", "stratified"):
            p = DummyClassifier(strategy=strat, random_state=SEED).fit(d.X[tr], y[tr]).predict(d.X[te])
            label = "always majority class" + (" (unmonitored)" if sc == "open" else "") if strat == "most_frequent" \
                else "random guess with training class ratios"
            results.append(dict(base, model=label, source="baseline", **metrics(y[te], p, sc)))

        for name in MODEL_NAMES:
            ref = B[f"{sc}_{name}"]
            # (a) B팀이 저장한 모델 그대로
            path = MODELS / f"{sc}_{name}.joblib"
            if path.exists():
                p = joblib.load(path).predict(d.X[te])
                results.append(dict(base, model=name, source="partB_saved_model", **metrics(y[te], p, sc),
                                    rows_different_from_partB=int((p != ref).sum())))
            # (b) B팀 설정으로 이 PC에서 다시 학습
            fit_s, pred_s = [], []
            for _ in range(REPEATS):
                m = make_model(name, d.params(sc, name))
                t0 = time.perf_counter(); m.fit(d.X[tr], y[tr]); fit_s.append(time.perf_counter() - t0)
                t0 = time.perf_counter(); p = m.predict(d.X[te]); pred_s.append(time.perf_counter() - t0)
            results.append(dict(base, model=name, source="retrained_on_this_machine", **metrics(y[te], p, sc),
                                rows_different_from_partB=int((p != ref).sum())))
            timing.append(dict(base, model=name, repeats=REPEATS,
                               fit_s_median=statistics.median(fit_s), fit_s_min=min(fit_s), fit_s_max=max(fit_s),
                               predict_s_median=statistics.median(pred_s), predict_s_min=min(pred_s),
                               predict_s_max=max(pred_s),
                               predict_ms_per_trace=1000 * statistics.median(pred_s) / len(te),
                               model_file_MB=path.stat().st_size / 1e6 if path.exists() else ""))
            print(sc, name, "done", flush=True)
    write_csv("01_reproduce/results.csv", results)
    write_csv("01_reproduce/timing.csv", timing)

    ram = ""
    try:  # RAM 크기 (윈도우 전용)
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                       [(n, ctypes.c_ulonglong) for n in ("total", "avail", "a", "b", "c", "d", "e")]
        ms = MS(); ms.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        ram = round(ms.total / 2**30, 1)
    except Exception:
        pass
    env = dict(platform=platform.platform(), processor=platform.processor(), logical_cpus=os.cpu_count(),
               ram_GB=ram, python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
               joblib=joblib.__version__, n_traces=int(len(d.site)), n_monitored=int(d.is_mon.sum()),
               n_unmonitored=int((~d.is_mon).sum()), n_features_used=int(d.X.shape[1]),
               unmon_label=UNMON_LABEL, estimator_jobs={"kNN": -1, "RandomForest": -1, "SVM": None})
    (OUT / "01_reproduce" / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    print(json.dumps(env, indent=2))


if __name__ == "__main__":
    main()
    write_json("01_reproduce", dict(seed=SEED, repeats=REPEATS, models=Data().cfg['models']))
