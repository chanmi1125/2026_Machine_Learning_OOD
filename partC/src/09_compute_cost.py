"""실험 9: 세 모델의 연산 비용

B팀 최종 모델과 같은 기종(Apple M5, macOS ARM64)에서 측정
B팀 설정은 kNN, RF만 전체 코어(n_jobs=-1)를 쓰고 SVC는 n_jobs 옵션이 없어 항상 1코어
모든 모델을 1코어(n_jobs=1 + threadpoolctl limits=1)로도 측정해 같은 조건에서 비교

  A. 예측 비용: B팀 저장 모델로 공식 test 일괄 예측 (전체 코어 vs 1코어),
     trace 1개씩 예측할 때의 지연 시간, 모델 크기와 복잡도 (저장 샘플, support vector, 트리 노드 수)
  B. 학습 비용: B팀 하이퍼파라미터로 재학습 (전체 코어 vs 1코어, 3회 중앙값)
  C. 학습 데이터 크기에 따른 변화: open-world train의 1/8, 1/4, 1/2, 전체 (1코어, 층화 추출)

결과: outputs/09_compute_cost/
  inference.csv     A: 일괄 예측 시간, 지연 시간, 모델 크기, 복잡도
  training.csv      B: 학습 시간 (전체 코어 vs 1코어)
  scaling.csv       C: 학습 크기별 시간과 지표
  environment.json  PC 사양, 라이브러리 버전
  result.json       설정 + 결과 표 묶음
"""
import io
import json
import os
import platform
import statistics
import time

import joblib
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from common import MODELS, MODEL_NAMES, OUT, PRED, SEED, Data, make_model, scenario_metrics, write_csv, write_json

REPEATS = 3                 # timing repeats (median reported)
LATENCY_TRACES = 200        # traces predicted one at a time for the latency test
FRACTIONS = [0.125, 0.25, 0.5, 1.0]
SCEN = {"closed": "closed_world", "open": "open_world_multi"}
CORES = os.cpu_count()


def set_jobs(model, n_jobs):
    """Set n_jobs on the estimator (inside a Pipeline if needed); SVC has none."""
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    if "n_jobs" in est.get_params():
        est.set_params(n_jobs=n_jobs)
    return model


def timed(fn, repeats=REPEATS):
    """Run fn repeats times; return (last result, list of wall-clock seconds)."""
    times, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return out, times


def complexity(name, model):
    """Model-specific size measures."""
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    if name == "kNN":
        return dict(stored_training_samples=int(est.n_samples_fit_), complexity_note="stores every training trace")
    if name == "SVM":
        return dict(support_vectors=int(est.n_support_.sum()),
                    support_vector_share=float(est.n_support_.sum() / est.shape_fit_[0]),
                    complexity_note="one-vs-one, kernel evaluated against every support vector")
    nodes = [t.tree_.node_count for t in est.estimators_]
    depth = [t.tree_.max_depth for t in est.estimators_]
    return dict(total_tree_nodes=int(sum(nodes)), mean_tree_depth=float(np.mean(depth)),
                complexity_note=f"{len(nodes)} trees, one root-to-leaf path per tree")


def serialized_mb(model):
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.tell() / 1e6


def inference(d, B):
    rows = []
    for sc in ("closed", "open"):
        tr, te, y = d.split(sc)
        X = d.X[te]
        for name in MODEL_NAMES:
            path = MODELS / f"{sc}_{name}.joblib"
            model = joblib.load(path)
            pred = model.predict(X)
            same = int((pred != B[f"{sc}_{name}"]).sum())
            row = dict(scenario=SCEN[sc], model=name, n_train=len(tr), n_test=len(te),
                       rows_different_from_partB=same)

            set_jobs(model, -1)
            _, t_all = timed(lambda: model.predict(X))
            set_jobs(model, 1)
            with threadpool_limits(limits=1):
                _, t_one = timed(lambda: model.predict(X))
                # single-trace latency: one call per trace
                lat = []
                for i in range(LATENCY_TRACES):
                    xi = X[i:i + 1]
                    t0 = time.perf_counter()
                    model.predict(xi)
                    lat.append(time.perf_counter() - t0)
            row.update(
                predict_s_all_cores=statistics.median(t_all),
                predict_s_one_core=statistics.median(t_one),
                predict_ms_per_trace_batch_one_core=1000 * statistics.median(t_one) / len(te),
                latency_ms_single_trace_median=1000 * statistics.median(lat),
                latency_ms_single_trace_p95=1000 * float(np.percentile(lat, 95)),
                model_file_MB=path.stat().st_size / 1e6,
                **complexity(name, model),
                **{f"test_{k}": v for k, v in scenario_metrics(y[te], pred, sc).items()},
            )
            rows.append(row)
            print("inference", sc, name, f"diff={same}", flush=True)
    write_csv("09_compute_cost/inference.csv", rows)


def training(d):
    rows = []
    for sc in ("closed", "open"):
        tr, te, y = d.split(sc)
        for name in MODEL_NAMES:
            params = d.params(sc, name)
            m_all = lambda: set_jobs(make_model(name, params), -1).fit(d.X[tr], y[tr])
            _, t_all = timed(m_all)

            def m_one():
                with threadpool_limits(limits=1):
                    return set_jobs(make_model(name, params), 1).fit(d.X[tr], y[tr])
            _, t_one = timed(m_one)
            rows.append(dict(scenario=SCEN[sc], model=name, n_train=len(tr), repeats=REPEATS,
                             fit_s_all_cores=statistics.median(t_all), fit_s_all_cores_min=min(t_all),
                             fit_s_all_cores_max=max(t_all),
                             fit_s_one_core=statistics.median(t_one), fit_s_one_core_min=min(t_one),
                             fit_s_one_core_max=max(t_one),
                             parallel_speedup=statistics.median(t_one) / statistics.median(t_all)))
            print("training", sc, name, f"all={statistics.median(t_all):.2f}s one={statistics.median(t_one):.2f}s",
                  flush=True)
    write_csv("09_compute_cost/training.csv", rows)


def scaling(d):
    rows = []
    tr_full, te, y = d.split("open")
    for frac in FRACTIONS:
        tr = tr_full if frac == 1.0 else train_test_split(
            tr_full, train_size=frac, stratify=y[tr_full], random_state=SEED)[0]
        for name in MODEL_NAMES:
            with threadpool_limits(limits=1):
                m = set_jobs(make_model(name, d.params("open", name)), 1)
                t0 = time.perf_counter(); m.fit(d.X[tr], y[tr]); fit_s = time.perf_counter() - t0
                t0 = time.perf_counter(); p = m.predict(d.X[te]); pred_s = time.perf_counter() - t0
            rows.append(dict(scenario=SCEN["open"], model=name, train_fraction=frac, n_train=len(tr),
                             n_test=len(te), fit_s_one_core=fit_s, predict_s_one_core=pred_s,
                             predict_ms_per_trace_one_core=1000 * pred_s / len(te),
                             model_MB=serialized_mb(m), **complexity(name, m),
                             **scenario_metrics(y[te], p, "open")))
            print("scaling", frac, name, f"fit={fit_s:.2f}s predict={pred_s:.2f}s", flush=True)
    write_csv("09_compute_cost/scaling.csv", rows)


def main():
    d, B = Data(), np.load(PRED)
    inference(d, B)
    training(d)
    scaling(d)
    env = dict(platform=platform.platform(), machine=platform.machine(), logical_cpus=CORES,
               python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
               joblib=joblib.__version__, n_features_used=int(d.X.shape[1]),
               one_core_mode="n_jobs=1 and threadpoolctl limits=1 (BLAS / OpenMP)",
               all_cores_mode="n_jobs=-1 for k-NN and RF; SVC has no n_jobs and always runs on one core")
    (OUT / "09_compute_cost" / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    print(json.dumps(env, indent=2))


if __name__ == "__main__":
    main()
    write_json("09_compute_cost", dict(seed=SEED, repeats=REPEATS, latency_traces=LATENCY_TRACES,
                                       train_fractions=FRACTIONS, models=Data().cfg["models"]))
