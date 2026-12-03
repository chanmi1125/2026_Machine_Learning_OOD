"""C팀 공통 코드: 경로, 데이터 불러오기, CSV / JSON 저장

모델과 지표 함수는 B팀 wf_models.py 그대로 사용
(TPR, FPR 정의가 B팀과 달라지면 안 되므로 새로 작성하지 않음)
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "partB" / "src"))
from wf_models import UNMON_LABEL, evaluate, make_model  # noqa: E402,F401

NPZ = REPO / "partA_final" / "outputs" / "features" / "features_k40_tNone.npz"
META = REPO / "partA_final" / "outputs" / "preprocessed" / "meta.csv"
CFG = REPO / "partB" / "final_config.json"
PRED = REPO / "partB" / "final_test" / "predictions.npz"
MODELS = REPO / "partB" / "final_test" / "models"
OUT = REPO / "partC" / "outputs"
MODEL_NAMES = ["kNN", "RandomForest", "SVM"]
SEED = 42
T0 = time.time()


class Data:
    """A팀 feature (B팀이 고정한 50개 열), 라벨, 공식 split"""

    def __init__(self):
        self.cfg = json.loads(CFG.read_text())
        with np.load(NPZ) as z:
            self.X = np.ascontiguousarray(z["X"][:, self.cfg["feature_indices"]])
            self.site, self.y_open = z["site"], z["y_open"]
            self.is_mon, self.subpage = z["is_mon"], z["subpage"]
            self.train, self.test = z["train_idx"], z["test_idx"]

    def split(self, scenario):
        """시나리오('closed' / 'open')별 공식 (train 행, test 행, 라벨)"""
        if scenario == "open":
            return self.train, self.test, self.y_open
        return self.train[self.is_mon[self.train]], self.test[self.is_mon[self.test]], self.site

    def params(self, scenario, name):
        return self.cfg["models"][scenario][name]


def load_meta():
    """A팀 meta.csv, i번째 줄 = feature 행렬 i번째 행"""
    with open(META, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    (OUT / name).parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote outputs/{name} ({len(rows)} rows)", flush=True)


def open_metrics(y_true, y_pred):
    """B팀 지표 + 탐지 기준 지표 (monitored 여부만 판단)

    TPR / precision : 사이트까지 정확히 맞아야 정답 (A, B팀 정의)
    detection_rate  : monitored trace 중 어떤 사이트로든 예측된 비율
    precision_detect: 사이트로 예측한 것 중 monitored 비율
    """
    r = evaluate(y_true, y_pred, True)
    mon, alarm = y_true != UNMON_LABEL, y_pred != UNMON_LABEL
    r["detection_rate"] = float(np.sum(mon & alarm) / mon.sum())
    r["precision_detect"] = float(np.sum(mon & alarm) / max(alarm.sum(), 1))
    return {k: float(v) for k, v in r.items()}


def summarize(rows, keys, skip=("seed", "fold")):
    """keys가 같은 행끼리 묶어 숫자 열마다 평균 / 표준편차 / 최소 / 최대 계산"""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for key, rs in groups.items():
        row = dict(zip(keys, key), n_runs=len(rs))
        for col in rs[0]:
            if col in keys or col in skip or not isinstance(rs[0][col], (int, float)):
                continue
            v = np.array([r[col] for r in rs], dtype=float)
            row.update({f"{col}_mean": v.mean(), f"{col}_std": v.std(), f"{col}_min": v.min(), f"{col}_max": v.max()})
        out.append(row)
    return out


def scenario_metrics(y_true, y_pred, scenario):
    """open은 B팀 지표 + 탐지 기준, closed는 accuracy와 macro-F1"""
    if scenario == "open":
        return open_metrics(y_true, y_pred)
    return {k: float(v) for k, v in evaluate(y_true, y_pred, False).items()}


def write_json(folder, settings):
    """실험 설정과 결과 표를 result.json 하나로 저장 (300행 넘는 표는 CSV 이름과 행 수만 기록)"""
    def conv(v):
        try:
            f = float(v)
            return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f
        except ValueError:
            return v
    tables, large = {}, {}
    for p in sorted((OUT / folder).glob("*.csv")):
        with open(p, newline="") as f:
            rows = [{k: conv(v) for k, v in r.items() if v != ""} for r in csv.DictReader(f)]
        if len(rows) <= 300:
            tables[p.name] = rows
        else:
            large[p.name] = len(rows)
    out = dict(experiment=folder, settings=settings, elapsed_s=round(time.time() - T0, 1),
               tables=tables, csv_only_tables_n_rows=large)
    (OUT / folder / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote outputs/{folder}/result.json", flush=True)
