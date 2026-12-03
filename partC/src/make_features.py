"""실험 0: raw pkl에서 A팀 feature 파일 재생성

A팀 방식 그대로 (01번 노트북 전처리, src/wf_features.py, 03번 노트북 split)
분석 부분은 제외, numpy와 scikit-learn만 필요, 1분 이내

    python partC/src/make_features.py
    python partC/src/make_features.py --data D:/somewhere --out my_features.npz

결과: features_k40_tNone.npz (A팀과 같은 형식)
  X 29,000 x 758, 라벨, subpage, train / test split, selected_idx
  selected_idx는 partB/final_config.json의 50개
"""
import argparse
import csv
import gc
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "partA_final" / "src"))
import wf_features as W  # noqa: E402

SKIP_K, MAX_TIME = 40, None
URL_PER_SITE, TOTAL_URLS = 10, 950
UNMON_LABEL, TEST_SIZE, SEED = -1, 0.2, 42


def preprocess(trace):
    """01번 노트북과 동일: 맨 앞 +0.0 제거, 상대 시간, 방향 +1/-1."""
    v = np.asarray(trace, dtype=np.float64)
    v = v[~((v == 0) & ~np.signbit(v))]
    t = np.abs(v).astype(np.float32)
    d = np.where(np.signbit(v), -1, 1).astype(np.int8)
    if len(t):
        t = t - t[0]
    return t, d


def find_data(arg):
    bases = [REPO, REPO.parent, REPO.parent.parent]
    for folder in ([Path(arg)] if arg else [b / "data" for b in bases] + bases):
        if (folder / "mon_standard.pkl").exists() and (folder / "unmon_standard10.pkl").exists():
            return folder
    sys.exit("mon_standard.pkl / unmon_standard10.pkl not found. Pass --data <folder>.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="folder with the two pkl files")
    ap.add_argument("--out", default=str(REPO / "partA_final" / "outputs" / "features" / "features_k40_tNone.npz"))
    a = ap.parse_args()
    data, out = find_data(a.data), Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    print("data:", data)
    print("out :", out)

    # ---- pkl을 하나씩 읽고 바로 numpy로 변환 (메모리 절약) ----
    t0 = time.time()
    times, dirs, site, subpage, raw_len = [], [], [], [], []
    with open(data / "mon_standard.pkl", "rb") as f:
        mon = pickle.load(f)
    assert set(mon.keys()) == set(range(TOTAL_URLS)), "unexpected keys in mon_standard.pkl"
    for url in range(TOTAL_URLS):
        for tr in mon[url]:
            t, d = preprocess(tr)
            times.append(t); dirs.append(d); raw_len.append(len(tr))
            site.append(url // URL_PER_SITE); subpage.append(url % URL_PER_SITE)
    del mon; gc.collect()
    n_mon = len(times)
    with open(data / "unmon_standard10.pkl", "rb") as f:
        unmon = pickle.load(f)
    for tr in unmon:
        t, d = preprocess(tr)
        times.append(t); dirs.append(d); raw_len.append(len(tr))
        site.append(-1); subpage.append(-1)
    del unmon; gc.collect()
    site, subpage, raw_len = np.array(site), np.array(subpage), np.array(raw_len)
    is_mon = site >= 0
    print(f"loaded {n_mon} monitored + {len(times) - n_mon} unmonitored traces in {time.time() - t0:.0f}s")

    # ---- feature 추출 (A팀 모듈, 앞 40패킷 제거) ----
    t0 = time.time()
    X = W.extract_all(times, dirs, skip_k=SKIP_K, max_time=MAX_TIME)
    names = np.array(W.feature_names("combined"))
    gs = W.group_slices()
    print(f"features {X.shape} {X.dtype} in {time.time() - t0:.0f}s")

    # ---- 공통 split (03번 노트북과 동일) ----
    y_open = np.where(is_mon, site, UNMON_LABEL)
    strata = np.where(is_mon, site * 10 + subpage, -1)
    train_idx, test_idx = train_test_split(np.arange(len(site)), test_size=TEST_SIZE,
                                           stratify=strata, random_state=SEED)
    train_idx.sort(); test_idx.sort()

    # ---- B팀이 고정한 50개 열 ----
    cfg = json.loads((REPO / "partB" / "final_config.json").read_text())
    selected = np.array(cfg["feature_indices"])

    np.savez_compressed(
        out, X=X, feature_names=names, n_stat=len(W.STAT_NAMES),
        group_names=np.array(list(gs)), group_start=np.array([s.start for s in gs.values()]),
        group_stop=np.array([s.stop for s in gs.values()]), selected_idx=selected,
        site=site, y_open=y_open, is_mon=is_mon, subpage=subpage,
        train_idx=train_idx, test_idx=test_idx, skip_k=SKIP_K, max_time=np.nan,
        unmon_label=UNMON_LABEL, seed=SEED)
    print(f"saved {out.name} ({out.stat().st_size / 1e6:.1f} MB)")

    # ---- A, B팀 파일과 일치 여부 확인 ----
    print("\nchecks")
    ok = []

    def check(label, passed, detail=""):
        ok.append(bool(passed))
        print(f"  [{'PASS' if passed else 'FAIL'}] {label} {detail}")

    check("trace counts", n_mon == 19000 and len(site) == 29000, f"({n_mon} + {len(site) - n_mon})")
    check("matrix shape", X.shape == (29000, 758), str(X.shape))
    check("split sizes", len(train_idx) == 23200 and len(test_idx) == 5800)
    check("Part B feature names", names[selected].tolist() == cfg["feature_names"])

    meta_csv = REPO / "partA_final" / "outputs" / "preprocessed" / "meta.csv"
    if meta_csv.exists():
        with open(meta_csv, newline="") as f:
            rows = list(csv.DictReader(f))
        n_pkt = np.array([len(d) for d in dirs])
        check("Part A meta.csv: raw length", np.array_equal(raw_len, [int(r["raw_len"]) for r in rows]))
        check("Part A meta.csv: packets after preprocessing",
              np.array_equal(n_pkt, [int(r["n_packets"]) for r in rows]))
        check("Part A meta.csv: site and subpage",
              np.array_equal(site, [int(r["site"]) for r in rows])
              and np.array_equal(subpage, [int(r["subpage"]) for r in rows]))

    pred = REPO / "partB" / "final_test" / "predictions.npz"
    if pred.exists():
        with np.load(pred) as p:
            check("Part B test rows (open)", np.array_equal(test_idx, p["open_row_id"]))
            check("Part B test rows (closed)", np.array_equal(test_idx[is_mon[test_idx]], p["closed_row_id"]))
            check("Part B test labels", np.array_equal(y_open[test_idx], p["open_y_true"]))
    else:
        print("  [skip] partB/final_test/predictions.npz not found")

    print("\nALL CHECKS PASSED" if all(ok) else "\nSOME CHECKS FAILED: do not use this file yet")


if __name__ == "__main__":
    main()
