"""실험 5: 오류 집계

B팀 test 예측(predictions.npz)에 A팀 meta.csv를 붙여 집계, 학습 없음

결과: outputs/05_error_analysis/
  error_types.csv     결과 유형별 건수 (정답 / 다른 사이트로 혼동 / unmon으로 놓침 / 오탐)
  per_site.csv        사이트별 recall, precision, 오류 건수, 사이트 특성
  confused_pairs.csv  자주 헷갈리는 (정답 사이트 -> 예측 사이트) 쌍
  by_property.csv     trace 특성별 비율 (짧음, 잘림, 길이 사분위, 서브페이지)
  agreement.csv       같은 trace를 맞힌 모델 수
  result.json         설정 + 결과 표 묶음
"""
from collections import Counter

import numpy as np

from common import write_json, MODEL_NAMES, PRED, UNMON_LABEL, load_meta, write_csv

SCEN = ("closed", "open")
TOP_PAIRS = 30


def outcome(y, p):
    """trace별 결과 유형"""
    mon, alarm = y != UNMON_LABEL, p != UNMON_LABEL
    return np.select([mon & (p == y), mon & alarm, mon, alarm],
                     ["monitored: exact site right", "monitored: confused with another site",
                      "monitored: missed as unmonitored", "unmonitored: false alarm (predicted a site)"],
                     "unmonitored: correctly rejected")


def main():
    B, meta = np.load(PRED), load_meta()
    flag = lambda rows, k: np.array([meta[r][k] == "True" for r in rows])
    num = lambda rows, k: np.array([float(meta[r][k]) for r in rows])
    types, per_site, pairs, prop, agree = [], [], [], [], []

    # 사이트 특성 (사이트의 200개 trace 전체 기준)
    site_all = np.array([int(m["site"]) for m in meta])
    site_prop = {s: dict(site_truncated_share=float(np.mean([m["is_truncated"] == "True" for m in meta if int(m["site"]) == s])),
                         site_short_share=float(np.mean([m["is_short"] == "True" for m in meta if int(m["site"]) == s])),
                         site_median_packets=float(np.median([float(m["n_packets"]) for m in meta if int(m["site"]) == s])))
                 for s in range(int(site_all.max()) + 1)}

    for sc in SCEN:
        rows, y = B[f"{sc}_row_id"], B[f"{sc}_y_true"]
        mon = y != UNMON_LABEL
        npk = num(rows, "n_packets")
        quart = np.full(len(y), "", dtype=object)
        for g in (mon, ~mon):
            if g.any():
                edges = np.quantile(npk[g], [0.25, 0.5, 0.75])
                quart[g] = np.array(["Q1 shortest", "Q2", "Q3", "Q4 longest"], dtype=object)[np.searchsorted(edges, npk[g])]
        props = {"is_short (<100 packets)": flag(rows, "is_short").astype(str),
                 "is_truncated (raw length >= 9900)": flag(rows, "is_truncated").astype(str),
                 "length quartile (within group)": quart,
                 "subpage": np.array([meta[r]["subpage"] for r in rows])}
        right = {}
        for name in MODEL_NAMES:
            p = B[f"{sc}_{name}"]
            right[name] = p == y
            out = outcome(y, p)
            for label, n in sorted(Counter(out).items()):
                grp = mon if label.startswith("monitored") else ~mon
                types.append(dict(scenario=sc, model=name, outcome=label, n=n, share_of_group=n / grp.sum()))
            for s in range(95):
                t, pr = y == s, p == s
                per_site.append(dict(scenario=sc, model=name, site=s, n_test=int(t.sum()),
                                     recall=float((t & pr).sum() / t.sum()),
                                     n_predicted_as_site=int(pr.sum()),
                                     precision=float((t & pr).sum() / pr.sum()) if pr.sum() else "",
                                     n_confused_with_other_site=int((t & ~pr & (p != UNMON_LABEL)).sum()),
                                     n_missed_as_unmonitored=int((t & (p == UNMON_LABEL)).sum()),
                                     n_other_sites_predicted_as_this=int((mon & ~t & pr).sum()),
                                     n_unmonitored_predicted_as_this=int((~mon & pr).sum()), **site_prop[s]))
            conf = Counter((int(a), int(b)) for a, b in zip(y, p)
                           if a != b and a != UNMON_LABEL and b != UNMON_LABEL)
            for (a, b), n in conf.most_common(TOP_PAIRS):
                pairs.append(dict(scenario=sc, model=name, true_site=a, predicted_site=b, n=n,
                                  share_of_true_site_test=n / int((y == a).sum())))
            for pname, vals in props.items():
                for grp_name, g in (("monitored", mon), ("unmonitored", ~mon)):
                    if not g.any() or (pname == "subpage" and grp_name == "unmonitored"):
                        continue
                    for v in sorted(set(vals[g])):
                        k = g & (vals == v)
                        row = dict(scenario=sc, model=name, group=grp_name, property=pname, value=v, n=int(k.sum()))
                        if grp_name == "monitored":
                            row["exact_site_rate"] = float((p[k] == y[k]).mean())
                            if sc == "open":
                                row["detection_rate"] = float((p[k] != UNMON_LABEL).mean())
                        else:
                            row["false_alarm_rate"] = float((p[k] != UNMON_LABEL).mean())
                        prop.append(row)
        n_right = sum(right[n].astype(int) for n in MODEL_NAMES)
        for grp_name, g in (("all", np.ones(len(y), bool)), ("monitored", mon), ("unmonitored", ~mon)):
            if g.any():
                agree.append(dict(scenario=sc, group=grp_name, n=int(g.sum()),
                                  **{f"share_{k}_of_3_models_right": float((n_right[g] == k).mean()) for k in (3, 2, 1, 0)},
                                  **{f"share_only_{n}_right": float((right[n] & (n_right == 1))[g].mean()) for n in MODEL_NAMES}))

    write_csv("05_error_analysis/error_types.csv", types)
    write_csv("05_error_analysis/per_site.csv", per_site)
    write_csv("05_error_analysis/confused_pairs.csv", pairs)
    write_csv("05_error_analysis/by_property.csv", prop)
    write_csv("05_error_analysis/agreement.csv", agree)


if __name__ == "__main__":
    main()
    write_json("05_error_analysis", dict(predictions='partB/final_test/predictions.npz', top_pairs=TOP_PAIRS))
