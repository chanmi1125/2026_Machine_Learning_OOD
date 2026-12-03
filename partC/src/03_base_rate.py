"""실험 3: 실제 비율에서의 precision (학습 없이 계산만)

test는 monitored가 65.5% (3,800 / 5,800)지만 실제 트래픽에서는 monitored 방문이 훨씬 드묾
monitored 비율을 pi로 두면
  precision_detect     = D*pi / (D*pi + FPR*(1-pi))     사이트로 예측한 것 중 실제 monitored 비율
  precision_exact_site = TPR*pi / (D*pi + FPR*(1-pi))   사이트까지 정확히 맞은 비율 (B팀 정의)
D = 탐지율, TPR = 정확한 사이트 기준, FPR = B팀과 동일

계산 지점: 모델의 원래 판정(기준 0) + 실험 2에서 FPR을 낮춘 지점 2개
FPR을 낮춘 지점은 test 곡선에서 읽은 값이라 기준을 옮기면 이렇게 된다는 설명용 (튜닝한 설정 아님)

입력: outputs/02_curves/curve_points.csv, fixed_fpr.csv (02_curves.py 먼저 실행)
결과: outputs/03_base_rate/
  base_rate.csv     모델 x 지점 x monitored 비율별 precision, 방문 10,000건당 경보 수
  result.json       설정 + 결과 표 묶음
"""
import csv

from common import write_json, OUT, write_csv

PI = [0.6552, 0.5, 0.2, 0.1, 0.05, 0.01, 0.001, 0.0001]
VISITS = 10000


def read(name):
    with open(OUT / name, newline="") as f:
        return list(csv.DictReader(f))


def main():
    points = [(r["model"], "model's own decision", r) for r in read("02_curves/curve_points.csv")
              if r["is_model_own_point"] == "1"]
    points += [(r["model"], f"threshold moved to FPR <= {float(r['target_FPR']):g}", r)
               for r in read("02_curves/fixed_fpr.csv") if r["FPR"] and float(r["target_FPR"]) in (0.001, 0.01)]
    rows = []
    for model, label, r in points:
        D, T, F = float(r["detection_rate"]), float(r["TPR_exact_site"]), float(r["FPR"])
        for pi in PI:
            alarms = D * pi + F * (1 - pi)
            rows.append(dict(model=model, operating_point=label, monitored_share=pi,
                             detection_rate=D, TPR_exact_site=T, FPR=F,
                             precision_detect=D * pi / alarms, precision_exact_site=T * pi / alarms,
                             per_10000_visits_monitored=VISITS * pi,
                             per_10000_visits_alarms=VISITS * alarms,
                             per_10000_visits_true_alarms=VISITS * D * pi,
                             per_10000_visits_exact_site_right=VISITS * T * pi,
                             per_10000_visits_false_alarms=VISITS * F * (1 - pi),
                             per_10000_visits_missed_monitored=VISITS * (1 - D) * pi))
    write_csv("03_base_rate/base_rate.csv", rows)


if __name__ == "__main__":
    main()
    write_json("03_base_rate", dict(monitored_share=PI, visits=VISITS))
