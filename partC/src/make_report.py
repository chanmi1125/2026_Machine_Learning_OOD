"""outputs/ 아래 CSV를 읽어 실험 폴더마다 report.html, outputs/에 index.html 생성

    python partC/src/make_report.py

그래프는 결과를 빨리 훑어보기 위한 용도 (발표용 그림 아님)
"""
import csv
import html
import json
import re
from datetime import date

from common import OUT

MODELS = ["kNN", "RandomForest", "SVM"]
LABEL = {"kNN": "k-NN", "RandomForest": "Random Forest", "SVM": "SVM"}
SCEN = {"closed": "Closed", "open": "Open", "closed_world": "Closed", "open_world_multi": "Open"}
FOLDER = {"1": "01_reproduce", "2": "02_curves", "3": "03_base_rate", "4": "04_unseen_subpage",
          "5": "05_error_analysis", "6": "06_learning_curve", "7": "07_unmon_training", "8": "08_num_sites"}


def read(name):
    p = OUT / name
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def pct(v, digits=1):
    return "" if v in ("", None) else f"{100 * float(v):.{digits}f}%"


def num(v, digits=2):
    return "" if v in ("", None) else f"{float(v):.{digits}f}"


def table(header, rows, note=""):
    """rows는 리스트의 리스트, 숫자로 시작하는 칸은 오른쪽 정렬"""
    def cell(c):
        s = str(c)
        cls = ' class="n"' if s[:1].isdigit() or s[:1] in "-+±" else ""
        return f"<td{cls}>{html.escape(s)}</td>"
    out = ['<div class="tw"><table><thead><tr>' + "".join(f"<th>{html.escape(h)}</th>" for h in header) + "</tr></thead><tbody>"]
    out += ["<tr>" + "".join(cell(c) for c in r) + "</tr>" for r in rows]
    out.append("</tbody></table></div>")
    if note:
        out.append(f'<p class="note">{note}</p>')
    return "".join(out)


def chart(title, series, xlabel, ylabel, xticks=None, xmax=1.0, ymin=0.0, ymax=1.0, marks=None, markers=True):
    """선 그래프 (inline SVG)

    series: {모델: [(x, y), ...]}, xticks(라벨 리스트)를 주면 x는 0..n-1 순서형 축,
    없으면 [0, xmax] 연속 축, marks: {모델: (x, y, 설명)} 고리 표시 점
    """
    W, H, L, R, T, B = 560, 320, 52, 104, 16, 44
    pw, ph = W - L - R, H - T - B
    n = len(xticks) if xticks else None
    X = (lambda x: L + pw * (x / (n - 1) if n > 1 else 0.5)) if xticks else (lambda x: L + pw * x / xmax)
    Y = lambda y: T + ph * (1 - (y - ymin) / (ymax - ymin))
    s = [f'<figure><figcaption>{html.escape(title)}</figcaption>',
         '<div class="legend">' + "".join(f'<span><i class="sw c{MODELS.index(m) + 1}"></i>{LABEL[m]}</span>' for m in series) + "</div>",
         f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">']
    for i in range(6):                                           # y축 눈금
        v = ymin + (ymax - ymin) * i / 5
        s.append(f'<line class="grid" x1="{L}" x2="{L + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                 f'<text class="tick" x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{100 * v:.0f}%</text>')
    if xticks:
        for i, t in enumerate(xticks):
            s.append(f'<text class="tick" x="{X(i):.1f}" y="{T + ph + 16}" text-anchor="middle">{html.escape(str(t))}</text>')
    else:
        for i in range(6):
            v = xmax * i / 5
            s.append(f'<text class="tick" x="{X(v):.1f}" y="{T + ph + 16}" text-anchor="middle">{100 * v:g}%</text>')
    s.append(f'<line class="axis" x1="{L}" x2="{L + pw}" y1="{T + ph}" y2="{T + ph}"/>'
             f'<text class="lab" x="{L + pw / 2}" y="{H - 6}" text-anchor="middle">{html.escape(xlabel)}</text>'
             f'<text class="lab" transform="translate(13 {T + ph / 2}) rotate(-90)" text-anchor="middle">{html.escape(ylabel)}</text>')
    ends = []
    for m, pts in series.items():
        c = MODELS.index(m) + 1
        pts = [(x, min(max(y, ymin), ymax)) for x, y in pts if xticks or x <= xmax]
        if not pts:
            continue
        s.append(f'<polyline class="ln c{c}" points="' + " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in pts) + '"/>')
        if markers:
            for x, y in pts:
                tip = f"{LABEL[m]}: {100 * y:.1f}%" + (f" ({xticks[int(x)]})" if xticks else "")
                s.append(f'<circle class="pt c{c}" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4"><title>{html.escape(tip)}</title></circle>')
        ends.append([Y(pts[-1][1]), m, c])
    ends.sort()
    for i in range(1, len(ends)):                                # 끝 라벨이 겹치지 않게 13px 간격
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 13)
    for y, m, c in ends:
        s.append(f'<text class="end" x="{L + pw + 8}" y="{y + 4:.1f}">{LABEL[m]}</text>')
    for m, (x, y, text) in (marks or {}).items():
        if x <= xmax:
            c = MODELS.index(m) + 1
            s.append(f'<circle class="own c{c}" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="6"><title>{html.escape(text)}</title></circle>')
    s.append("</svg></figure>")
    return "".join(s)


def thin(pts, n=400):
    step = max(1, len(pts) // n)
    return pts[::step] + [pts[-1]]


def by(rows, **kv):
    return [r for r in rows if all(r[k] == v for k, v in kv.items())]


def ms(r, col, digits=1):
    """summary 행에서 '평균 ± 표준편차' 칸 생성"""
    if f"{col}_mean" not in r or r[f"{col}_mean"] == "":
        return ""
    return f"{100 * float(r[f'{col}_mean']):.{digits}f} ± {100 * float(r[f'{col}_std']):.{digits}f}"


# 실험별 안내: 목적 / 방법 / 보는 법 (report.html 맨 위와 index.html에 표시)
GUIDE = {
    "1": ("B팀 결과를 그대로 다시 만들 수 있는지 확인, 비교용 기준선 마련",
          "B팀 저장 모델 불러오기 + 이 PC에서 같은 설정으로 재학습 (5회) + 기준선 3종",
          "'B팀 저장 모델 (공식)' 행이 발표에 쓸 수치 / 'B팀과 다른 예측 수'가 0이면 B팀 예측과 완전 일치 / "
          "기준선 행과 비교하면 모델이 얼마나 나은지 확인 가능"),
    "2": ("세 모델을 같은 FPR에서 비교 (B팀 결과표는 모델마다 FPR이 달라 직접 비교가 어려움), 수업에서 지정한 ROC / PR 곡선 확보",
          "모델의 확신도 점수에 기준을 두고 그 기준을 움직이며 TPR, FPR, precision 계산",
          "곡선이 왼쪽 위에 가까울수록 좋은 모델 / 고리 표시는 B팀 결과표의 지점 / "
          "'같은 FPR에서의 비교' 표는 한 줄이 같은 FPR이므로 가로로 비교 / "
          "SVM의 decision 값은 확신도로 쓰기에 거친 점수라 낮은 FPR 구간의 SVM 값은 모델 한계가 아니라 점수 한계일 가능성"),
    "3": ("test에서 나온 precision이 실제 환경에서도 유지되는지 확인 (공지의 'precision / recall을 실제 utility와 연결')",
          "TPR과 FPR은 그대로 두고 monitored 방문 비율만 바꿔 공식으로 precision 재계산",
          "그래프 오른쪽으로 갈수록 monitored 방문이 드문 상황 / 표의 각 칸은 그 비율에서 '경보 중 정확한 사이트 비율' / "
          "65.5% 열이 test 그대로의 값"),
    "4": ("학습하지 않은 페이지에서도 사이트를 맞히는지 확인 (공식 test는 학습한 페이지의 재방문만 측정)",
          "사이트마다 서브페이지 2개를 통째로 빼고 test하는 5-fold, 같은 크기의 일반 5-fold를 대조군으로 사용",
          "'본 서브페이지'와 '처음 보는' 열의 차이가 서브페이지 효과 / ± 뒤 숫자는 fold 간 흔들림 / "
          "대조군 값이 공식 결과와 비슷하면 5-fold 설정이 정상 / "
          "처음 보는 쪽은 fold 간 흔들림이 약 7pp라 모델 간 1~2pp 차이는 해석 대상 아님"),
    "5": ("어떤 종류의 오류가 어디서 나는지 집계 ('왜 이런 결과인가'를 설명할 재료)",
          "B팀 test 예측과 trace 정보 (길이, 잘림 여부, 서브페이지)를 붙여 유형별, 사이트별, 특성별로 집계",
          "오류 유형 표에서 monitored의 실패가 '다른 사이트로 혼동'인지 'unmon으로 놓침'인지 구분 / "
          "사이트 표에서 closed와 open의 recall 비교 / 특성별 표에서 짧거나 잘린 trace의 비율 확인"),
    "6": ("학습 데이터를 더 모으면 성능이 오르는지, train과 test 점수 차이가 얼마나 되는지 확인",
          "사이트당 학습 trace 수를 10 ~ 160으로 바꿔 학습, test는 고정",
          "선이 오른쪽 끝에서도 계속 오르면 데이터 추가 여지 있음 / train accuracy와 test accuracy의 간격이 일반화 차이"),
    "7": ("unmonitored 학습량이 TPR과 FPR의 균형을 어떻게 바꾸는지 확인 (공식 설정은 unmon이 사이트당 trace의 50배)",
          "monitored 학습 데이터는 고정, unmon 학습 trace 수만 0 ~ 8,000으로 변경, class_weight='balanced'도 추가 실행",
          "그래프 오른쪽으로 갈수록 unmon 학습량 증가 / TPR 그래프와 FPR 그래프를 나란히 비교 / 8,000이 공식 설정"),
    "8": ("감시 대상 사이트가 늘어날 때 난이도가 얼마나 오르는지 확인",
          "95개 중 N개 사이트를 무작위로 골라 학습과 평가 (N마다 5회)",
          "Closed는 accuracy로 비교 / Open은 N에 따라 test 구성이 달라지므로 accuracy 대신 TPR, FPR로 비교 / 95가 공식 설정 / "
          "unmon 학습은 8,000개로 고정이라 N이 작을수록 unmon 비중이 큼, open FPR 변화에는 이 비중 변화가 섞여 있음"),
}


def key_numbers():
    """실험별 주요 숫자 (CSV에서 바로 계산), 아직 안 돌린 실험은 빈 리스트"""
    K = {k: [] for k in FOLDER}
    P = lambda v: f"{100 * float(v):.1f}%"
    each = lambda f: ", ".join(f"{LABEL[m]} {f(m)}" for m in MODELS)

    r = [x for x in read("01_reproduce/results.csv") if x["source"] == "partB_saved_model"]
    if r:
        g = lambda sc, m, c: P(by(r, scenario=sc, model=m)[0][c])
        K["1"] = [f"B팀 저장 모델 6개와 B팀 예측의 차이: 합계 {sum(int(x['rows_different_from_partB']) for x in r)}건",
                  "Closed accuracy: " + each(lambda m: g("closed_world", m, "accuracy")) + " (무작위 추측 1.05%)",
                  "Open TPR / FPR: " + each(lambda m: g("open_world_multi", m, "TPR") + " / " + g("open_world_multi", m, "FPR"))]
    s, fx = read("02_curves/summary.csv"), read("02_curves/fixed_fpr.csv")
    if s:
        K["2"] = ["ROC AUC (탐지 기준): " + each(lambda m: f"{float(by(s, model=m)[0]['detection_roc_auc']):.3f}"),
                  "FPR 1%에서의 TPR: " + each(lambda m: P(by(fx, model=m, target_FPR='0.01')[0]["TPR_exact_site"])),
                  "FPR 10%에서의 TPR: " + each(lambda m: P(by(fx, model=m, target_FPR='0.1')[0]["TPR_exact_site"]))]
    b = by(read("03_base_rate/base_rate.csv"), operating_point="model's own decision")
    if b:
        g = lambda m, pi: P(by(b, model=m, monitored_share=pi)[0]["precision_exact_site"])
        K["3"] = ["Precision (정확한 사이트), monitored 비율 65.5% → 10% → 1%",
                  each(lambda m: f"{g(m, '0.6552')} → {g(m, '0.1')} → {g(m, '0.01')}")]
    sp = read("04_unseen_subpage/summary.csv")
    if sp:
        g = lambda sch, sc, m, c: P(by(sp, scheme=sch, scenario=sc, model=m)[0][f"{c}_mean"])
        K["4"] = ["Closed accuracy, 본 서브페이지 → 처음 보는 서브페이지: "
                  + each(lambda m: f"{g('seen_subpage_control', 'closed', m, 'accuracy')} → {g('unseen_subpage', 'closed', m, 'accuracy')}"),
                  "Open TPR: " + each(lambda m: f"{g('seen_subpage_control', 'open', m, 'TPR')} → {g('unseen_subpage', 'open', m, 'TPR')}"),
                  "Open FPR: " + each(lambda m: f"{g('seen_subpage_control', 'open', m, 'FPR')} → {g('unseen_subpage', 'open', m, 'FPR')}")]
    et = by(read("05_error_analysis/error_types.csv"), scenario="open")
    if et:
        g = lambda m, o: P(next(x for x in et if x["model"] == m and x["outcome"].startswith(o))["share_of_group"])
        K["5"] = ["Open에서 monitored trace의 실패, 다른 사이트로 혼동 / unmon으로 놓침: "
                  + each(lambda m: g(m, "monitored: confused") + " / " + g(m, "monitored: missed")),
                  "Unmonitored trace 오탐: " + each(lambda m: g(m, "unmonitored: false alarm"))]
    lc = by(read("06_learning_curve/summary.csv"), scenario="closed")
    if lc:
        g = lambda m, n, c: P(by(lc, model=m, train_traces_per_site=n)[0][f"{c}_mean"])
        K["6"] = ["Closed test accuracy, 사이트당 학습 trace 10 → 40 → 160: " + each(lambda m: f"{g(m, '10', 'accuracy')} → {g(m, '40', 'accuracy')} → {g(m, '160', 'accuracy')}"),
                  "사이트당 160일 때 train accuracy: " + each(lambda m: g(m, "160", "train_accuracy"))]
    um = by(read("07_unmon_training/summary.csv"), variant="default")
    if um:
        g = lambda m, n, c: P(by(um, model=m, n_train_unmonitored=n)[0][f"{c}_mean"])
        K["7"] = ["FPR, unmon 학습 0 → 160 → 1,000 → 8,000: " + each(lambda m: " → ".join(g(m, n, "FPR") for n in ("0", "160", "1000", "8000"))),
                  "TPR, unmon 학습 0 → 160 → 1,000 → 8,000: " + each(lambda m: " → ".join(g(m, n, "TPR") for n in ("0", "160", "1000", "8000")))]
    ns = read("08_num_sites/summary.csv")
    if ns:
        g = lambda sc, m, n, c: P(by(ns, scenario=sc, model=m, n_sites=n)[0][f"{c}_mean"])
        K["8"] = ["Closed accuracy, 사이트 10 → 50 → 95개: " + each(lambda m: " → ".join(g("closed", m, n, "accuracy") for n in ("10", "50", "95"))),
                  "Open TPR, 사이트 10 → 50 → 95개: " + each(lambda m: " → ".join(g("open", m, n, "TPR") for n in ("10", "50", "95")))]
    return K


def guide_html(k, keys):
    why, how, look = GUIDE[k]
    li = "".join(f"<li>{html.escape(x)}</li>" for x in keys[k])
    return ('<div class="guide"><dl>'
            f"<dt>목적</dt><dd>{html.escape(why)}</dd><dt>방법</dt><dd>{html.escape(how)}</dd>"
            f"<dt>보는 법</dt><dd>{'<br>'.join(html.escape(x) for x in look.split(' / '))}</dd>"
            + (f"<dt>주요 숫자</dt><dd><ul>{li}</ul></dd>" if li else "") + "</dl></div>")


def main():
    S = []
    add = S.append

    # ------------------------------------------------------------------ 1
    res, tim = read("01_reproduce/results.csv"), read("01_reproduce/timing.csv")
    env_p = OUT / "01_reproduce" / "environment.json"
    env = json.loads(env_p.read_text()) if env_p.exists() else {}
    if res:
        add('<section id="e1"><h2>1. 재현, 통합 결과표, 기준선</h2>'
            "<p>B팀 저장 모델을 그대로 불러온 결과, 이 PC에서 같은 설정으로 다시 학습한 결과, 기준선을 한 표에 정리<br>"
            "공식 수치는 <b>B팀 저장 모델</b> 행 (B팀 results.csv와 동일)</p>")
        src = {"baseline": "기준선", "partB_saved_model": "B팀 저장 모델 (공식)", "retrained_on_this_machine": "이 PC에서 재학습"}
        base = {"uniform random guess (expected)": "무작위 추측 (기댓값)", "always majority class": "전부 다수 클래스로 예측",
                "always majority class (unmonitored)": "전부 unmonitored로 예측", "random guess with training class ratios": "학습 비율대로 무작위 예측"}
        add(table(["시나리오", "모델", "출처", "Accuracy", "Macro-F1", "TPR (정확한 사이트)", "FPR", "Precision (정확한 사이트)",
                   "탐지율", "Precision (탐지)", "B팀과 다른 예측 수"],
                  [[SCEN[r["scenario"]], LABEL.get(r["model"], base.get(r["model"], r["model"])), src[r["source"]], pct(r["accuracy"], 2),
                    pct(r.get("macro_f1"), 2), pct(r.get("TPR"), 2), pct(r.get("FPR"), 2), pct(r.get("precision"), 2),
                    pct(r.get("detection_rate"), 2), pct(r.get("precision_detect"), 2),
                    r.get("rows_different_from_partB", "")] for r in res],
                  "탐지율 = monitored trace 중 어떤 사이트로든 예측된 비율<br>Precision (탐지) = 사이트로 예측한 것 중 실제 monitored 비율<br>"
                  "Closed의 macro precision / recall은 CSV 참고"))
        add("<h3>연산 비용 (이 PC, 5회 반복 중앙값)</h3>")
        add(table(["시나리오", "모델", "학습 (초)", "예측 (초)", "trace 1개당 예측 (ms)", "모델 파일 (MB)"],
                  [[SCEN[r["scenario"]], LABEL[r["model"]], num(r["fit_s_median"]), num(r["predict_s_median"]),
                    num(r["predict_ms_per_trace"], 3), num(r["model_file_MB"], 1)] for r in tim],
                  "k-NN과 RF는 n_jobs=-1 (16 스레드), SVM은 단일 스레드"))
        add("</section>")

    # ------------------------------------------------------------------ 2
    pts, summ, fx, topk = (read(f"02_curves/{n}.csv") for n in ("curve_points", "summary", "fixed_fpr", "topk"))
    if pts:
        add('<section id="e2"><h2>2. ROC / Precision-Recall 곡선 (open-world)</h2>'
            "<p>96-class 모델 하나의 확신도 점수에 기준을 두고, 기준보다 크면 가장 유력한 사이트, 아니면 unmonitored로 판정<br>"
            "기준을 움직여 그린 곡선 (별도 binary 모델 없음)<br>고리 표시 = 모델의 원래 판정 지점 (B팀 결과표의 값)</p>")
        own = {r["model"]: r for r in pts if r["is_model_own_point"] == "1"}
        f = lambda m, a, b: thin([(float(r[a]), float(r[b])) for r in by(pts, model=m)])
        mk = lambda a, b: {m: (float(r[a]), float(r[b]), f"{LABEL[m]} 원래 판정: FPR {pct(r['FPR'])}, {pct(r[b])}") for m, r in own.items()}
        add('<div class="grid2">')
        add(chart("ROC, 탐지 기준 (monitored 여부)", {m: [(0, 0)] + f(m, "FPR", "detection_rate") for m in MODELS},
                  "FPR", "탐지율", marks=mk("FPR", "detection_rate"), markers=False))
        add(chart("정확한 사이트 기준 TPR 대 FPR", {m: [(0, 0)] + f(m, "FPR", "TPR_exact_site") for m in MODELS},
                  "FPR", "TPR (정확한 사이트)", marks=mk("FPR", "TPR_exact_site"), markers=False))
        add(chart("낮은 FPR 구간 확대 (FPR 10% 이하)", {m: [(0, 0)] + [(float(r["FPR"]), float(r["TPR_exact_site"])) for r in by(pts, model=m) if float(r["FPR"]) <= 0.1] for m in MODELS},
                  "FPR", "TPR (정확한 사이트)", xmax=0.1, marks=mk("FPR", "TPR_exact_site"), markers=False))
        add(chart("Precision-Recall, 탐지 기준 (test의 monitored 비율 65.5%)",
                  {m: thin([(float(r["detection_rate"]), float(r["precision_detect"])) for r in by(pts, model=m)]) for m in MODELS},
                  "Recall (탐지율)", "Precision (탐지)", ymin=0.5, marks=mk("detection_rate", "precision_detect"), markers=False))
        add("</div>")
        add(table(["모델", "ROC AUC (탐지 기준)", "Average precision (탐지 기준)", "기준 0에서 B팀 예측과 일치", "모두 경보로 볼 때 TPR 상한"],
                  [[LABEL[r["model"]], num(r["detection_roc_auc"], 4), num(r["detection_average_precision"], 4),
                    f"{r['rows_agree_with_partB_at_threshold_0']} / {r['n_test']}",
                    pct(r["max_exact_site_TPR_when_everything_is_an_alarm"])] for r in summ],
                  "AUC는 탐지 기준으로만 계산<br>정확한 사이트 기준 곡선은 다른 사이트로 틀린 trace가 끝까지 정답이 되지 않아 오른쪽 위 끝에 닿지 않음 "
                  "(면적이 표준 AUC가 아님, 마지막 열이 그 상한)<br>점수 단위가 모델마다 달라 점수끼리는 비교 불가, 곡선끼리만 비교 가능"))
        add("<h3>같은 FPR에서의 비교</h3>")
        tg = list(dict.fromkeys(r["target_FPR"] for r in fx))
        add(table(["FPR 상한"] + [f"{LABEL[m]}: {c}" for m in MODELS for c in ("TPR", "탐지율", "Precision")],
                  [[pct(t, 2)] + [pct(v) for m in MODELS for r in by(fx, model=m, target_FPR=t)
                                  for v in (r["TPR_exact_site"], r["detection_rate"], r["precision_exact_site"])] for t in tg],
                  "TPR과 Precision은 정확한 사이트 기준<br>test 곡선에서 읽은 지점이라 기준을 옮겼을 때의 변화를 보여주는 설명용 (선택한 설정 아님)"))
        add("<h3>Top-k 정확도 (monitored test trace 중 정답 사이트가 상위 k개 안에 든 비율)</h3>")
        add(table(["시나리오", "모델", "Top-1", "Top-2", "Top-3", "Top-5", "Top-10"],
                  [[SCEN[r["scenario"]], LABEL[r["model"]]] + [pct(r[f"top{k}"]) for k in (1, 2, 3, 5, 10)] for r in topk],
                  "Open은 unmonitored 포함 96개 클래스 순위 기준<br>k-NN (k=1)은 순위 점수가 없어 제외<br>"
                  "SVM closed의 Top-1은 decision_function 순위 기준이라 predict 정확도와 소수 둘째 자리에서 차이 가능"))
        add("</section>")

    # ------------------------------------------------------------------ 3
    br = read("03_base_rate/base_rate.csv")
    if br:
        add('<section id="e3"><h2>3. 실제 비율에서의 precision</h2>'
            "<p>test의 monitored 비율은 65.5%<br>실제 트래픽에서 monitored 방문 비율이 달라질 때의 precision을 공식으로 계산 (재학습 없음)</p>")
        own_label = "model's own decision"
        pis = list(dict.fromkeys(r["monitored_share"] for r in br))
        ticks = [f"{100 * float(p):g}%" for p in pis]
        add('<div class="grid2">')
        for col, name in (("precision_exact_site", "Precision (정확한 사이트)"), ("precision_detect", "Precision (탐지)")):
            add(chart(f"{name}, 모델의 원래 판정 지점",
                      {m: [(i, float(r[col])) for i, r in enumerate(by(br, model=m, operating_point=own_label))] for m in MODELS},
                      "실제 트래픽 중 monitored 비율", name, xticks=ticks))
        add("</div>")
        ops = list(dict.fromkeys(r["operating_point"] for r in br))
        ko = lambda o: "모델의 원래 판정" if o == own_label else o.replace("threshold moved to FPR <=", "기준을 옮겨 FPR ≤")
        add(table(["모델", "지점", "탐지율", "TPR", "FPR"] + ticks,
                  [[LABEL[m], ko(o), pct(rs[0]["detection_rate"]), pct(rs[0]["TPR_exact_site"]), pct(rs[0]["FPR"], 2)]
                   + [pct(r["precision_exact_site"]) for r in rs]
                   for o in ops for m in MODELS for rs in [by(br, model=m, operating_point=o)] if rs],
                  "표의 값은 정확한 사이트 기준 precision<br>탐지 기준 precision과 방문 10,000건당 경보 수는 CSV 참고<br>"
                  "기준을 옮긴 지점은 test 곡선에서 읽은 설명용 값"))
        add("</section>")

    # ------------------------------------------------------------------ 4
    sp = read("04_unseen_subpage/summary.csv")
    if sp:
        add('<section id="e4"><h2>4. 처음 보는 서브페이지</h2>'
            "<p>공식 test는 학습한 서브페이지의 재방문<br>사이트마다 서브페이지 10개 중 2개를 통째로 빼고 test (5-fold)<br>"
            "대조군은 같은 크기의 5-fold에서 서브페이지를 train과 test에 섞은 것<br>값은 5개 fold의 평균 ± 표준편차 (%)</p>")
        rows = []
        for sc in ("closed", "open"):
            for m in MODELS:
                a = by(sp, scheme="seen_subpage_control", scenario=sc, model=m)[0]
                b = by(sp, scheme="unseen_subpage", scenario=sc, model=m)[0]
                d = lambda c: "" if a.get(f"{c}_mean", "") == "" else f"{100 * (float(b[f'{c}_mean']) - float(a[f'{c}_mean'])):+.1f}"
                rows.append([SCEN[sc], LABEL[m], ms(a, "accuracy"), ms(b, "accuracy"), d("accuracy"),
                             ms(a, "TPR"), ms(b, "TPR"), d("TPR"), ms(a, "FPR"), ms(b, "FPR"), d("FPR")])
        add(table(["시나리오", "모델", "Acc: 본 서브페이지", "Acc: 처음 보는", "차이 (pp)", "TPR: 본", "TPR: 처음 보는", "차이 (pp)",
                   "FPR: 본", "FPR: 처음 보는", "차이 (pp)"], rows,
                  "monitored trace 19,000개 전체를 5-fold로 사용<br>하이퍼파라미터와 상위 50개 feature는 전체 서브페이지를 보고 정해진 값 그대로<br>"
                  "사이트별 하락폭은 per_site.csv 참고"))
        add("</section>")

    # ------------------------------------------------------------------ 5
    et, ag, bp, ps, cp = (read(f"05_error_analysis/{n}.csv") for n in ("error_types", "agreement", "by_property", "per_site", "confused_pairs"))
    if et:
        add('<section id="e5"><h2>5. 오류 집계</h2><p>B팀의 저장된 test 예측에 A팀 meta.csv를 붙여 집계 (재학습 없음)</p>')
        outs = list(dict.fromkeys(r["outcome"] for r in et if r["scenario"] == "open"))
        ko = {"monitored: exact site right": "Monitored: 정확한 사이트", "monitored: confused with another site": "Monitored: 다른 사이트로 혼동",
              "monitored: missed as unmonitored": "Monitored: unmon으로 놓침", "unmonitored: correctly rejected": "Unmon: 맞게 거름",
              "unmonitored: false alarm (predicted a site)": "Unmon: 사이트로 오탐"}
        add("<h3>오류 유형 (open-world, 건수와 그룹 내 비율)</h3>")
        add(table(["결과"] + [LABEL[m] for m in MODELS],
                  [[ko[o]] + [f"{r['n']} ({pct(r['share_of_group'])})" for m in MODELS for r in by(et, scenario="open", model=m, outcome=o)] for o in outs]))
        add("<h3>모델 간 일치</h3>")
        grp = {"all": "전체", "monitored": "Monitored", "unmonitored": "Unmonitored"}
        add(table(["시나리오", "그룹", "n", "셋 다 정답", "둘 정답", "하나 정답", "셋 다 오답", "k-NN만 정답", "RF만 정답", "SVM만 정답"],
                  [[SCEN[r["scenario"]], grp[r["group"]], r["n"]] + [pct(r[f"share_{k}_of_3_models_right"]) for k in (3, 2, 1, 0)]
                   + [pct(r[f"share_only_{m}_right"]) for m in MODELS] for r in ag if not (r["scenario"] == "closed" and r["group"] == "monitored")]))
        add("<h3>trace 특성별 (open-world)</h3>")
        keys = list(dict.fromkeys((r["group"], r["property"], r["value"], r["n"]) for r in bp if r["scenario"] == "open" and r["property"] != "subpage"))
        prop_ko = {"is_short (<100 packets)": "짧음 (100 패킷 미만)", "is_truncated (raw length >= 9900)": "잘림 (raw 길이 9,900 이상)",
                   "length quartile (within group)": "길이 사분위 (그룹 내)"}
        rows = []
        for g, p, v, n in keys:
            cells = [grp[g], prop_ko[p], v, n]
            for m in MODELS:
                r = by(bp, scenario="open", model=m, group=g, property=p, value=v)[0]
                cells += [pct(r.get("exact_site_rate")), pct(r.get("detection_rate")), pct(r.get("false_alarm_rate"))]
            rows.append(cells)
        add(table(["그룹", "특성", "값", "n"] + [f"{LABEL[m]}: {c}" for m in MODELS for c in ("정확한 사이트", "탐지", "오탐")], rows,
                  "Monitored 행은 정확한 사이트 비율과 탐지율, unmonitored 행은 오탐률<br>서브페이지별 값은 by_property.csv 참고"))
        add("<h3>Recall이 가장 낮은 사이트 10개 (open-world, Random Forest 기준 정렬)</h3>")
        rf = sorted(by(ps, scenario="open", model="RandomForest"), key=lambda r: float(r["recall"]))[:10]
        rows = []
        for r in rf:
            c = [r["site"]]
            for sc in ("closed", "open"):
                c += [pct(by(ps, scenario=sc, model=m, site=r["site"])[0]["recall"], 0) for m in MODELS]
            rows.append(c + [r["n_missed_as_unmonitored"], r["n_confused_with_other_site"], pct(r["site_truncated_share"], 0),
                             num(r["site_median_packets"], 0)])
        add(table(["사이트"] + [f"{s}: {LABEL[m]}" for s in ("Closed", "Open") for m in MODELS]
                  + ["RF open: unmon으로 놓침", "RF open: 다른 사이트로", "사이트의 잘린 trace 비율", "패킷 수 중앙값"], rows,
                  "사이트당 test trace 40개<br>95개 사이트 전체는 per_site.csv 참고"))
        add("<h3>가장 자주 헷갈리는 사이트 쌍 (closed-world, 상위 8개)</h3>")
        add(table(["모델", "정답 사이트 → 예측 사이트 (건수)"],
                  [[LABEL[m], ", ".join(f"{r['true_site']}→{r['predicted_site']} ({r['n']})" for r in by(cp, scenario="closed", model=m)[:8])] for m in MODELS]))
        add("</section>")

    # ------------------------------------------------------------------ 6
    lc = read("06_learning_curve/summary.csv")
    if lc:
        add('<section id="e6"><h2>6. Learning curve</h2>'
            "<p>사이트당 학습 trace 수를 10, 20, 40, 80, 160으로 바꿔 학습 (open에서는 unmonitored 학습량도 같은 비율로 축소)<br>"
            "test는 공식 test 고정</p>")
        sizes = list(dict.fromkeys(r["train_traces_per_site"] for r in lc))
        g = lambda sc, col: {m: [(i, float(r[f"{col}_mean"])) for i, r in enumerate(by(lc, scenario=sc, model=m))] for m in MODELS}
        add('<div class="grid2">')
        add(chart("Closed-world test accuracy", g("closed", "accuracy"), "사이트당 학습 trace 수", "Accuracy", xticks=sizes))
        add(chart("Open-world TPR (정확한 사이트)", g("open", "TPR"), "사이트당 학습 trace 수", "TPR", xticks=sizes))
        add(chart("Open-world FPR", g("open", "FPR"), "사이트당 학습 trace 수", "FPR", xticks=sizes, ymax=0.5))
        add(chart("Closed-world train accuracy", g("closed", "train_accuracy"), "사이트당 학습 trace 수", "Train accuracy", xticks=sizes))
        add("</div>")
        add(table(["시나리오", "모델", "사이트당 trace", "학습 trace 수", "Train acc", "Test acc", "TPR", "FPR", "학습 (초)", "예측 (초)"],
                  [[SCEN[r["scenario"]], LABEL[r["model"]], r["train_traces_per_site"], r["n_train"], ms(r, "train_accuracy"), ms(r, "accuracy"),
                    ms(r, "TPR"), ms(r, "FPR"), num(r["fit_s_mean"]), num(r["predict_s_mean"])] for r in lc],
                  "평균 ± 표준편차 (%), 크기마다 무작위 추출 3회 (전체 160은 1회)"))
        add("</section>")

    # ------------------------------------------------------------------ 7
    um = read("07_unmon_training/summary.csv")
    if um:
        add('<section id="e7"><h2>7. Unmonitored 학습량과 class weight</h2>'
            "<p>Monitored 학습 데이터 (사이트당 160)는 고정, unmonitored 학습 trace 수만 변경<br>"
            "0이면 모델에 unmonitored 클래스가 없는 상태<br>test는 공식 test 고정</p>")
        d = by(um, variant="default")
        sizes = list(dict.fromkeys(r["n_train_unmonitored"] for r in d))
        g = lambda col: {m: [(i, float(r[f"{col}_mean"])) for i, r in enumerate(by(d, model=m))] for m in MODELS}
        add('<div class="grid2">')
        add(chart("TPR (정확한 사이트)", g("TPR"), "Unmonitored 학습 trace 수", "TPR", xticks=sizes))
        add(chart("FPR", g("FPR"), "Unmonitored 학습 trace 수", "FPR", xticks=sizes))
        add("</div>")
        add(table(["모델", "설정", "Unmon 학습 수", "Accuracy", "TPR", "탐지율", "FPR", "Precision (정확한 사이트)"],
                  [[LABEL[r["model"]], "기본" if r["variant"] == "default" else r["variant"], r["n_train_unmonitored"], ms(r, "accuracy"),
                    ms(r, "TPR"), ms(r, "detection_rate"), ms(r, "FPR"), ms(r, "precision")] for r in um],
                  "평균 ± 표준편차 (%), 무작위 추출 3회 (0과 8,000은 1회)"))
        add("</section>")

    # ------------------------------------------------------------------ 8
    ns = read("08_num_sites/summary.csv")
    if ns:
        add('<section id="e8"><h2>8. Monitored 사이트 수</h2>'
            "<p>95개 중 N개 사이트를 무작위로 골라 학습과 평가 (N마다 5회, 95는 1회)<br>Open에서는 unmonitored trace 전부 유지</p>")
        sizes = list(dict.fromkeys(r["n_sites"] for r in ns))
        g = lambda sc, col: {m: [(i, float(r[f"{col}_mean"])) for i, r in enumerate(by(ns, scenario=sc, model=m))] for m in MODELS}
        add('<div class="grid2">')
        add(chart("Closed-world accuracy", g("closed", "accuracy"), "Monitored 사이트 수", "Accuracy", xticks=sizes, ymin=0.5))
        add(chart("Open-world TPR (정확한 사이트)", g("open", "TPR"), "Monitored 사이트 수", "TPR", xticks=sizes, ymin=0.5))
        add(chart("Open-world FPR", g("open", "FPR"), "Monitored 사이트 수", "FPR", xticks=sizes, ymax=0.5))
        add("</div>")
        add(table(["시나리오", "모델", "사이트 수", "Accuracy", "Macro-F1", "TPR", "FPR", "Precision (정확한 사이트)"],
                  [[SCEN[r["scenario"]], LABEL[r["model"]], r["n_sites"], ms(r, "accuracy"), ms(r, "macro_f1"), ms(r, "TPR"), ms(r, "FPR"),
                    ms(r, "precision")] for r in ns],
                  "평균 ± 표준편차 (%)<br>Open의 accuracy는 사이트 수에 따라 test의 monitored 비율이 달라져 N끼리 직접 비교 곤란 (TPR, FPR 기준으로 비교)"))
        add("</section>")

    # 실험별로 잘라 각 폴더에 report.html, outputs/에는 목록(index.html)
    envline = (f"{env.get('logical_cpus', '')} 논리 CPU, RAM {env.get('ram_GB', '')} GB, {env.get('platform', '')}, "
               f"Python {env.get('python', '')}, scikit-learn {env.get('sklearn', '')}, numpy {env.get('numpy', '')}") if env else ""
    sections = dict(re.findall(r'<section id="e(\d)">(.*?)</section>', "".join(S), re.S))
    keys = key_numbers()
    titles = {k: re.search(r"<h2>(.*?)</h2>", v).group(1) for k, v in sections.items()}
    for k, body in sections.items():
        nav = '<a href="../index.html">목록 / 읽기 전에</a>' + "".join(
            f'<a href="../{FOLDER[j]}/report.html"{" class=cur" if j == k else ""}>{j}</a>' for j in sorted(sections))
        files = ", ".join(sorted(p.name for p in (OUT / FOLDER[k]).glob("*.*") if p.suffix in (".csv", ".json")))
        body = body.replace("</h2>", "</h2>" + guide_html(k, keys), 1)
        page = f'<nav>{nav}</nav><section>{body}<p class="note">이 폴더의 원본 파일: {files}</p></section>'
        (OUT / FOLDER[k] / "report.html").write_text(PAGE.format(title=titles[k], body=page), encoding="utf-8")
        print(f"wrote outputs/{FOLDER[k]}/report.html")
    links = "".join(f'<h3><a href="{FOLDER[k]}/report.html">{titles[k]}</a></h3>{guide_html(k, keys)}' for k in sorted(sections))
    index = f"""<h1>Part C 실험 결과</h1>
<p class="meta">Team OOD, Website Fingerprinting / 생성일 {date.today().isoformat()}<br>
데이터: monitored 19,000 (95개 사이트) + unmonitored 10,000, 상위 50개 feature, 공식 split (train 23,200 / test 5,800)<br>
실행 환경: {html.escape(envline)}</p>
<section><h2>용어</h2><dl class="terms">
<dt>Monitored / Unmonitored</dt><dd>공격자가 감시하는 95개 사이트의 trace / 그 밖의 사이트 trace (라벨 -1)</dd>
<dt>Closed-world</dt><dd>monitored trace만 있다고 가정, 95개 사이트 중 하나로 분류</dd>
<dt>Open-world</dt><dd>unmonitored trace도 섞여 있음, 95개 사이트 + unmonitored의 96개 클래스로 분류</dd>
<dt>TPR</dt><dd>monitored trace 중 정확한 사이트로 맞힌 비율 (다른 사이트로 찍으면 오답)</dd>
<dt>탐지율</dt><dd>monitored trace 중 어떤 사이트로든 예측된 비율 (사이트가 틀려도 포함)</dd>
<dt>FPR</dt><dd>unmonitored trace 중 어떤 사이트로든 잘못 예측된 비율</dd>
<dt>Precision</dt><dd>사이트로 예측한 것(경보) 중 맞은 비율, 정확한 사이트 기준과 탐지 기준 두 종류</dd>
<dt>기준 (threshold)</dt><dd>확신도 점수가 이 값보다 클 때만 사이트로 판정, 높이면 FPR과 TPR이 같이 감소</dd>
</dl></section>
<section><h2>실험 목록</h2>
<p class="note">폴더마다 report.html (보기용), result.json (설정 + 결과 표), CSV (원본 숫자) / 제목을 누르면 해당 실험 페이지로 이동</p>
{links}</section>
<section><h2>읽기 전에</h2><ul class="caveats">
<li><b>지표 정의</b> (A, B팀과 동일)<br>TPR = monitored test trace 중 정확한 사이트로 맞힌 비율<br>FPR = unmonitored test trace 중 어떤 사이트로든 예측된 비율<br>Precision (정확한 사이트) = 사이트로 예측한 것 중 정확한 사이트 비율</li>
<li><b>Precision은 두 종류</b>: 정확한 사이트 기준, 탐지 기준 (monitored이기만 하면 정답) / 표와 그래프마다 어느 쪽인지 표기</li>
<li><b>공식 test는 개발 중 이미 확인된 적 있음</b>: "완전히 독립적인 평가"가 아니라 "이전에 확인된 공식 benchmark에서의 결과"로 표현</li>
<li><b>기준을 옮긴 지점 (2, 3번)</b>: test 곡선에서 읽은 설명용 값 (최종 설정으로 선택한 것 아님)</li>
<li><b>Random Forest는 실행 환경에 따라 약간 차이</b>: 1, 2, 3, 5번은 B팀 저장 모델을 그대로 써서 B팀 표와 일치, 4, 6, 7, 8번은 이 PC에서 새로 학습 (공식 split 재학습 시 accuracy 0.2~0.3pp 차이)</li>
<li><b>Random Forest는 학습 행 순서만 바뀌어도 흔들림</b>: 같은 학습 데이터(unmon 8,000개)인데 7번은 open TPR 75.9% / FPR 2.5%, 8번(N=95)은 76.2% / 2.7%, B팀 공식 수치는 76.1% / 3.05% / RF의 0.5pp 안팎 차이는 해석 대상 아님</li>
<li><b>사이트는 95개</b> (open은 96 클래스), 조교 공지의 100개 / 101 클래스와 다름</li>
<li><b>앞 40패킷을 제거한 feature</b>: 제거 후에도 monitored와 unmonitored의 수집 방식 차이가 일부 남아 있을 수 있어 open-world 수치는 낙관적일 가능성</li>
<li>그래프는 결과를 훑어보기 위한 용도 (발표용 그림 아님)</li>
</ul></section>"""
    (OUT / "index.html").write_text(PAGE.format(title="Part C 실험 결과", body=index), encoding="utf-8")
    (OUT / "report.html").unlink(missing_ok=True)   # 예전에 하나로 만들던 파일
    print("wrote outputs/index.html")


PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ color-scheme: light; --bg:#fafafa; --surface:#ffffff; --text:#191919; --text2:#666666; --line:#e4e4e4;
  --c1:#257de0; --c2:#f47230; --c3:#00b894; }}
@media (prefers-color-scheme: dark) {{ :root {{ color-scheme: dark; --bg:#111111; --surface:#191919; --text:#efefef;
  --text2:#9c9c9c; --line:#333333; --c1:#338ced; --c2:#e76624; --c3:#00a888; }} }}
* {{ box-sizing: border-box; }}
body {{ margin:0; background:var(--bg); color:var(--text); font:14px/1.6 "Segoe UI","Malgun Gothic",system-ui,sans-serif; }}
main {{ max-width:1180px; margin:0 auto; padding:24px 20px 80px; }}
h1 {{ font-size:22px; margin:0 0 4px; }} h2 {{ font-size:18px; margin:0 0 8px; }} h3 {{ font-size:14px; margin:24px 0 8px; }}
p {{ margin:0 0 12px; }} .meta, .note {{ color:var(--text2); font-size:12.5px; }}
nav {{ padding:0 0 12px; }} a {{ color:var(--c1); }}
nav a {{ display:inline-block; margin-right:6px; padding:2px 10px; border:1px solid var(--line); border-radius:12px; color:var(--text); text-decoration:none; }}
nav a.cur {{ border-color:var(--text); font-weight:600; }}
section {{ background:var(--surface); border:1px solid var(--line); border-radius:8px; padding:20px; margin-bottom:20px; }}
.caveats li {{ margin-bottom:6px; }}
.guide {{ background:var(--bg); border-left:3px solid var(--text2); border-radius:4px; padding:10px 14px; margin:8px 0 16px; }}
dl {{ display:grid; grid-template-columns:max-content 1fr; gap:4px 14px; margin:0; }}
dt {{ color:var(--text2); font-weight:600; white-space:nowrap; }} dd {{ margin:0; }} dd ul {{ margin:0; padding-left:18px; }}
section > h3 a {{ font-size:15px; }}
.tw {{ overflow-x:auto; }} table {{ border-collapse:collapse; font-size:12.5px; white-space:nowrap; }}
th, td {{ padding:4px 10px; border-bottom:1px solid var(--line); text-align:left; }}
th {{ color:var(--text2); font-weight:600; }}
td.n {{ text-align:right; font-variant-numeric:tabular-nums; }} tbody tr:hover {{ background:var(--bg); }}
.grid2 {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(420px, 1fr)); gap:16px; margin-bottom:12px; }}
figure {{ margin:0; }} figcaption {{ font-weight:600; font-size:13px; }}
.legend {{ font-size:12px; color:var(--text2); margin:2px 0; }} .legend span {{ margin-right:14px; }}
.sw {{ display:inline-block; width:14px; height:3px; border-radius:2px; vertical-align:middle; margin-right:5px; }}
.sw.c1 {{ background:var(--c1); }} .sw.c2 {{ background:var(--c2); }} .sw.c3 {{ background:var(--c3); }}
svg {{ width:100%; height:auto; display:block; }}
.grid {{ stroke:var(--line); stroke-width:1; }} .axis {{ stroke:var(--text2); stroke-width:1; }}
.tick {{ fill:var(--text2); font-size:11px; }} .lab {{ fill:var(--text2); font-size:11.5px; }} .end {{ fill:var(--text); font-size:11.5px; }}
.ln {{ fill:none; stroke-width:2; stroke-linejoin:round; }} .pt {{ stroke:var(--surface); stroke-width:2; }}
.own {{ fill:var(--surface); stroke-width:3; }}
.ln.c1, .own.c1 {{ stroke:var(--c1); }} .ln.c2, .own.c2 {{ stroke:var(--c2); }} .ln.c3, .own.c3 {{ stroke:var(--c3); }}
.pt.c1 {{ fill:var(--c1); }} .pt.c2 {{ fill:var(--c2); }} .pt.c3 {{ fill:var(--c3); }}
</style></head><body><main>
{body}
</main></body></html>"""


if __name__ == "__main__":
    main()
