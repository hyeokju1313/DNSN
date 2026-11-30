"""개선 실험 1: 업종 사전확률 보정 → reports/calibration.md, reports/calibration.csv

오류 분석(reports/error_analysis_notes.md 2절)에서 모든 신경망이 다수 업종(연안복합)으로 쏠렸고, 커넥톰이 가장 심했다.
보정: 선박마다 일별 log 확률의 평균에 업종별 상수 b를 더한 뒤 가장 큰 업종을 고른다(b_연안복합 = 0).
  - 일별 log 확률에 b를 더하는 것과 같다(사전확률 이동 보정). 재학습은 하지 않는다.
  - 평가 fold f의 b는 나머지 4개 fold의 fold 밖 예측과 정답으로, 선박 정확도가 가장 높게 좌표 탐색으로 정한다.
    평가 fold의 정답은 쓰지 않는다(① 제출 모델 v7의 자연 활동 보정과 같은 원칙).
  - 탐색: b ∈ [−3, 3], 0.05 간격, 업종 3개를 3바퀴. 정확도가 같으면 0에 가까운 값.
모든 신경망·트리 모델(①ᵇ, ①′, ②, ③, ④, ⑤, ⑤′)에 같은 절차를 쓴다. ① 제출 모델은 자체 보정이 이미 있어 그대로 기준(100%)으로 둔다.
run 선택(학습률은 검증 손실로)과 예측은 comp_report.py와 같다.

실행: ../../.venv/bin/python calibrate.py
"""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd

from comp_metrics import cls_metrics, mock_score, row_bin, TESTA_COUNTS
from comp_report import NAMES, NET_MODELS, SIZES, Runs, ci_str
from fblib import HERE

REP = HERE / "reports"
SET, FOLDS, NB = "days5_test20", [0, 1, 2, 3, 4], 2000
GRID = np.round(np.arange(-3, 3.0001, 0.05), 2)


def vessel_logp(prob, day_vessel, ves, eps=1e-9):
    """일별 확률 [N, 4] → 선박별 log 확률 평균 [V, 4] (ves 순서)."""
    ids, inv = np.unique(day_vessel, return_inverse=True)
    assert np.array_equal(ids, ves), "선박 집합이 다름"
    s = np.zeros((len(ids), prob.shape[1]))
    np.add.at(s, inv, np.log(np.asarray(prob, float) + eps))
    return s / np.bincount(inv)[:, None]


def fit_b(L, y):
    b = np.zeros(L.shape[1])
    for _ in range(3):
        for k in range(1, L.shape[1]):
            acc = []
            for g in GRID:
                bb = b.copy(); bb[k] = g
                acc.append(np.mean((L + bb).argmax(1) == y))
            acc = np.array(acc)
            cand = GRID[acc == acc.max()]
            b[k] = cand[np.argmin(np.abs(cand))]
    return b


def calibrate(L, y, fold):
    pred, bs = np.empty(len(y), int), []
    for f in FOLDS:
        tr, te = fold != f, fold == f
        b = fit_b(L[tr], y[tr])
        pred[te] = (L[te] + b).argmax(1)
        bs.append(b)
    return pred, np.mean(bs, 0)


def main():
    roots = [str(HERE / "results")] + glob.glob(str(HERE / "kaggle" / "outputs" / "*" / "out" / "results"))
    R = Runs(roots)
    z = np.load(HERE / "bundle" / "vessel.npz")
    ref = np.load(HERE / "refs" / "vessel_refs.npz")
    ves, y, fold, nrec, dv = ref["vessel"], ref["y"], ref["fold"], ref["n_rec"], z["day_vessel"]
    classes = [str(c) for c in z["classes"]]
    K = len(classes)
    p_final = ref["p_final"].argmax(1)
    triv = np.full(len(y), np.bincount(y).argmax())
    m_triv, m_ref = mock_score(triv == y, nrec)[0], mock_score(p_final == y, nrec)[0]
    a_triv, a_ref = np.mean(triv == y), np.mean(p_final == y)

    models = [("tree_budget", "free", NAMES["tree_budget"] + " (제한 없음)"), ("gru_free", "free", NAMES["gru_free"]),
              ("tree_budget", "k1500", NAMES["tree_budget"] + " (예산 맞춤)")]
    models += [(m, sz, NAMES[m]) for sz in SIZES for m in NET_MODELS]
    raw, cal, rows, bs_all = {}, {}, [], {}
    for m, sz, label in models:
        G = R.gather("vessel", SET, m, sz, FOLDS)
        if not G:
            continue
        key = f"{m}:{sz}"
        raw[key], cal[key], bs = {}, {}, []
        for s, (ii, pp, _) in G.items():
            L = vessel_logp(pp, dv[ii], ves)
            raw[key][s] = L.argmax(1)
            cal[key][s], b = calibrate(L, y, fold)
            bs.append(b)
        bs_all[key] = np.mean(bs, 0)

        def stats(P):
            mk = np.mean([mock_score(p == y, nrec)[0] for p in P.values()])
            ac = np.mean([np.mean(p == y) for p in P.values()])
            mf = np.mean([cls_metrics(y, p)["macro_f1"] for p in P.values()])
            rec = np.mean([[np.mean(p[y == k] == k) for k in range(K)] for p in P.values()], 0)
            share = np.mean([np.mean(p == 0) for p in P.values()])
            return mk, ac, mf, rec, share

        r0, r1 = stats(raw[key]), stats(cal[key])
        rows.append({"모델": label, "크기": sz, "시드": len(G),
                     "모의채점": f"{r0[0]:.4f} → {r1[0]:.4f}",
                     "회수율": f"{100 * (r0[0] - m_triv) / (m_ref - m_triv):.0f}% → {100 * (r1[0] - m_triv) / (m_ref - m_triv):.0f}%",
                     "micro-F1": f"{r0[1]:.4f} → {r1[1]:.4f}",
                     "회수율(micro-F1)": f"{100 * (r0[1] - a_triv) / (a_ref - a_triv):.0f}% → {100 * (r1[1] - a_triv) / (a_ref - a_triv):.0f}%",
                     "macro-F1": f"{r0[2]:.4f} → {r1[2]:.4f}",
                     f"{classes[0]} 예측 비율": f"{r0[4]:.3f} → {r1[4]:.3f}",
                     **{f"재현율 {classes[k]}": f"{r0[3][k]:.3f} → {r1[3][k]:.3f}" for k in range(1, K)},
                     "b(평균)": ", ".join(f"{v:+.2f}" for v in bs_all[key][1:]),
                     "_mock0": r0[0], "_mock1": r1[0], "_acc0": r0[1], "_acc1": r1[1], "_mf0": r0[2], "_mf1": r1[2]})
    df = pd.DataFrame(rows)

    # 쌍체 부트스트랩(선박 단위, comp_report.py와 같은 시드·횟수)
    bins = row_bin(nrec)
    w = TESTA_COUNTS / TESTA_COUNTS.sum()
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(NB)]

    def mock_fast(ok, sel):
        b = bins[sel]
        nb = np.bincount(b, minlength=len(w))
        m = nb > 0
        acc = np.bincount(b, weights=ok[sel].astype(float), minlength=len(w))[m] / nb[m]
        return np.sum(w[m] * acc) / w[m].sum()

    def acc_fast(ok, sel):
        return ok[sel].mean()

    def boot(A, B, f):
        a_ok, b_ok = [p == y for p in A.values()], [p == y for p in B.values()]
        alls = np.arange(len(y))
        pt = np.mean([f(o, alls) for o in b_ok]) - np.mean([f(o, alls) for o in a_ok])
        d = [np.mean([f(o, s) for o in b_ok]) - np.mean([f(o, s) for o in a_ok]) for s in boots]
        lo, hi = np.percentile(d, [2.5, 97.5])
        return pt, lo, hi

    comps = []
    for sz in SIZES:
        pairs = [(f"[{sz}] ③ 보정 전 → 보정 후", raw.get(f"conn:{sz}"), cal.get(f"conn:{sz}")),
                 (f"[{sz}] ② 보정 전 → 보정 후", raw.get(f"gru_match:{sz}"), cal.get(f"gru_match:{sz}")),
                 (f"[{sz}] 보정 후 ② → ③ (일반 → 커넥톰)", cal.get(f"gru_match:{sz}"), cal.get(f"conn:{sz}")),
                 (f"[{sz}] 보정 후 ③ → ④ (초파리 배선 → 재배선)", cal.get(f"conn:{sz}"), cal.get(f"rewire:{sz}"))]
        if sz == "k1500":
            pairs.append(("[k1500] 보정 후 ①ᵇ 예산 맞춤 → ② (트리 → 신경망)", cal.get("tree_budget:k1500"), cal.get("gru_match:k1500")))
        for n, A, B in pairs:
            if A and B:
                comps.append({"비교": n, "모의채점 차이(뒤−앞) [95%]": ci_str(boot(A, B, mock_fast)),
                              "micro-F1 차이(뒤−앞) [95%]": ci_str(boot(A, B, acc_fast))})
    cp = pd.DataFrame(comps)

    show = df.drop(columns=[c for c in df.columns if c.startswith("_")])
    df.to_csv(REP / "calibration.csv", index=False)
    notes = ["# 개선 실험 1: 업종 사전확률 보정 (어선)", "",
             "각 칸은 보정 전 → 보정 후, 시드 평균. 회수율 기준은 comp_vessel.md와 같다(단순 기준선 0%, 제출 모델 100%, 제출 모델은 보정하지 않음).",
             "b는 연안복합 대비 업종별 보정값(자망, 통발, 채낚기연승낚시 순, 평가 fold 5개 평균). 양수면 그 업종을 더 많이 고르게 한다.",
             "평가 fold의 b는 나머지 fold의 fold 밖 예측·정답으로만 정했다. 차이 구간은 선박 단위 부트스트랩 2,000회.", "",
             "## 모델별", "", show.to_markdown(index=False), "", "## 비교", "", cp.to_markdown(index=False), "",
             "`*` = 95% 구간이 0을 포함하지 않음.", ""]
    (REP / "calibration.md").write_text("\n".join(notes))
    print("저장:", REP / "calibration.md")


if __name__ == "__main__":
    main()
