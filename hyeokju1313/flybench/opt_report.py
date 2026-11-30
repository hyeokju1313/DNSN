"""개선 실험 2 집계 → reports/opt_experiments.md, reports/opt_experiments.csv

오류 분석 1절(커넥톰은 덜 학습된다)을 겨냥한 실험을 기존 조건과 비교한다. 어선 k1500, ② GRU·③ 커넥톰·④ 재배선.
  기존: 학습률 후보 1e-3·3e-4·1e-4, 최대 20 epoch, patience 3 (results + kaggle/outputs, Kaggle T4)
  실험 2: 학습률 후보에 3e-3 추가(네 후보 중 검증 손실로 선택). 나머지는 기존과 같다. 새 run은 results_exp2_lr3e3 (Mac MPS)
  실험 3(최대 60 epoch, patience 10)은 Mac 3~4시간이 걸려 보류했다(run_opt_exp3.sh). 결과가 생기면 ARMS에 다시 넣는다.
앵커: 기존 run(③ fold0 seed0 lr 1e-3)을 Mac에서 다시 돌린 results_anchor_mac과 대조해 장치 차이를 잰다.
지표·선박 단위 집계·부트스트랩은 comp_report.py와 같다(선박 단위 2,000회).

실행: ../../.venv/bin/python opt_report.py
"""
from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd

from calibrate import vessel_logp
from comp_metrics import TESTA_COUNTS, cls_metrics, mock_score, row_bin
from comp_report import Runs, ci_str
from fblib import HERE

REP = HERE / "reports"
SET, FOLDS, SIZE, NB = "days5_test20", [0, 1, 2, 3, 4], "k1500", 2000
MODELS = [("gru_match", "② GRU"), ("conn", "③ 커넥톰"), ("rewire", "④ 재배선")]
BASE = [str(HERE / "results")] + glob.glob(str(HERE / "kaggle" / "outputs" / "*" / "out" / "results"))
ARMS = [("기존", BASE), ("실험 2: 학습률 3e-3 추가", BASE + [str(HERE / "results_exp2_lr3e3")])]


def run_json(r):
    return r if "history" in r else json.load(open(r["path"]))


def main():
    z = np.load(HERE / "bundle" / "vessel.npz")
    ref = np.load(HERE / "refs" / "vessel_refs.npz")
    ves, y, nrec, dv = ref["vessel"], ref["y"], ref["n_rec"], z["day_vessel"]
    m_triv = mock_score(np.full(len(y), np.bincount(y).argmax()) == y, nrec)[0]
    m_ref = mock_score(ref["p_final"].argmax(1) == y, nrec)[0]
    preds, rows = {}, []
    for arm, roots in ARMS:
        R = Runs(roots)
        for m, name in MODELS:
            G = R.gather("vessel", SET, m, SIZE, FOLDS)
            if not G:
                continue
            P = {s: vessel_logp(pp, dv[ii], ves).argmax(1) for s, (ii, pp, _) in G.items()}
            preds[(arm, m)] = P
            runs = [run_json(r) for _, _, rs in G.values() for r in rs]
            tr = [{e["epoch"]: e for e in j["history"]}[j["best_epoch"]]["train_loss"] for j in runs]
            lrs = pd.Series([j["config"]["lr"] for j in runs]).value_counts().sort_index()
            mk = [mock_score(p == y, nrec)[0] for p in P.values()]
            rows.append({"조건": arm, "모델": name, "시드": len(P), "모의채점": np.mean(mk),
                         "회수율": f"{100 * (np.mean(mk) - m_triv) / (m_ref - m_triv):.0f}%",
                         "micro-F1": np.mean([np.mean(p == y) for p in P.values()]),
                         "macro-F1": np.mean([cls_metrics(y, p)["macro_f1"] for p in P.values()]),
                         "최적 epoch 학습 손실": np.mean(tr), "검증 손실": np.mean([j["val_loss"] for j in runs]),
                         "최적 epoch": np.mean([j["best_epoch"] for j in runs]), "멈춘 epoch": np.mean([j["epochs_run"] for j in runs]),
                         "고른 학습률(개수)": ", ".join(f"{k:g}×{v}" for k, v in lrs.items()),
                         "run당 시간(분)": np.mean([j["seconds"] for j in runs]) / 60})
    df = pd.DataFrame(rows)

    bins = row_bin(nrec)
    w = TESTA_COUNTS / TESTA_COUNTS.sum()
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(NB)]

    def mock_fast(ok, sel):
        b = bins[sel]
        nb = np.bincount(b, minlength=len(w))
        msk = nb > 0
        acc = np.bincount(b, weights=ok[sel].astype(float), minlength=len(w))[msk] / nb[msk]
        return np.sum(w[msk] * acc) / w[msk].sum()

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
    for arm, _ in ARMS[1:]:
        for m, name in MODELS:
            A, B = preds.get(("기존", m)), preds.get((arm, m))
            if A and B:
                comps.append({"비교": f"{name}: 기존 → {arm}", "모의채점 차이 [95%]": ci_str(boot(A, B, mock_fast)),
                              "micro-F1 차이 [95%]": ci_str(boot(A, B, acc_fast))})
    for arm, _ in ARMS:
        for (a, na), (b, nb_) in ((MODELS[0], MODELS[1]), (MODELS[1], MODELS[2])):
            A, B = preds.get((arm, a)), preds.get((arm, b))
            if A and B:
                comps.append({"비교": f"[{arm}] {na} → {nb_}", "모의채점 차이 [95%]": ci_str(boot(A, B, mock_fast)),
                              "micro-F1 차이 [95%]": ci_str(boot(A, B, acc_fast))})
    cp = pd.DataFrame(comps)

    anchor = []
    for jf in glob.glob(str(HERE / "results_anchor_mac" / "vessel" / SET / "*" / SIZE / "*" / "*.json")):
        new = json.load(open(jf))
        rel = jf.split("results_anchor_mac/")[1]
        old = [json.load(open(p)) for p in glob.glob(str(HERE / "kaggle" / "outputs" / "*" / "out" / "results" / rel)) + glob.glob(str(HERE / "results" / rel))]
        if old:
            o = old[0]
            anchor.append({"run": rel.replace(".json", ""), "장치(기존 → Mac)": f"{o['env'].get('gpu', o['env']['device'])} → {new['env']['device']}",
                           "시험 정확도": f"{o['test']['acc']:.4f} → {new['test']['acc']:.4f}", "시험 macro-F1": f"{o['test']['macro_f1']:.4f} → {new['test']['macro_f1']:.4f}",
                           "검증 손실": f"{o['val_loss']:.4f} → {new['val_loss']:.4f}", "최적 epoch": f"{o['best_epoch']} → {new['best_epoch']}"})
    an = pd.DataFrame(anchor)

    df.to_csv(REP / "opt_experiments.csv", index=False)
    text = ["# 개선 실험 2: 학습률 후보 상한 확장 (어선 k1500)", "",
            "오류 분석 1절에서 커넥톰은 같은 크기 GRU보다 학습 손실부터 높았다. 기존 조건에서 k1500 커넥톰은 학습률 후보의 상한(1e-3)을 15개 run 중 14개에서 골랐다.",
            "그래서 학습률 후보의 상한만 넓힌 실험을 ②③④에 똑같이 적용했다(Part2 '한 번에 하나', '같은 예산').", "",
            "- 실험 2: 학습률 후보에 3e-3을 더한다. 나머지는 기존과 같다(최대 20 epoch, patience 3).",
            "- 실험 3(학습 길이를 최대 60 epoch, patience 10으로 늘림)은 Mac에서 3~4시간이 걸려 보류했다(`run_opt_exp3.sh`).",
            "- 학습률은 모든 모델에서 검증 손실로만 골랐다. 시험 정답은 쓰지 않았다. 시드 3개 평균.",
            "- 기존 run은 Kaggle T4, 새 run은 Mac MPS에서 돌렸다. 장치 차이는 아래 앵커로 잰다. run당 시간은 장치가 섞여 있어 비교하지 않는다.", "",
            "## 모델별", "", df.to_markdown(index=False, floatfmt=".4f"), "", "## 비교 (선박 단위 쌍체 부트스트랩 2,000회)", "",
            cp.to_markdown(index=False), "", "`*` = 95% 구간이 0을 포함하지 않음.", "",
            "## 앵커: 같은 설정을 다른 장치에서 다시 돌린 결과", "", an.to_markdown(index=False) if len(an) else "(아직 없음)", ""]
    (REP / "opt_experiments.md").write_text("\n".join(text))
    print("저장:", REP / "opt_experiments.md")


if __name__ == "__main__":
    main()
