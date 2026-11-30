"""오류 분석 → reports/error_analysis.md, reports/error_analysis_*.csv

comp_report.py와 같은 run 선택(학습률은 검증 손실로)과 같은 예측을 써서, 전체 지표 뒤의 오류 유형을 나눠 본다. 재학습하지 않는다.
- 어선(선박 단위, 개발 검증 7,372척): 예측 업종 분포, 업종별 F1·재현율, 혼동행렬, 기록 수 구간별 정확도, 모델 사이 오답 겹침
- 녹조(백테스트 2019~2025, 968건): 실제 농도 구간별 오차, 지점별·연도별 lRMSE
- 원인 진단: 고른 run의 최적 epoch에서 학습 손실·검증 손실, 고른 학습률, 멈춘 epoch

실행: ../../.venv/bin/python error_analysis.py
"""
from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd

from comp_metrics import ROW_BINS, TESTA_COUNTS, cls_metrics, row_bin, vessel_level
from comp_report import Runs
from fblib import HERE

REP = HERE / "reports"
VSET, VFOLDS = "days5_test20", [0, 1, 2, 3, 4]
BIN_LABELS = ["1", "2", "3~5", "6~10", "11~20", "21~40", "41~80", "81~160", "161~320", "321~640", "641+"]


def md(df, floatfmt=".3f"):
    return df.to_markdown(index=False, floatfmt=floatfmt)


# ─────────────────────────────── 어선 ───────────────────────────────

def vessel_preds(R):
    z = np.load(HERE / "bundle" / "vessel.npz")
    ref = np.load(HERE / "refs" / "vessel_refs.npz")
    ves, dv = ref["vessel"], z["day_vessel"]

    def conv(G):
        out = {}
        for s, (ii, pp, _) in G.items():
            ids, pv = vessel_level(pp, dv[ii])
            assert np.array_equal(ids, ves)
            out[s] = pv
        return out

    P = {"① 제출 모델": {0: ref["p_final"].argmax(1)},
         "①ᵇ 대회 구조(제한 없음)": conv(R.gather("vessel", VSET, "tree_budget", "free", VFOLDS))}
    for sz in ("k10000", "full"):
        for m, name in (("gru_match", "② GRU"), ("conn", "③ 커넥톰"), ("rewire", "④ 재배선"), ("conn_frozen", "⑤ 커넥톰 고정")):
            G = conv(R.gather("vessel", VSET, m, sz, VFOLDS))
            if G:
                P[f"{name} {sz}"] = G
    return P, ref["y"], ref["n_rec"], [str(c) for c in z["classes"]]


def vessel_section(R):
    P, y, nrec, classes = vessel_preds(R)
    K = len(classes)
    out = ["## 어선 (선박 단위 개발 검증 7,372척)", "",
           "모델마다 시드 평균이다. ③④는 k10000이 시드 3개, full이 시드 1개(11-30 시드 1·2 실행 중)다.", ""]

    # 1. 예측 업종 분포
    rows = [{"모델": "정답", **{c: np.mean(y == k) for k, c in enumerate(classes)}}]
    for name, d in P.items():
        rows.append({"모델": name, **{c: np.mean([np.mean(p == k) for p in d.values()]) for k, c in enumerate(classes)}})
    dist = pd.DataFrame(rows)
    out += ["### 1. 예측한 업종 비율", "", md(dist), ""]

    # 2. 업종별 F1·재현율
    rows = []
    for name, d in P.items():
        f1 = np.mean([cls_metrics(y, p)["f1_by_class"] for p in d.values()], axis=0)
        rec = np.mean([[np.mean(p[y == k] == k) for k in range(K)] for p in d.values()], axis=0)
        rows.append({"모델": name, "정확도": np.mean([np.mean(p == y) for p in d.values()]),
                     **{f"F1 {c}": f1[k] for k, c in enumerate(classes)}, **{f"재현율 {c}": rec[k] for k, c in enumerate(classes)}})
    cls = pd.DataFrame(rows)
    out += ["### 2. 업종별 F1과 재현율", "", f"정답 선박 수: " + ", ".join(f"{c} {int(np.sum(y == k)):,}" for k, c in enumerate(classes)), "", md(cls), ""]

    # 3. 혼동행렬(행 = 정답, 행 기준 %)
    out += ["### 3. 혼동행렬 (행 = 정답 업종, 칸 = 그 업종 선박 중 각 업종으로 예측한 %)", ""]
    for name in ("① 제출 모델", "② GRU k10000", "③ 커넥톰 k10000", "④ 재배선 k10000"):
        if name not in P:
            continue
        cm = np.mean([np.bincount(y * K + p, minlength=K * K).reshape(K, K) for p in P[name].values()], axis=0)
        cm = 100 * cm / cm.sum(1, keepdims=True)
        out += [f"**{name}**", "", md(pd.DataFrame(cm, columns=classes).assign(**{"정답": classes})[["정답"] + classes], ".1f"), ""]

    # 4. 기록 수 구간별 정확도
    b = row_bin(nrec)
    rows = [{"기록 수 구간": BIN_LABELS[i], "선박 수": int(np.sum(b == i)), "Test A 선박 수": int(TESTA_COUNTS[i]),
             **{name: np.mean([np.mean(p[b == i] == y[b == i]) for p in d.values()]) for name, d in P.items()}} for i in range(len(BIN_LABELS))]
    bins = pd.DataFrame(rows)
    out += ["### 4. 시간대 기록 수 구간별 정확도", "", "기록 수는 선박의 전체 시간대 기록 수다. Test A 선박 수는 모의채점 가중이다.", "", md(bins), ""]

    # 5. 오답 겹침
    rows = []
    for a, bname in (("② GRU k10000", "③ 커넥톰 k10000"), ("③ 커넥톰 k10000", "④ 재배선 k10000"), ("①ᵇ 대회 구조(제한 없음)", "③ 커넥톰 k10000"), ("③ 커넥톰 k10000", "⑤ 커넥톰 고정 k10000")):
        if a not in P or bname not in P:
            continue
        seeds = sorted(set(P[a]) & set(P[bname])) or [None]
        st = []
        for s in seeds:
            pa = P[a][s] if s is not None else next(iter(P[a].values()))
            pb = P[bname][s] if s is not None else next(iter(P[bname].values()))
            wa, wb = pa != y, pb != y
            st.append([np.mean(pa == pb), wb.sum(), np.mean(wa[wb]), np.sum(wb & ~wa), np.sum(wa & ~wb)])
        st = np.mean(st, axis=0)
        rows.append({"앞 → 뒤": f"{a} → {bname}", "예측 일치율": st[0], "뒤 모델 오답 수": round(st[1]), "뒤 오답 중 앞도 틀린 비율": st[2],
                     "뒤만 틀림": round(st[3]), "앞만 틀림": round(st[4])})
    ov = pd.DataFrame(rows)
    out += ["### 5. 모델 사이 오답 겹침 (같은 시드끼리, 시드 평균)", "", md(ov), ""]
    for n, df in (("vessel_dist", dist), ("vessel_class", cls), ("vessel_bins", bins), ("vessel_overlap", ov)):
        df.to_csv(REP / f"error_analysis_{n}.csv", index=False)
    return out


# ─────────────────────────────── 녹조 ───────────────────────────────

def algae_section(R):
    z = np.load(HERE / "bundle" / "algae.npz", allow_pickle=True)
    y = z["y"].astype(float)
    pfin = np.load(HERE / "refs" / "algae_refs.npz")["p_final"]
    base = pd.to_datetime(z["base_date"].astype(str))
    year = base.year.to_numpy()
    idx = np.flatnonzero((year >= 2019) & (year <= 2025) & (base.month >= 5) & (base.month <= 10))
    pos = {v: i for i, v in enumerate(idx)}
    yi, st, yr = y[idx], z["station"][idx].astype(str), year[idx]

    def aligned(G):
        out = {}
        for s, (ii, pp, _) in G.items():
            a = np.full(len(idx), np.nan)
            a[[pos[i] for i in ii]] = pp
            if np.isfinite(a).all():
                out[s] = a
        return out

    folds = list(range(2019, 2026))
    P = {"① 제출 모델": {0: pfin[idx]}, "①ᵇ 대회 구조(제한 없음)": aligned(R.gather("algae", "default", "tree_budget", "free", folds))}
    for sz in ("k1500", "full"):
        for m, name in (("gru_match", "② GRU"), ("conn", "③ 커넥톰"), ("rewire", "④ 재배선")):
            G = aligned(R.gather("algae", "default", m, sz, folds))
            if G:
                P[f"{name} {sz}"] = G

    def lrmse(p, sel):
        return np.sqrt(np.mean((yi[sel] - p[sel]) ** 2))

    out = ["## 녹조 (백테스트 2019~2025, 968건)", "", "오차는 log10(세포수+1) 단위다. 치우침 = 예측 − 정답의 평균(음수면 낮게 예측). 시드 평균.", ""]
    cells = 10 ** yi - 1
    edges = [0, 1e3, 1e4, 1e5, np.inf]
    labels = ["1,000 미만", "1,000~10,000", "10,000~100,000", "100,000 이상"]
    cb = np.digitize(cells, edges[1:-1])
    rows = []
    for i, lab in enumerate(labels):
        sel = cb == i
        r = {"실제 농도(세포/mL)": lab, "건수": int(sel.sum())}
        for name, d in P.items():
            r[f"{name} lRMSE"] = np.mean([lrmse(p, sel) for p in d.values()])
            r[f"{name} 치우침"] = np.mean([np.mean(p[sel] - yi[sel]) for p in d.values()])
        rows.append(r)
    conc = pd.DataFrame(rows)
    keep = ["실제 농도(세포/mL)", "건수"] + [c for c in conc.columns if c.endswith("lRMSE")]
    keepb = ["실제 농도(세포/mL)", "건수"] + [c for c in conc.columns if c.endswith("치우침")]
    out += ["### 1. 실제 농도 구간별 lRMSE", "", md(conc[keep]), "", "### 2. 실제 농도 구간별 치우침", "", md(conc[keepb], "+.3f"), ""]

    rows = [{"지점": s, "건수": int(np.sum(st == s)), **{name: np.mean([lrmse(p, st == s) for p in d.values()]) for name, d in P.items()}} for s in sorted(set(st))]
    stn = pd.DataFrame(rows)
    out += ["### 3. 지점별 lRMSE", "", md(stn), ""]
    rows = [{"연도": str(int(Y)), "건수": int(np.sum(yr == Y)), **{name: np.mean([lrmse(p, yr == Y) for p in d.values()]) for name, d in P.items()}} for Y in sorted(set(yr))]
    yrs = pd.DataFrame(rows)
    out += ["### 4. 연도별 lRMSE", "", md(yrs), ""]
    for n, df in (("algae_conc", conc), ("algae_station", stn), ("algae_year", yrs)):
        df.to_csv(REP / f"error_analysis_{n}.csv", index=False)
    return out


# ─────────────────────────────── 원인 진단 ───────────────────────────────

def run_json(r):
    if "history" in r:
        return r
    return json.load(open(r["path"]))


def diag_section(R):
    rows = []
    for task, setting, folds in (("vessel", VSET, VFOLDS), ("algae", "default", list(range(2019, 2026)))):
        for sz in ("k1500", "k10000", "full"):
            for m, name in (("gru_match", "② GRU"), ("conn", "③ 커넥톰"), ("rewire", "④ 재배선")):
                G = R.gather(task, setting, m, sz, folds)
                runs = [run_json(r) for _, _, rs in G.values() for r in rs]
                if not runs:
                    continue
                tr, va, be, er, lrs = [], [], [], [], []
                for j in runs:
                    h = {e["epoch"]: e for e in j["history"]}
                    e = h.get(j["best_epoch"])
                    if e is None:
                        continue
                    tr.append(e["train_loss"]); va.append(e["val_loss"]); be.append(j["best_epoch"]); er.append(j["epochs_run"])
                    lrs.append(j.get("config", {}).get("lr", np.nan))
                lr_s = pd.Series(lrs).value_counts().sort_index()
                rows.append({"과제": task, "크기": sz, "모델": name, "run 수": len(tr), "학습 손실": np.mean(tr), "검증 손실": np.mean(va),
                             "차이(검증−학습)": np.mean(va) - np.mean(tr), "최적 epoch": np.mean(be), "멈춘 epoch": np.mean(er),
                             "고른 학습률(개수)": ", ".join(f"{k:g}×{v}" for k, v in lr_s.items())})
    df = pd.DataFrame(rows)
    df.to_csv(REP / "error_analysis_diag.csv", index=False)
    return ["## 원인 진단: 과적합인가, 덜 학습됐나", "",
            "고른 run(검증 손실 최소 학습률)의 최적 epoch에서 잰 손실 평균이다. 어선은 교차 엔트로피, 녹조는 log 농도 제곱 오차.",
            "학습 손실은 그 epoch 학습 중 평균이라 검증 손실과 정확히 같은 조건은 아니다. 같은 과제·크기 안에서 모델끼리 비교한다.", "", md(df, ".4f"), ""]


def main():
    roots = [str(HERE / "results")] + glob.glob(str(HERE / "kaggle" / "outputs" / "*" / "out" / "results"))
    R = Runs(roots)
    parts = ["# 오류 분석", "", "comp_report.py와 같은 run 선택·예측으로 전체 지표를 오류 유형별로 나눴다. 재학습 없음. 실행: `../../.venv/bin/python error_analysis.py`", ""]
    parts += vessel_section(R) + algae_section(R) + diag_section(R)
    (REP / "error_analysis.md").write_text("\n".join(parts) + "\n")
    print("저장:", REP / "error_analysis.md")


if __name__ == "__main__":
    main()
