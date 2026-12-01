"""대회 지표 기준 집계 → reports/comp_{과제}.md, .csv 와 reports/comp_summary.md

기준(100%) = 대회에 낸 최종 모델(refs.py가 고정한 예측). 0% = 단순 기준선.
  회수율 = (단순 기준선 − 모델) / (단순 기준선 − ①)   (녹조 lRMSE처럼 낮을수록 좋은 지표)
         = (모델 − 단순 기준선) / (① − 단순 기준선)   (어선 모의채점처럼 높을수록 좋은 지표)
녹조: 대회 방식 합산 지표(lRMSE·lMAE·NSE·R², 보조 F1)와 연평균 lRMSE. 백테스트 2019~2025(968건)와 대회 2026 평가(124건)를 따로 낸다.
      ①과의 차이 구간은 같은 해 기준일 14일 블록 부트스트랩.
어선: 선박-일 확률을 선박마다 로그 확률 평균으로 합쳐 선박 단위로 채점. 주 지표는 모의채점(테스트A 기록 수 분포 가중).
      기록 수 구간은 선박의 전체 시간대 기록 수(선박의 속성)로 정해 모든 모델에 같게 쓴다.
      ①과의 차이 구간은 선박 단위 부트스트랩.
학습률·은닉 크기 선택은 report.py와 같다(검증 손실 최소). 시드별 지표의 평균 ± 표준편차를 낸다.

실행: ../../.venv/bin/python comp_report.py
"""
from __future__ import annotations

import glob
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from comp_metrics import algae_metrics, algae_report, contest_rank, date_blocks, mock_score, row_bin, vessel_level, cls_metrics
from fblib import HERE
from report import load_runs, select

NB = 2000
SIZES = ("k1500", "k10000", "full")
NAMES = {
    "trivial_algae": "0 단순 기준선(기준일 값 유지)", "trivial_vessel": "0 단순 기준선(전부 연안복합)",
    "final": "① 대회 제출 모델", "catboost": "①ₒ 초기 정석 CatBoost(flybench ①)",
    "tree_budget": "①ᵇ 대회 모델 구조", "gru_free": "①′ GRU(크기 자유)", "gru_match": "② GRU(예산 맞춤)",
    "conn": "③ 커넥톰(학습)", "rewire": "④ 재배선(학습)", "conn_frozen": "⑤ 커넥톰 고정+출력층만", "rewire_frozen": "⑤′ 재배선 고정+출력층만",
}
NET_MODELS = ("gru_match", "conn", "rewire", "conn_frozen", "rewire_frozen")
# 제출 모델 파라미터 수 (budget_tree.py와 같은 규칙으로 2026-11-16에 셈)
#  녹조: 기본·해평 상류 두 구성 × (CatBoost 5시드 + ExtraTrees 5시드 + SVR + MLP 10시드) = 7,524,207
#  어선 v7 c_hWdd_np: trip 416,000 + hour0 832,000 + hourW 832,000 + day 416,000 + 격자 로지스틱 389,316
#                    + 결합 CatBoost 3시드 108,000 + 자연 활동 보정 24 = 2,993,340
REF_PARAMS = {"algae": 7_524_207, "vessel": 2_993_340}


def fmt_ms(vals, nd=4):
    vals = np.asarray(vals, float)
    return f"{vals.mean():.{nd}f}" if len(vals) == 1 else f"{vals.mean():.{nd}f} ± {vals.std():.{nd}f}"


def ci_str(r):
    return f"{r[0]:+.4f} [{r[1]:+.4f}, {r[2]:+.4f}]" + ("" if r[1] <= 0 <= r[2] else " *")


class Runs:
    def __init__(self, roots):
        rows = load_runs(roots)
        self.best = select(rows)
        # 학습률 후보(gru_free는 은닉 크기도)를 다 돌리지 않은 (fold, 시드)는 검증 손실 선택이 달라지므로 집계에서 뺀다.
        # 후보 전체는 같은 (과제, 설정, 모델, 크기)에서 한 번이라도 돌린 조합의 합집합으로 본다.
        tried = defaultdict(set)
        for r in rows:
            size = "free" if r["model"] == "gru_free" else r["size"]
            tried[(r["task"], r["setting"], r["model"], size, r["fold"], r["seed"])].add((r["size"], r["config"].get("lr")))
        cands = defaultdict(set)
        for k, v in tried.items():
            cands[k[:4]] |= v
        self.incomplete = {k for k, v in tried.items() if v != cands[k[:4]]}

    def gather(self, task, setting, model, size, folds):
        """시드 → (idx, pred, runs). 모든 fold가 있는 시드만."""
        out = {}
        for s in sorted({k[5] for k in self.best if k[:4] == (task, setting, model, size)}):
            parts = {k[4]: self.best[k] for k in self.best if k[:4] == (task, setting, model, size) and k[5] == s}
            if set(parts) != set(folds) or any((task, setting, model, size, f, s) in self.incomplete for f in folds):
                continue
            ip = []
            for f in folds:
                z = np.load(parts[f]["path"].replace(".json", "_pred.npz"))
                ip.append((z["idx"], z["pred"]))
            out[s] = (np.concatenate([i for i, _ in ip]), np.concatenate([p for _, p in ip]), [parts[f] for f in folds])
        return out


def cost_cols(runs_by_seed, params=None):
    rs = [r for _, _, runs in runs_by_seed.values() for r in runs]
    if not rs:
        return {"파라미터": f"{params:,}" if params else "", "run당 시간(분)": "", "최대 메모리(GB)": ""}
    mem = [r.get("peak_mem_gb") or 0 for r in rs]
    return {"파라미터": f"{int(np.median([r['params'] for r in rs])):,}",
            "run당 시간(분)": f"{np.mean([r['seconds'] for r in rs]) / 60:.1f}",
            "최대 메모리(GB)": f"{max(mem):.2f}" if max(mem) > 0 else "-"}


# ─────────────────────────────── 녹조 ───────────────────────────────

def algae_section(R, setting):
    z = np.load(HERE / "bundle" / "algae.npz", allow_pickle=True)
    y, k0, pcb = z["y"].astype(float), z["ly_k0"].astype(float), z["p_catboost"].astype(float)
    pfin = np.load(HERE / "refs" / "algae_refs.npz")["p_final"]
    base = pd.to_datetime(z["base_date"].astype(str))
    year = base.year.to_numpy()
    folds = list(range(2019, 2026)) if setting == "default" else [2026]
    if setting == "default":
        idx = np.flatnonzero((year >= 2019) & (year <= 2025) & (base.month >= 5) & (base.month <= 10))
    else:
        idx = np.flatnonzero(z["split"] == "test")
    assert np.isfinite(pfin[idx]).all()
    blocks = date_blocks(base[idx])
    rng = np.random.default_rng(0)
    boots = [np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]) for _ in range(NB)]
    yi, yr = y[idx], year[idx]
    pos = {v: i for i, v in enumerate(idx)}

    def score(p):
        pooled, yearly = algae_report(yi, p, yr)
        return pooled, yearly

    entries = []  # (key, label, size, {seed: pred aligned to idx}, cost)

    def add(key, label, size, preds, cost):
        if preds:
            entries.append((key, label, size, preds, cost))

    add("trivial", NAMES["trivial_algae"], "-", {0: k0[idx]}, {"파라미터": "0"})
    add("final", NAMES["final"] + " (기준 100%)", "-", {0: pfin[idx]}, {"파라미터": f"{REF_PARAMS['algae']:,}"})
    if setting == "default":
        add("catboost", NAMES["catboost"], "-", {0: pcb[idx]}, {"파라미터": "약 288,000(잎 값)"})

    def aligned(G):
        out = {}
        for s, (ii, pp, _) in G.items():
            a = np.full(len(idx), np.nan)
            a[[pos[i] for i in ii]] = pp
            if np.isfinite(a).all():
                out[s] = a
        return out

    tb = {sz: R.gather("algae", setting, "tree_budget", sz, folds) for sz in ("free", "k1500", "k10000")}
    add("tree_budget:free", NAMES["tree_budget"] + " (제한 없음)", "free", aligned(tb["free"]), cost_cols(tb["free"]))
    G = R.gather("algae", setting, "gru_free", "free", folds)
    add("gru_free", NAMES["gru_free"], "free", aligned(G), cost_cols(G))
    for sz in SIZES:
        if sz in tb and tb[sz]:
            add(f"tree_budget:{sz}", NAMES["tree_budget"] + " (예산 맞춤)", sz, aligned(tb[sz]), cost_cols(tb[sz]))
        for m in NET_MODELS:
            G = R.gather("algae", setting, m, sz, folds)
            add(f"{m}:{sz}", NAMES[m], sz, aligned(G), cost_cols(G))

    rows, scores = [], {}
    for key, label, size, preds, cost in entries:
        per = [score(p) for p in preds.values()]
        scores[key] = preds
        row = {"모델": label, "크기": size, "시드": len(preds)}
        for m in ("lRMSE", "lMAE", "NSE", "R2", "F1"):
            row[m] = fmt_ms([p[0][m] for p in per])
            row["_" + m] = np.mean([p[0][m] for p in per])
        if setting == "default":
            row["lRMSE 연평균"] = fmt_ms([p[1]["lRMSE"] for p in per])
        rows.append(row | cost)
    df = pd.DataFrame(rows)
    triv, ref = df["_lRMSE"].iloc[0], df["_lRMSE"].iloc[1]
    df.insert(4, "회수율", [f"{100 * (triv - v) / (triv - ref):.0f}%" for v in df["_lRMSE"]])
    rk = contest_rank(df[["_lRMSE", "_lMAE", "_NSE", "_R2"]].set_axis(["lRMSE", "lMAE", "NSE", "R2"], axis=1))
    df.insert(5, "대회식 순위 평균", [f"{v:.2f}" for v in rk])

    def boot(A, B):
        """B − A (합산 lRMSE), 시드 평균. A·B: {seed: pred}."""
        a_list, b_list = list(A.values()), list(B.values())
        pt = np.mean([algae_metrics(yi, b)["lRMSE"] for b in b_list]) - np.mean([algae_metrics(yi, a)["lRMSE"] for a in a_list])
        d = []
        for sel in boots:
            d.append(np.mean([np.sqrt(np.mean((yi[sel] - b[sel]) ** 2)) for b in b_list])
                     - np.mean([np.sqrt(np.mean((yi[sel] - a[sel]) ** 2)) for a in a_list]))
        lo, hi = np.percentile(d, [2.5, 97.5])
        return pt, lo, hi

    df["① 대비 lRMSE 차이 [95%]"] = [ci_str(boot(scores["final"], scores[k])) if k != "final" else "" for k, *_ in entries]
    ladder = ladder_pairs(scores)
    comps = [{"비교": n, "lRMSE 차이(뒤−앞) [95%]": ci_str(boot(scores[a], scores[b]))} for n, a, b in ladder]
    return df, pd.DataFrame(comps)


def ladder_pairs(scores):
    """이웃 비교: ① → ①ᵇ(제한 없음) → ①ᵇ(예산) → ② → ③ → ④, ③ → ⑤ → ⑤′."""
    out = []
    if "tree_budget:free" in scores:
        out.append(("① 제출 → ①ᵇ 제한 없음 (입력·구성 단순화)", "final", "tree_budget:free"))
    for sz in SIZES:
        tb = f"tree_budget:{sz}" if f"tree_budget:{sz}" in scores else "tree_budget:free"
        seq = [(f"[{sz}] ①ᵇ 제한 없음 → ①ᵇ 예산 맞춤 (크기)", "tree_budget:free", f"tree_budget:{sz}"),
               (f"[{sz}] ①ᵇ → ② (트리 → 신경망)", tb, f"gru_match:{sz}"),
               (f"[{sz}] ② → ③ (일반 → 커넥톰)", f"gru_match:{sz}", f"conn:{sz}"),
               (f"[{sz}] ③ → ④ (초파리 배선 → 재배선)", f"conn:{sz}", f"rewire:{sz}"),
               (f"[{sz}] ③ → ⑤ (학습 → 배선 고정)", f"conn:{sz}", f"conn_frozen:{sz}"),
               (f"[{sz}] ⑤ → ⑤′ (고정 커넥톰 → 고정 재배선)", f"conn_frozen:{sz}", f"rewire_frozen:{sz}")]
        out += [(n, a, b) for n, a, b in seq if a in scores and b in scores and a != b]
    return out


# ─────────────────────────────── 어선 ───────────────────────────────

def vessel_section(R, setting="days5_test20"):
    z = np.load(HERE / "bundle" / "vessel.npz")
    ref = np.load(HERE / "refs" / "vessel_refs.npz")
    ves, yv, nrec = ref["vessel"], ref["y"], ref["n_rec"]
    dv = z["day_vessel"]
    bins = row_bin(nrec)
    folds = [0, 1, 2, 3, 4]
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(ves), len(ves)) for _ in range(NB)]
    w = np.array([17, 10, 9, 6, 4, 7, 15, 8, 5, 11, 8]) / 100.0

    def mock_fast(ok, sel):
        b = bins[sel]
        nb = np.bincount(b, minlength=11)
        m = nb > 0
        acc = np.bincount(b, weights=ok[sel].astype(float), minlength=11)[m] / nb[m]
        return np.sum(w[m] * acc) / w[m].sum()

    def to_vessel(ii, pp):
        ids, pv = vessel_level(pp, dv[ii])
        assert np.array_equal(ids, ves), "선박 집합이 다름"
        return pv

    entries = []

    def add(key, label, size, preds, cost):
        if preds:
            entries.append((key, label, size, preds, cost))

    maj = np.bincount(yv).argmax()
    add("trivial", NAMES["trivial_vessel"], "-", {0: np.full(len(ves), maj)}, {"파라미터": "0"})
    add("final", NAMES["final"] + " v7 (기준 100%)", "-", {0: ref["p_final"].argmax(1)}, {"파라미터": f"{REF_PARAMS['vessel']:,}"})
    G0 = R.gather("vessel", setting, "conn", "k1500", folds)
    if G0:
        ii = next(iter(G0.values()))[0]
        add("catboost", NAMES["catboost"], "-", {0: to_vessel(ii, z["p_catboost"][ii])}, {"파라미터": "1,638,400(잎 값)"})

    def conv(G):
        return {s: to_vessel(ii, pp) for s, (ii, pp, _) in G.items()}

    tb = {sz: R.gather("vessel", setting, "tree_budget", sz, folds) for sz in ("free", "k1500")}
    add("tree_budget:free", NAMES["tree_budget"] + " (시간대 CatBoost, 제한 없음)", "free", conv(tb["free"]), cost_cols(tb["free"]))
    G = R.gather("vessel", setting, "gru_free", "free", folds)
    add("gru_free", NAMES["gru_free"], "free", conv(G), cost_cols(G))
    for sz in SIZES:
        if sz == "k1500" and tb["k1500"]:
            add("tree_budget:k1500", NAMES["tree_budget"] + " (시간대 CatBoost, 예산 맞춤)", sz, conv(tb["k1500"]), cost_cols(tb["k1500"]))
        for m in NET_MODELS:
            G = R.gather("vessel", setting, m, sz, folds)
            add(f"{m}:{sz}", NAMES[m], sz, conv(G), cost_cols(G))

    rows, scores = [], {}
    for key, label, size, preds, cost in entries:
        scores[key] = preds
        ms = [mock_score(p == yv, nrec) for p in preds.values()]
        cm = [cls_metrics(yv, p) for p in preds.values()]
        rows.append({"모델": label, "크기": size, "시드": len(preds), "모의채점": fmt_ms([m[0] for m in ms]), "_mock": np.mean([m[0] for m in ms]),
                     "선박 정확도(=micro-F1)": fmt_ms([c["acc"] for c in cm]), "_acc": np.mean([c["acc"] for c in cm]), "선박 macro-F1": fmt_ms([c["macro_f1"] for c in cm])} | cost)
    df = pd.DataFrame(rows)
    triv, refv = df["_mock"].iloc[0], df["_mock"].iloc[1]
    df.insert(4, "회수율", [f"{100 * (v - triv) / (refv - triv):.0f}%" for v in df["_mock"]])
    tri_a, ref_a = df["_acc"].iloc[0], df["_acc"].iloc[1]
    df.insert(df.columns.get_loc("선박 정확도(=micro-F1)") + 1, "회수율(micro-F1)",
              [f"{100 * (v - tri_a) / (ref_a - tri_a):.0f}%" for v in df["_acc"]])

    def acc_fast(ok, sel):
        return ok[sel].mean()

    def boot(A, B, f=mock_fast):
        a_ok = [p == yv for p in A.values()]
        b_ok = [p == yv for p in B.values()]
        allsel = np.arange(len(ves))
        pt = np.mean([f(o, allsel) for o in b_ok]) - np.mean([f(o, allsel) for o in a_ok])
        d = [np.mean([f(o, s) for o in b_ok]) - np.mean([f(o, s) for o in a_ok]) for s in boots]
        lo, hi = np.percentile(d, [2.5, 97.5])
        return pt, lo, hi

    df["① 대비 모의채점 차이 [95%]"] = [ci_str(boot(scores["final"], scores[k])) if k != "final" else "" for k, *_ in entries]
    df["① 대비 micro-F1 차이 [95%]"] = [ci_str(boot(scores["final"], scores[k], acc_fast)) if k != "final" else "" for k, *_ in entries]
    comps = [{"비교": n, "모의채점 차이(뒤−앞) [95%]": ci_str(boot(scores[a], scores[b])),
              "micro-F1 차이(뒤−앞) [95%]": ci_str(boot(scores[a], scores[b], acc_fast))} for n, a, b in ladder_pairs(scores)]
    return df, pd.DataFrame(comps)


def write(name, title, notes, df, comps):
    out = HERE / "reports"
    out.mkdir(exist_ok=True)
    show = df[[c for c in df.columns if not c.startswith("_")]].fillna("-")
    lines = [f"# {title}", "", *notes, "", "## 모델별 성능과 비용", "", show.to_markdown(index=False, disable_numparse=True), "",
             "## 이웃 비교", "", comps.to_markdown(index=False, disable_numparse=True) if len(comps) else "(비교할 결과 없음)", "",
             "`*` = 95% 구간이 0을 포함하지 않음."]
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")
    df.to_csv(out / f"{name}.csv", index=False)
    print("\n".join(lines))
    return show


def main():
    roots = sys.argv[1:] or [str(HERE / "results")] + glob.glob(str(HERE / "kaggle" / "outputs" / "*" / "out" / "results"))
    R = Runs(roots)
    common = ["기준(100%) = 대회에 낸 최종 모델, 0% = 단순 기준선. 회수율은 주 지표 기준.",
              "시드별 지표의 평균 ± 표준편차. 학습률(①′는 은닉 크기도)은 검증 손실로 고름. 시험 정답은 선택에 쓰지 않음."]
    parts = []
    df, cp = algae_section(R, "default")
    write("comp_algae_backtest", "녹조 백테스트 2019~2025 (968건, 대회 방식 합산 지표)",
          common + ["주 지표: 합산 lRMSE. ①과의 차이 구간: 같은 해 기준일 14일 블록 부트스트랩 2,000회.",
                    "① 제출 모델은 자체 특징(예보·해평 상류 포함)과 +0.08 보정을 쓰고, 나머지는 flybench 입력(특징 75개 + 지점)을 쓴다.",
                    "① 제출 모델의 +0.08은 2020~2024 잔차로 정한 값이라 이 백테스트에는 미래 정보가 조금 섞여 있다(①에 유리)."], df, cp)
    parts.append(("녹조 백테스트 lRMSE", df, "lRMSE"))
    df, cp = algae_section(R, "y2026")
    write("comp_algae_2026", "녹조 대회 2026 평가 (124건, 대회 분할)",
          common + ["학습 split=train 2,310건, 조기 종료·학습률 선택 split=valid 256건, 채점 split=test 124건(한 번만).",
                    "① 제출 모델은 실제 제출 파일(정수 세포수)을 log10(x+1)로 바꿔 채점."], df, cp)
    parts.append(("녹조 2026 lRMSE", df, "lRMSE"))
    df, cp = vessel_section(R)
    write("comp_vessel", "어선 Test A 방식 (선박 7,372척, 선박 단위 5-fold 밖 예측)",
          common + ["주 지표: 모의채점(테스트A 100척의 기록 수 분포로 가중한 선박 단위 정확도). ①과의 차이 구간: 선박 단위 부트스트랩 2,000회.",
                    "대회 지표는 선박 단위 micro-F1(= 정확도)이다. ① 제출 모델의 실제 Test A 리더보드 micro-F1은 0.64이고, 이 개발 검증(7,372척, 가중 없음)에서는 0.6027이다. "
                    "Test A 정답이 없어 다른 모델은 리더보드로 잴 수 없으므로 같은 개발 검증으로 비교한다. 회수율(micro-F1)은 micro-F1 기준 회수율이다.",
                    "① 제출 모델 v7은 전체 항적, 나머지는 시험 선박당 최대 20일(flybench days5_test20). ①ₒ CatBoost에서 이 차이의 영향은 0.0001.",
                    "fold 배정과 정답은 ① 제출 모델과 같다(refs.py 검사)."], df, cp)
    parts.append(("어선 모의채점", df, "모의채점"))
    parts.append(("어선 micro-F1", df, "선박 정확도(=micro-F1)", "회수율(micro-F1)"))
    summary(parts)


def summary(parts):
    """세 평가의 주 지표와 회수율을 모델 × 크기 한 줄로 모은다."""
    def norm(label):  # 과제마다 다른 단순 기준선·제출 모델 이름을 하나로
        for k in ("0 단순 기준선", "① 대회 제출 모델", "①ᵇ 대회 모델 구조 (제한 없음)", "①ᵇ 대회 모델 구조 (예산 맞춤)"):
            if label.startswith(k):
                return k
        if label.startswith("①ᵇ"):
            return "①ᵇ 대회 모델 구조 (제한 없음)" if "제한 없음" in label else "①ᵇ 대회 모델 구조 (예산 맞춤)"
        return label

    table = {}
    for title, df, col, *rec in parts:
        rec = rec[0] if rec else "회수율"
        for _, r in df.iterrows():
            key = (norm(r["모델"]), r["크기"])
            row = table.setdefault(key, {"모델": key[0], "크기": key[1]})
            row[title] = f"{str(r[col]).split(' ±')[0]} ({r[rec]})"
    order = ["-", "free", *SIZES]
    rows = sorted(table.values(), key=lambda r: (order.index(r["크기"]) if r["크기"] in order else 9, r["모델"]))
    out = pd.DataFrame(rows).fillna("")
    lines = ["# 대회 지표 기준 요약", "",
             "각 칸은 주 지표(시드 평균)와 회수율이다. 회수율은 단순 기준선 0%, 대회 제출 모델 100%로 놓았을 때의 위치다.",
             "녹조는 합산 lRMSE(낮을수록 좋음), 어선은 모의채점과 micro-F1(높을수록 좋음)이다. 빈칸은 아직 돌리지 않은 조합이다.",
             "어선 micro-F1은 대회 지표(선박 단위 micro-F1 = 정확도)를 개발 검증 7,372척에서 잰 값이다. ① 제출 모델은 실제 Test A 리더보드에서 0.64, 이 개발 검증에서 0.6027이다. "
             "모의채점은 같은 값을 Test A의 기록 수 분포로 가중한 것이다.",
             "자세한 지표·구간: `comp_algae_backtest.md`, `comp_algae_2026.md`, `comp_vessel.md`.", "",
             out.to_markdown(index=False, disable_numparse=True)]
    (HERE / "reports" / "comp_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
