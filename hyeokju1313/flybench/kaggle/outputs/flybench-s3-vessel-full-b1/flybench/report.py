"""벤치마크 결과 집계 → reports/{task}_{setting}.md, .csv

1) (모델, 크기, fold, 시드)마다 학습률 후보 중 검증 손실이 가장 낮은 run을 고른다.
   ①′(gru_free)은 은닉 크기와 학습률을 함께 검증 손실로 고른다. 시험 점수는 선택에 쓰지 않는다.
2) 시험 점수: 어선은 fold·시드별 macro-F1·정확도, 녹조는 연도별 지표의 연평균(①과 같은 방식)을 시드별로 내고
   시드 평균 ± 표준편차를 보고한다.
3) 이웃한 모델 비교(①→①′→②→③→④, 크기별)와 ③ vs ①을 쌍체 부트스트랩 1,000회로 검정한다.
   어선은 선박 단위로, 녹조는 연도 안에서 조합 단위로 다시 뽑는다. 같은 재표본에서 시드별 차이를 평균한다.

실행: python report.py [결과 폴더 ...]   (기본: results 와 kaggle/outputs/*/out/results)
"""
from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from fblib import HERE
from tasks import TASKS, algae_metrics

B = 1000
NAMES = {"catboost": "① CatBoost", "gru_free": "①′ GRU(크기 자유)", "gru_match": "② GRU(크기 맞춤)",
         "conn": "③ 커넥톰", "rewire": "④ 재배선"}


def load_runs(roots):
    rows = []
    for root in roots:
        for f in glob.glob(str(Path(root) / "**" / "fold*_seed*.json"), recursive=True):
            r = json.loads(Path(f).read_text())
            setting = Path(f).parts[-5]
            r["setting"], r["path"] = setting, f
            rows.append(r)
    return rows


def select(rows):
    """(task, setting, model, size, fold, seed) → 검증 손실 최소 run. gru_free는 size를 'free'로 묶는다."""
    best = {}
    for r in rows:
        size = "free" if r["model"] == "gru_free" else r["size"]
        k = (r["task"], r["setting"], r["model"], size, r["fold"], r["seed"])
        if k not in best or r["val_loss"] < best[k]["val_loss"]:
            best[k] = r
    return best


def macro_f1(y, p, k=4):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))


class Scorer:
    def __init__(self, task):
        self.t = TASKS[task]()
        self.task = task

    def preds(self, run):
        z = np.load(run["path"].replace(".json", "_pred.npz"))
        return z["idx"], z["pred"]

    def score(self, idx, pred):
        if self.task == "vessel":
            y = self.t.y[idx]
            p = pred.argmax(1)
            return {"macro_f1": macro_f1(y, p), "acc": float(np.mean(y == p))}
        years = self.t.year[idx]
        ms = [algae_metrics(self.t.y[idx][years == Y].astype(float), pred[years == Y].astype(float)) for Y in np.unique(years)]
        return {k: float(np.mean([m[k] for m in ms])) for k in ("lRMSE", "lMAE", "NSE", "R2corr", "F1")}

    def groups(self, idx):
        return self.t.vessel[idx] if self.task == "vessel" else self.t.year[idx]


def gather(best, task, setting, model, size, seeds):
    """시드별로 모든 fold의 시험 예측을 이어 붙인 (idx, pred)."""
    out = {}
    for s in seeds:
        parts = [best[k] for k in best if k[:4] == (task, setting, model, size) and k[5] == s]
        if not parts:
            continue
        sc = Scorer.cache[task]
        ip = [sc.preds(r) for r in sorted(parts, key=lambda r: str(r["fold"]))]
        out[s] = (np.concatenate([i for i, _ in ip]), np.concatenate([p for _, p in ip]))
    return out


def catboost_preds(task, idx):
    t = Scorer.cache[task].t
    return t.p_catboost[idx]


def boot_diff(task, A: dict, Bm: dict, metric, rng):
    """A, Bm: seed → (idx, pred). 공통 시드·공통 시험 행에서 (B − A) 차이의 점추정과 95% 구간."""
    sc = Scorer.cache[task]
    seeds = sorted(set(A) & set(Bm))
    if not seeds:
        return None
    idx0 = A[seeds[0]][0]
    order = {s: (np.argsort(A[s][0]), np.argsort(Bm[s][0])) for s in seeds}
    for s in seeds:
        assert np.array_equal(np.sort(A[s][0]), np.sort(Bm[s][0])) and np.array_equal(np.sort(A[s][0]), np.sort(idx0))
    idx = np.sort(idx0)
    PA = {s: A[s][1][order[s][0]] for s in seeds}
    PB = {s: Bm[s][1][order[s][1]] for s in seeds}
    point = np.mean([sc.score(idx, PB[s])[metric] - sc.score(idx, PA[s])[metric] for s in seeds])
    g = sc.groups(idx)
    if task == "vessel":
        ug, inv = np.unique(g, return_inverse=True)
        members = [np.where(inv == i)[0] for i in range(len(ug))]
    diffs = []
    for _ in range(B):
        if task == "vessel":
            pick = rng.integers(0, len(members), len(members))
            sel = np.concatenate([members[i] for i in pick])
        else:
            sel = np.concatenate([rng.choice(np.where(g == Y)[0], (g == Y).sum()) for Y in np.unique(g)])
        diffs.append(np.mean([sc.score(idx[sel], PB[s][sel])[metric] - sc.score(idx[sel], PA[s][sel])[metric] for s in seeds]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return point, lo, hi


Scorer.cache = {}


def main():
    roots = sys.argv[1:] or [str(HERE / "results")] + glob.glob(str(HERE / "kaggle" / "outputs" / "*" / "out" / "results"))
    rows = load_runs(roots)
    best = select(rows)
    outdir = HERE / "reports"
    outdir.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    for task, setting in sorted({(k[0], k[1]) for k in best}):
        Scorer.cache.setdefault(task, Scorer(task))
        sc = Scorer.cache[task]
        metric = "macro_f1" if task == "vessel" else "lRMSE"
        keys = [k for k in best if k[:2] == (task, setting)]
        seeds = sorted({k[5] for k in keys})
        sizes = sorted({k[3] for k in keys if k[2] != "gru_free"}, key=lambda s: ("k1500", "k10000", "full").index(s))
        lines = [f"# {task} / {setting}", "", f"선택 기준: 검증 손실. 시드 {seeds}. 시험 지표는 시드 평균 ± 표준편차.", ""]
        table = []

        def summarize(model, size):
            P = gather(best, task, setting, model, size, seeds)
            if not P:
                return None, None
            per_seed = [sc.score(i, p) for i, p in P.values()]
            runs = [best[k] for k in keys if k[2] == model and k[3] == size]
            row = {"모델": NAMES[model], "크기": size, "학습 파라미터": f"{int(np.median([r['params'] for r in runs])):,}",
                   "시드 수": len(P), "fold 수": len({r["fold"] for r in runs}),
                   **{m: f"{np.mean([s[m] for s in per_seed]):.4f} ± {np.std([s[m] for s in per_seed]):.4f}" for m in per_seed[0]},
                   "run당 시간(분)": round(float(np.mean([r["seconds"] for r in runs])) / 60, 1),
                   "최고 epoch 중앙값": float(np.median([r["best_epoch"] for r in runs])),
                   "고른 학습률": ",".join(sorted({f"{r['config']['lr']:g}" for r in runs})),
                   "최대 메모리(GB)": max([r["peak_mem_gb"] or 0 for r in runs])}
            if model == "gru_free":
                row["고른 은닉"] = ",".join(sorted({r["size"] for r in runs}, key=lambda s: int(s[1:])))
            return row, P

        free_row, FREE = summarize("gru_free", "free")
        any_idx = next(iter(FREE.values()))[0] if FREE else None
        if any_idx is not None:
            cb = {s: (any_idx, catboost_preds(task, any_idx)) for s in seeds}
            cbs = sc.score(any_idx, catboost_preds(task, any_idx))
            table.append({"모델": NAMES["catboost"], "크기": "-", **{m: f"{v:.4f}" for m, v in cbs.items()}})
            table.append(free_row)
        comps = []
        for size in sizes:
            Ps = {}
            for model in ("gru_match", "conn", "rewire"):
                row, P = summarize(model, size)
                if row:
                    table.append(row)
                    Ps[model] = P
            pairs = [("① → ①′", cb, FREE), ("①′ → ②", FREE, Ps.get("gru_match")), ("② → ③", Ps.get("gru_match"), Ps.get("conn")),
                     ("③ → ④", Ps.get("conn"), Ps.get("rewire")), ("① → ③", cb, Ps.get("conn"))] if FREE else []
            for name, A, Bm in pairs:
                if A and Bm and not (name == "① → ①′" and size != sizes[0]):
                    r = boot_diff(task, A, Bm, metric, rng)
                    if r:
                        comps.append({"크기": size if "①′" not in name or "②" in name else "-", "비교": name,
                                      f"{metric} 차이(뒤−앞)": f"{r[0]:+.4f}", "95% 구간": f"[{r[1]:+.4f}, {r[2]:+.4f}]",
                                      "0 포함": "예" if r[1] <= 0 <= r[2] else "아니오"})
        df = pd.DataFrame(table)
        lines += ["## 성능과 비용", "", df.to_markdown(index=False, disable_numparse=True), "", "## 이웃 비교 (쌍체 부트스트랩)", "",
                  pd.DataFrame(comps).to_markdown(index=False, disable_numparse=True) if comps else "(비교할 결과 없음)", ""]
        name = f"{task}_{setting}"
        (outdir / f"{name}.md").write_text("\n".join(lines))
        df.to_csv(outdir / f"{name}.csv", index=False)
        print("\n".join(lines))


if __name__ == "__main__":
    main()
