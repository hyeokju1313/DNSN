"""①ᵇ 대회 모델 구조 + 파라미터 수를 커넥톰과 맞춤 (입력·분할·표본은 신경망 모델과 같다)

파라미터 세는 법 (실행 전에 정함)
- CatBoost 대칭 트리: 잎 값(출력 차원 포함) + 트리마다 깊이 × 2(분기 변수, 임계값)
- ExtraTrees: 내부 노드 × 2(분기 변수, 임계값) + 잎 값
- SVR: 서포트 벡터 수 × (입력 차원 + 1) + 1
- MLP: 가중치 + 바이어스
- 결측 채움·표준화 통계는 신경망의 입력 표준화처럼 세지 않는다.
예산 = 같은 크기 커넥톰 모델(③)의 학습 파라미터 수(fblib.conn_param_count).

녹조: 최종 제출 모델(final_submission_20261106)의 네 계열 앙상블과 같은 설정
  CatBoost(로그 세포수, 800회·깊이 5·학습률 0.03·L2 5·rsm 0.3·Ordered) + ExtraTrees(변화량, 600그루·잎 최소 3·max_features 0.4)
  + SVR(변화량, RBF C 5·gamma 0.005·epsilon 0.2) + Huber MLP(변화량, 64-32, 100 epoch, AdamW wd 1.0, OneCycle) 동일 가중 평균.
  학습은 기준일 4~10월 행만(최종 모델과 같음). 입력은 flybench 특징 75개 + 지점(최종 모델의 예보 특징·해평 상류 구성은 flybench 입력에 없다).
  보정 상수 +0.08은 넣지 않는다(최종 모델은 2020~2024 잔차로 정해 백테스트에 미래 정보가 섞이므로).
  SVR·MLP는 최종 모델처럼 핵심 변수(CORE 중 flybench에 있는 37개) + 결측 표시 3개 + 지점 더미 5개를 쓴다.
  크기 줄이는 순서: (1) 시드 평균을 1개로 (2) ExtraTrees 트리 수를 예산에 맞을 때까지 줄임. 하이퍼파라미터는 그대로.
  free = 줄이지 않은 구성(CatBoost·ExtraTrees 시드 5개, MLP 10개). 학습률 후보가 없으므로 검증 구간은 기록만 한다.
어선: 최종 제출 모델(v7)의 1단계 시간대 CatBoost(hour_cb: 깊이 8·L2 3·MultiClass, 같은 41개 시간대 특징)
  시간대 행으로 학습하고, 선박-일마다 시간대 log 확률을 평균해 선박-일 확률을 낸다.
  반복 수 상한: free 800(원래 설정), k1500은 예산/(트리당 파라미터)로 자른다. 검증 구간으로 조기 종료(50회)하고
  학습률은 신경망과 같은 방식으로 후보 3개(0.2·0.08·0.03) 중 선박-일 검증 손실로 고른다.

실행 (catboost·torch가 함께 있는 녹조 재현 환경):
  ../../../competition/PROB_4602_유해남조류/.venv_v5/bin/python -u budget_tree.py --task algae --budgets free,k10000,k1500 --folds all,2026 --seeds 0,1,2
  ../../../competition/PROB_4602_유해남조류/.venv_v5/bin/python -u budget_tree.py --task vessel --budgets free,k1500 --folds all --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from torch import nn

from fblib import HERE, conn_param_count, env_info, load_circuit
from tasks import TASKS
from train import fmt_t, setting_of

THREADS = 12
MODEL = "tree_budget"


def budget_of(size, d_in, n_out):
    return None if size == "free" else conn_param_count(load_circuit(size), d_in, n_out)


def cb_params(m):
    leaves = np.array(m.get_tree_leaf_counts())
    return int(m.get_leaf_values().size + 2 * np.log2(leaves).astype(int).sum())


def tree_params(t):
    tr = t.tree_
    return int(2 * (tr.node_count - tr.n_leaves) + tr.n_leaves * tr.n_outputs)


def svr_params(s):
    nsv, d = s.support_vectors_.shape
    return int(nsv * d + nsv + 1)


# ─────────────────────────────── 녹조 ───────────────────────────────

CORE = ["ly_k0", "ly_k1", "ly_k2", "age_k1", "slope1", "ly_max30", "ly_mean30", "ly_mean60", "n_zero4", "age_nonzero", "wtemp_f",
        "ph_f", "do_f", "chla_f", "tur_f", "l_mic_f", "mic_share", "clim_t", "clim_b", "anom60", "ly_lastyear", "ly_up1", "ly_up2",
        "ly_dn1", "ly_nak_mean", "ta_m7", "ta_m14", "rn_s7", "rn_s30", "ss_s7", "ws_m7", "qout_m7", "qout_trend", "qin_m7",
        "spill_s7", "fc_tavg", "fc_dt", "fc_rain_n", "fc_sky", "sf_pop_mean", "sf_dt", "sf_rain_frac", "doy_sin", "doy_cos", "h"]
CB_A = dict(iterations=800, depth=5, learning_rate=0.03, l2_leaf_reg=5, rsm=0.3, boosting_type="Ordered", verbose=0,
            allow_writing_files=False, thread_count=THREADS)
ET_N, ET_KW = 600, dict(min_samples_leaf=3, max_features=0.4, n_jobs=THREADS)
SVR_KW = dict(C=5.0, gamma=0.005, epsilon=0.2)
MLP_KW = dict(hidden=64, drop=0.3, wd=1.0, beta=0.5, epochs=100, lr=2e-3, batch=64)


class Net(nn.Module):
    def __init__(self, d, hidden, drop):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Dropout(drop), nn.Linear(hidden, hidden // 2), nn.SiLU(),
                                 nn.Dropout(drop), nn.Linear(hidden // 2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_net(A, d, seed):
    q = MLP_KW
    torch.manual_seed(seed)
    net = Net(A.shape[1], q["hidden"], q["drop"])
    opt = torch.optim.AdamW(net.parameters(), lr=q["lr"], weight_decay=q["wd"])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=q["lr"], total_steps=q["epochs"] * (len(A) // q["batch"] + 1))
    loss_fn = nn.SmoothL1Loss(beta=q["beta"])
    X, Y = torch.tensor(A, dtype=torch.float32), torch.tensor(d, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    for _ in range(q["epochs"]):
        net.train()
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), q["batch"]):
            idx = perm[i:i + q["batch"]]
            opt.zero_grad()
            loss_fn(net(X[idx]), Y[idx]).backward()
            opt.step()
            if sch.last_epoch < sch.total_steps - 1:
                sch.step()
    return net.eval()


class AlgaeEnsemble:
    """네 계열 동일 가중 평균. 반환 예측은 log10(세포수+1)."""

    def __init__(self, task):
        self.t = task
        self.feats = [str(f) for f in np.load(HERE / "bundle" / "algae.npz", allow_pickle=True)["feats"]]
        self.core = [c for c in CORE if c in self.feats]
        self.st = np.array(task.stations)
        self.station = np.load(HERE / "bundle" / "algae.npz", allow_pickle=True)["station"].astype(str)

    def frame(self, idx):
        d = pd.DataFrame(self.t.X[idx].astype(np.float64), columns=self.feats)
        d["station_id"] = self.station[idx]
        return d

    def core_matrix(self, d):
        parts = [d[self.core].values, d[["ly_up1", "ly_up2", "ly_dn1"]].isna().astype(float).values,
                 np.column_stack([(d.station_id == s).astype(float).values for s in self.st])]
        return np.column_stack(parts)

    def fit(self, idx, n_cb, n_et, n_mlp, seed, budget):
        t = self.t
        warm = idx[(t.month[idx] >= 4) & (t.month[idx] <= 10)]
        d = self.frame(warm)
        y = t.y[warm].astype(np.float64)
        dlt = y - t.ly_k0[warm]
        cols = self.feats + ["station_id"]
        self.cb = [CatBoostRegressor(random_seed=seed * 5 + i, cat_features=["station_id"], **CB_A).fit(d[cols], y) for i in range(n_cb)]
        self.svr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVR(**SVR_KW)).fit(self.core_matrix(d), dlt)
        self.pre = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        A = self.pre.fit_transform(self.core_matrix(d))
        self.mlp = [fit_net(A, dlt, seed * 10 + i) for i in range(n_mlp)]
        sid = pd.Categorical(d.station_id, categories=list(self.st)).codes
        E = np.column_stack([d[self.feats].values, sid])
        self.et = []
        for i in range(n_et):
            self.et.append(make_pipeline(SimpleImputer(strategy="median"),
                                         ExtraTreesRegressor(ET_N, random_state=seed * 5 + i, **ET_KW)).fit(E, dlt))
        parts = {"cb": sum(cb_params(m) for m in self.cb), "svr": svr_params(self.svr[-1]),
                 "mlp": sum(sum(p.numel() for p in m.parameters()) for m in self.mlp)}
        if budget is not None:  # 시드 1개인 ExtraTrees의 앞쪽 트리만 남긴다(같은 random_state로 트리 수만 줄인 숲과 같다)
            assert n_et == 1
            room = budget - sum(parts.values())
            et = self.et[0][-1]
            cum = np.cumsum([tree_params(e) for e in et.estimators_])
            keep = int(np.searchsorted(cum, room, side="right"))
            if keep < 1:
                raise ValueError(f"예산 {budget:,}에 ExtraTrees가 들어갈 자리가 없다(나머지 {parts})")
            et.estimators_ = et.estimators_[:keep]
            et.n_estimators = keep
        parts["et"] = sum(tree_params(e) for p in self.et for e in p[-1].estimators_)
        self.parts = parts
        self.n_et_trees = len(self.et[0][-1].estimators_)
        return self

    def predict(self, idx):
        t = self.t
        d = self.frame(idx)
        cols = self.feats + ["station_id"]
        k0 = t.ly_k0[idx].astype(np.float64)
        p_cb = np.clip(np.mean([m.predict(d[cols]) for m in self.cb], axis=0), 0, None)
        p_svr = np.clip(self.svr.predict(self.core_matrix(d)) + k0, 0, None)
        B = torch.tensor(self.pre.transform(self.core_matrix(d)), dtype=torch.float32)
        with torch.no_grad():
            p_mlp = np.clip(np.mean([m(B).numpy() for m in self.mlp], axis=0) + k0, 0, None)
        sid = pd.Categorical(d.station_id, categories=list(self.st)).codes
        E = np.column_stack([d[self.feats].values, sid])
        p_et = np.clip(np.mean([p.predict(E) for p in self.et], axis=0) + k0, 0, None)
        return np.mean([p_cb, p_et, p_svr, p_mlp], axis=0)


def run_algae(args, budgets, folds, seeds):
    torch.set_num_threads(THREADS)
    t = TASKS["algae"]()
    ens = AlgaeEnsemble(t)
    for size in budgets:
        budget = budget_of(size, t.d_in, t.n_out)
        for fold in folds:
            for seed in seeds:
                out = Path(args.out) / "algae" / setting_of("algae", fold) / MODEL / size / "lrfixed" / f"fold{fold}_seed{seed}.json"
                if out.exists():
                    print(f"이미 있음: {out}", flush=True)
                    continue
                t0 = time.time()
                train, val, test = t.split(fold)
                # 줄이지 않은 구성이 예산 안이면 그대로 쓰고, 넘으면 (1) 시드 1개 (2) ExtraTrees 트리 수 순서로 줄인다
                n_cb, n_et, n_mlp = 5, 5, 10
                ens.fit(train, n_cb, n_et, n_mlp, seed, None)
                if budget is not None and sum(ens.parts.values()) > budget:
                    n_cb, n_et, n_mlp = 1, 1, 1
                    ens.fit(train, n_cb, n_et, n_mlp, seed, budget)
                pv, pt = ens.predict(val), ens.predict(test)
                dv = t.y[val] - t.ly_k0[val]
                P = sum(ens.parts.values())
                res = {"task": "algae", "model": MODEL, "size": size, "fold": fold, "seed": seed, "params": P,
                       "info": {"parts": ens.parts, "budget": budget, "et_trees_per_seed": ens.n_et_trees, "n_cb": n_cb, "n_et": n_et,
                                "n_mlp": n_mlp, "bias": 0.0},
                       "config": {"lr": None}, "n_train": len(train), "n_val": len(val), "n_test": len(test),
                       "val_loss": float(np.mean((pv - t.ly_k0[val] - dv) ** 2)),
                       "test": t.metrics(test, pt), "catboost_test": t.metrics(test, t.baseline(test)),
                       "seconds": time.time() - t0, "peak_mem_gb": None, "env": env_info(torch.device("cpu"))}
                out.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out.with_name(out.stem + "_pred.npz"), idx=test, pred=pt)
                out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
                print(f"[algae {size} fold{fold} seed{seed}] 파라미터 {P:,} {ens.parts} ET {ens.n_et_trees}그루 | "
                      f"시험 lRMSE {res['test']['lRMSE']:.4f} (① CatBoost {res['catboost_test']['lRMSE']:.4f}) {fmt_t(res['seconds'])}",
                      flush=True)


# ─────────────────────────────── 어선 ───────────────────────────────

CB_V = dict(loss_function="MultiClass", depth=8, l2_leaf_reg=3, verbose=0, allow_writing_files=False, thread_count=THREADS,
            use_best_model=True, od_type="Iter", od_wait=50)
V_LRS = (0.2, 0.08, 0.03)


def day_probs(m, X, day_of_row, days):
    """시간대 log 확률을 선박-일마다 평균 → 선박-일 확률(days 순서)."""
    L = np.log(np.clip(m.predict_proba(X), 1e-12, 1))
    pos = np.searchsorted(days, day_of_row)
    S = np.zeros((len(days), L.shape[1]))
    np.add.at(S, pos, L)
    S /= np.bincount(pos, minlength=len(days))[:, None]
    S -= S.max(1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(1, keepdims=True)


def run_vessel(args, budgets, folds, seeds):
    t = TASKS["vessel"](max_days=5, max_days_test=20)
    setting = setting_of("vessel", 0, 5, 20)
    Xh = t.X
    rec_day = t.rec_day
    per_tree = 2 ** 8 * t.n_out + 2 * 8
    for size in budgets:
        budget = budget_of(size, t.d_in, t.n_out)
        cap = 800 if budget is None else min(800, budget // per_tree)
        for fold in folds:
            train, val, test = t.split(fold)
            rows = {}
            for name, idx in (("train", train), ("val", val), ("test", test)):
                mask = np.zeros(len(t.y), bool)
                mask[idx] = True
                r = np.flatnonzero(mask[rec_day])
                rows[name] = r
            for seed in seeds:
                for lr in V_LRS:
                    out = Path(args.out) / "vessel" / setting / MODEL / size / f"lr{lr:g}" / f"fold{fold}_seed{seed}.json"
                    if out.exists():
                        print(f"이미 있음: {out}", flush=True)
                        continue
                    t0 = time.time()
                    m = CatBoostClassifier(iterations=cap, learning_rate=lr, random_seed=seed, **CB_V)
                    m.fit(Xh[rows["train"]], t.y[rec_day[rows["train"]]],
                          eval_set=(Xh[rows["val"]], t.y[rec_day[rows["val"]]]))
                    Pv = day_probs(m, Xh[rows["val"]], rec_day[rows["val"]], val)
                    Pt = day_probs(m, Xh[rows["test"]], rec_day[rows["test"]], test)
                    vl = float(-np.mean(np.log(np.clip(Pv[np.arange(len(val)), t.y[val]], 1e-12, 1))))
                    tl = float(-np.mean(np.log(np.clip(Pt[np.arange(len(test)), t.y[test]], 1e-12, 1))))
                    P = cb_params(m)
                    res = {"task": "vessel", "model": MODEL, "size": size, "fold": fold, "seed": seed, "params": P,
                           "info": {"budget": budget, "iteration_cap": cap, "trees": int(m.tree_count_), "depth": 8,
                                    "train_hour_rows": int(len(rows["train"]))},
                           "config": {"lr": lr, "max_days": 5, "max_days_test": 20},
                           "n_train": len(train), "n_val": len(val), "n_test": len(test), "best_epoch": int(m.get_best_iteration()),
                           "val_loss": vl, "test_loss": tl, "test": t.metrics(test, Pt), "catboost_test": t.metrics(test, t.baseline(test)),
                           "seconds": time.time() - t0, "peak_mem_gb": None, "env": env_info(torch.device("cpu"))}
                    out.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(out.with_name(out.stem + "_pred.npz"), idx=test, pred=Pt.astype(np.float32))
                    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
                    print(f"[vessel {size} fold{fold} seed{seed} lr{lr:g}] 트리 {m.tree_count_}/{cap} 파라미터 {P:,} 검증 {vl:.4f} "
                          f"시험 macro-F1 {res['test']['macro_f1']:.4f} (① CatBoost {res['catboost_test']['macro_f1']:.4f}) "
                          f"{fmt_t(res['seconds'])}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["algae", "vessel"])
    ap.add_argument("--budgets", required=True, help="free,k1500,k10000")
    ap.add_argument("--folds", default="all", help="all, 2026(녹조 대회 분할), 또는 쉼표 목록")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()
    base = TASKS[args.task].folds
    folds = []
    for f in args.folds.split(","):
        folds += list(base) if f == "all" else [int(f)]
    seeds = [int(s) for s in args.seeds.split(",")]
    budgets = args.budgets.split(",")
    (run_algae if args.task == "algae" else run_vessel)(args, budgets, folds, seeds)


if __name__ == "__main__":
    main()
