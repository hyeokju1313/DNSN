#!/usr/bin/env python3
"""2단계: Test A(업종 4종) 학습 이어가기 — 03 기준선의 문제를 보완한 HGB 비교

03 기준선에서 확인한 문제와 보완
  1. 실제 Test A는 기록이 매우 적은데(1~2시간 27%), 전체 기록으로만 학습·평가함
     -> 희소 증강(학습 선박 기록을 Test A 분포대로 잘라 만든 복사본 추가) + 희소 모의 평가
  2. 대회 지표는 정확도(micro-F1)인데 클래스 균형 가중치로 학습함 -> 가중치 없음
  3. 학습 정확도 0.99 vs 시험 0.58 (과적합, 선박 지문 암기)
     -> 내부 검증 선박(학습 선박의 15%)의 손실로 규제 강도·반복 횟수 선택
  4. 위치 의존 -> 위치를 거칠게/제외한 변형과, 학습에 없던 지역 폴드로 점검

평가: 선박 단위 5-fold(03과 같은 폴드)
  - 희소 모의 정확도(주 지표): 시험 폴드 선박을 Test A 기록 수 분포로 자른 표본 3개(rep 0~2)의 정확도
  - 전체 기록 정확도, macro-F1, 모의채점, 학습 정확도, 선박 단위 쌍체 부트스트랩
실행: DNSN .venv python
출력: reports/results.json, reports/results_table.csv, data/predictions.parquet
"""
import os
import json
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROJ = os.path.dirname(ROOT)
F03 = os.path.join(PROJ, "03_조업형태_특징", "data")
DATA, REP = os.path.join(ROOT, "data"), os.path.join(ROOT, "reports")

CLASSES = np.array(["연안복합", "자망", "채낚기연승낚시", "통발"])          # sklearn 정렬 순서
NON_FEAT = {"rfid_id", "fishing_code", "also_in_train", "low_data", "in_testA_sample", "in_testB_sample", "rep", "fold", "rfold"}
LOC = ["home_lon", "home_lat", "op_lon_med", "op_lat_med"]
BIN_EDGES = [0, 1, 2, 5, 10, 20, 40, 80, 160, 320, 640, 10 ** 9]
TESTA_COUNTS = np.array([17, 10, 9, 6, 4, 7, 15, 8, 5, 11, 8])
EVAL_REPS, AUG1, AUG2 = [0, 1, 2], [3, 4, 5], [3, 4, 5, 6, 7, 8]
BASE = dict(max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0)    # 03 기준선과 같음
TUNE_GRID = [dict(max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0),
             dict(max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0),
             dict(max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=10.0),
             dict(max_leaf_nodes=7, min_samples_leaf=200, l2_regularization=10.0)]
MAX_ITER = 600


def mock_score(correct, n_rec):
    w = TESTA_COUNTS / TESTA_COUNTS.sum()
    b = np.digitize(n_rec, BIN_EDGES[1:], right=True)
    nb = np.bincount(b, minlength=len(w))
    ok = nb > 0
    acc = np.bincount(b, weights=correct.astype(float), minlength=len(w))[ok] / nb[ok]
    return float((w[ok] * acc).sum() / w[ok].sum())


def boot_diff(a, b, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = b[idx].mean(1) - a[idx].mean(1)
    return round(float((b.mean() - a.mean()) * 100), 2), [round(float(x * 100), 2) for x in np.quantile(d, [0.05, 0.95])]


def load_data():
    full = pd.read_parquet(os.path.join(F03, "vessel_features_train.parquet"))
    full["rfid_id"] = full.rfid_id.astype(str)
    folds = pd.read_csv(os.path.join(DATA, "folds.csv"), dtype={"rfid_id": str})
    full = full.merge(folds[["rfid_id", "fold"]], on="rfid_id")
    # 미학습 지역 폴드: 모항 1도 격자 단위로 묶어 나눔 (모항 없는 선박은 각자 한 묶음)
    cell = (np.floor(full.home_lon).astype("Int64").astype(str) + "_" + np.floor(full.home_lat).astype("Int64").astype(str))
    grp = np.where(full.home_lon.isna(), "na_" + full.rfid_id, cell)
    rf = np.zeros(len(full), int)
    for f, (_, b) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(full, full.fishing_code, grp)):
        rf[b] = f
    full["rfold"] = rf
    sp_ = pd.read_parquet(os.path.join(DATA, "sparse_features.parquet"))
    sp_["rfid_id"] = sp_.rfid_id.astype(str)
    sp_ = sp_.merge(full[["rfid_id", "fishing_code", "fold", "rfold"]], on="rfid_id")
    feats = [c for c in full.columns if c not in NON_FEAT]
    return full, sp_, feats


def coarse(df, step=0.5):
    df = df.copy()
    for c in LOC:
        df[c] = np.floor(df[c] / step) * step
    return df


def hgb(params, n_iter, balanced=False):
    return HistGradientBoostingClassifier(max_iter=n_iter, learning_rate=0.05, class_weight="balanced" if balanced else None,
                                          early_stopping=False, random_state=0, **params)


def tune(tr, trf, feats, y, seed):
    """학습 선박의 15%를 검증 선박으로 떼어, 검증 선박의 희소+전체 행 로그손실로 (설정, 반복 수) 선택"""
    ids = trf.rfid_id.values
    val = set(np.random.default_rng(seed).choice(ids, int(len(ids) * 0.15), replace=False))
    is_val = tr.rfid_id.isin(val).values
    yi = np.searchsorted(CLASSES, y)
    best = None
    for p in TUNE_GRID:
        m = hgb(p, MAX_ITER).fit(tr.loc[~is_val, feats], y[~is_val])
        yv = yi[is_val]
        for it, P in enumerate(m.staged_predict_proba(tr.loc[is_val, feats]), start=1):
            if it % 20:
                continue
            ll = -np.log(P[np.arange(len(P)), yv] + 1e-9).mean()
            if best is None or ll < best[0]:
                best = (ll, p, it)
    return best[1], best[2]


def run(full, sp_, feats, fold_col="fold", aug=None, balanced=False, tuned=False, coarse_loc=False, label_shuffle=False):
    out = []
    for f in range(5):
        trf, tef = full[full[fold_col] != f], full[full[fold_col] == f]
        tes = sp_[(sp_[fold_col] == f) & sp_.rep.isin(EVAL_REPS)]
        tr = pd.concat([trf, sp_[(sp_[fold_col] != f) & sp_.rep.isin(aug)]]) if aug else trf
        if coarse_loc:
            tr, tef, tes = coarse(tr), coarse(tef), coarse(tes)
        y = tr.fishing_code.values
        if label_shuffle:                                  # 선박 단위로 라벨을 섞음 (같은 배의 복사본은 같은 가짜 라벨)
            lab = trf.set_index("rfid_id").fishing_code
            fake = pd.Series(np.random.default_rng(f).permutation(lab.values), index=lab.index)
            y = fake.reindex(tr.rfid_id).values
        params, n_iter = tune(tr, trf, feats, y, seed=100 + f) if tuned else (BASE, 400)
        m = hgb(params, n_iter, balanced).fit(tr[feats], y)
        out.append(dict(p_full=m.predict_proba(tef[feats]), p_sparse=m.predict_proba(tes[feats]),
                        id_full=tef.rfid_id.values, id_sparse=tes.rfid_id.values, rep_sparse=tes.rep.values,
                        train_acc=accuracy_score(trf.fishing_code, m.predict((coarse(trf) if coarse_loc else trf)[feats])),
                        setting=f"leaf {params['max_leaf_nodes']}, min {params['min_samples_leaf']}, l2 {params['l2_regularization']}, iter {n_iter}"))
    return out


def summarize(name, r, full, sp_):
    lab = full.set_index("rfid_id").fishing_code
    pf = pd.concat([pd.DataFrame(o["p_full"], index=o["id_full"]) for o in r])
    ps = pd.concat([pd.DataFrame(o["p_sparse"], index=pd.MultiIndex.from_arrays([o["id_sparse"], o["rep_sparse"]])) for o in r])
    yf, pred_f = lab.reindex(pf.index).values, CLASSES[pf.values.argmax(1)]
    ys, pred_s = lab.reindex(ps.index.get_level_values(0)).values, CLASSES[ps.values.argmax(1)]
    sp_n = sp_.set_index(["rfid_id", "rep"]).n_rows.reindex(ps.index).values
    rep_acc = pd.Series(pred_s == ys).groupby(ps.index.get_level_values(1)).mean()
    res = {"model": name,
           "희소모의_정확도": round(float((pred_s == ys).mean()), 4),
           "희소모의_표본간sd": round(float(rep_acc.std()), 4),
           "희소모의_macroF1": round(float(f1_score(ys, pred_s, average="macro")), 4),
           "희소모의_모의채점": round(mock_score(pred_s == ys, sp_n), 4),
           "전체기록_정확도": round(float((pred_f == yf).mean()), 4),
           "전체기록_macroF1": round(float(f1_score(yf, pred_f, average="macro")), 4),
           "전체기록_모의채점": round(mock_score(pred_f == yf, full.set_index("rfid_id").n_rows.reindex(pf.index).values), 4),
           "학습_정확도": round(float(np.mean([o["train_acc"] for o in r])), 4),
           "희소모의_업종별F1": dict(zip(CLASSES, np.round(f1_score(ys, pred_s, average=None, labels=CLASSES), 3).tolist())),
           "희소모의_예측분포": {k: round(float(v), 3) for k, v in pd.Series(pred_s).value_counts(normalize=True).items()},
           "폴드별_설정": [o["setting"] for o in r]}
    corr = pd.Series(pred_s == ys, index=ps.index).groupby(level=0).mean()
    pred_df = pd.DataFrame({"model": name, "rfid_id": ps.index.get_level_values(0), "rep": ps.index.get_level_values(1),
                            "y": ys, "pred": pred_s, "conf": ps.values.max(1), "n_rows": sp_n})
    return res, corr, pred_df


def main():
    os.makedirs(REP, exist_ok=True)
    t0 = time.time()
    full, sp_, feats = load_data()
    noloc = [c for c in feats if c not in LOC]
    print(f"선박 {len(full)}, 희소 표본 {len(sp_)}, 특징 {len(feats)}", flush=True)
    plan = [
        ("A. 03 기준선 (균형 가중치)", lambda: run(full, sp_, feats, balanced=True)),
        ("B. 가중치 없음", lambda: run(full, sp_, feats)),
        ("C. B + 희소 증강", lambda: run(full, sp_, feats, aug=AUG1)),
        ("D. C + 위치 0.5도로 거칠게", lambda: run(full, sp_, feats, aug=AUG1, coarse_loc=True)),
        ("E. C, 위치 특징 제외", lambda: run(full, sp_, noloc, aug=AUG1)),
        ("F. C + 규제·반복 수 선택", lambda: run(full, sp_, feats, aug=AUG1, tuned=True)),
        ("G. F + 희소 증강 2배", lambda: run(full, sp_, feats, aug=AUG2, tuned=True)),
        ("H. 점검: G 라벨 뒤섞기", lambda: run(full, sp_, feats, aug=AUG2, tuned=True, label_shuffle=True)),
        ("R1. 미학습 지역 폴드: C", lambda: run(full, sp_, feats, fold_col="rfold", aug=AUG1)),
        ("R2. 미학습 지역 폴드: G", lambda: run(full, sp_, feats, fold_col="rfold", aug=AUG2, tuned=True)),
        ("R3. 미학습 지역 폴드: G, 위치 거칠게", lambda: run(full, sp_, feats, fold_col="rfold", aug=AUG2, tuned=True, coarse_loc=True)),
    ]
    results, corr, preds = [], {}, []
    for name, fn in plan:
        t1 = time.time()
        res, c, p = summarize(name, fn(), full, sp_)
        res["초"] = round(time.time() - t1, 1)
        results.append(res)
        corr[name] = c
        preds.append(p)
        print(json.dumps({k: res[k] for k in ("model", "희소모의_정확도", "희소모의_모의채점", "전체기록_정확도", "전체기록_모의채점",
                                              "희소모의_macroF1", "학습_정확도", "초")}, ensure_ascii=False), flush=True)

    n = [r["model"] for r in results]
    ids = corr[n[0]].index
    comp = {}
    for a, b in [(0, 1), (1, 2), (2, 3), (2, 4), (2, 5), (5, 6), (0, 6), (8, 9), (9, 10)]:
        d, ci = boot_diff(corr[n[a]].reindex(ids).values, corr[n[b]].reindex(ids).values)
        comp[f"{n[b]} − {n[a]}"] = {"차이_%p": d, "90%구간": ci, "유의": not (ci[0] <= 0 <= ci[1])}
    out = {"설정": {"특징수": len(feats), "희소평가_rep": EVAL_REPS, "증강": {"기본": AUG1, "2배": AUG2},
                  "규제_후보": TUNE_GRID, "최대반복": MAX_ITER},
           "결과": results, "비교(희소모의, 선박단위 부트스트랩)": comp, "총_초": round(time.time() - t0, 1)}
    with open(os.path.join(REP, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in results]).to_csv(
        os.path.join(REP, "results_table.csv"), index=False, encoding="utf-8-sig")
    pd.concat(preds).to_parquet(os.path.join(DATA, "predictions.parquet"), index=False)
    print(json.dumps(comp, ensure_ascii=False, indent=1))
    print(f"총 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
