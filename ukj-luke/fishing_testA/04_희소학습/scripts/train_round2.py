#!/usr/bin/env python3
"""3단계: 1차(train_testA.py) 약점 보완 — 주변 선박 업종 비율(공간 이웃 사전확률)

1차에서 남은 약점
  1. 위치 의존: 미학습 지역 폴드에서 0.57 -> 0.50~0.52. 원 좌표(경도·위도 숫자)를 외우는 방식이라
     처음 보는 격자에서는 정보가 사라짐.
  2. 통발 F1 0.15.
보완
  - 모항(정지 위치)·조업 해역 주변 반경(가우스 커널 5/20/60km, 해역은 20km)의 학습 선박 업종 비율과
    선박 밀도를 특징으로 추가.
  - 학습 선박의 이웃 비율은 학습 폴드 안을 다시 5묶음으로 나눠 '다른 묶음 선박'으로만 계산(폴드 밖 계산).
    처음 버전은 자기 자신만 빼는 방식(leave-one-out)이었는데, 같은 항구 배들은 합계가 같아서
    '자기 업종 비율이 살짝 낮으면 그 업종'이라는 누수가 생김(학습 정확도 0.999, 라벨 뒤섞기 0.447).
    -> logs/train_round2_중단_LOO누수.log
  - 넓은 반경은 처음 보는 격자에서도 인접 지역 정보를 줌 -> 미학습 지역에서 덜 떨어지는지 확인.
  - 원 좌표를 빼고 이웃 비율만 쓰는 변형도 비교.
  - 점검: 라벨 뒤섞기(이웃 비율도 가짜 라벨로 계산) -> 누수 없으면 0.495 근처.
모델은 1차 F와 같음(가중치 없음 + 희소 증강 rep3~5 + 규제·반복 수 선택).

실행: DNSN .venv python
출력: reports/results_round2.json, reports/results_round2_table.csv, data/predictions_round2.parquet
"""
import os
import json
import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from train_testA import (CLASSES, LOC, AUG1, EVAL_REPS, DATA, REP, load_data, tune, hgb, summarize, boot_diff)

BW_HOME = [5.0, 20.0, 60.0]
BW_OP = [20.0]
ALPHA = 2.0          # 이웃이 적을 때 전체 업종 비율 쪽으로 당기는 강도 (가상 선박 수)
CHUNK = 2000


def _prior(q, ref, yref, lon, lat, bws, tag, scale=1.0):
    """q 각 행의 위치 주변 ref 선박 업종 비율과 밀도. scale: 참조 선박 수 차이 보정(밀도에만 적용)."""
    cols = [f"{tag}{int(b)}_{c}" for b in bws for c in list(CLASSES) + ["밀도"]]
    out = np.full((len(q), len(cols)), np.nan, np.float32)
    rl, ra = ref[lon].values, ref[lat].values
    rok = ~(np.isnan(rl) | np.isnan(ra))
    rl, ra = rl[rok], ra[rok]
    oh = (np.asarray(yref, dtype=object)[rok][:, None] == CLASSES[None]).astype(np.float64)
    pri = oh.mean(0)
    ql, qa = q[lon].values, q[lat].values
    qi = np.where(~(np.isnan(ql) | np.isnan(qa)))[0]
    for s in range(0, len(qi), CHUNK):
        ii = qi[s:s + CHUNK]
        cosl = np.cos(np.radians(qa[ii]))[:, None]
        d2 = ((ql[ii][:, None] - rl[None]) * cosl * 111.32) ** 2 + ((qa[ii][:, None] - ra[None]) * 110.574) ** 2
        for j, b in enumerate(bws):
            W = np.exp(-d2 / (2 * b * b))
            n = W.sum(1)
            p = (W @ oh + ALPHA * pri) / (n + ALPHA)[:, None]
            out[ii, j * 5:j * 5 + 4] = p
            out[ii, j * 5 + 4] = np.log1p(n * scale)
    return pd.DataFrame(out, columns=cols, index=q.index)


def add_prior(train_dfs, test_dfs, trf, yref, seed, k_inner=5):
    """train_dfs(학습 행): 학습 선박을 k_inner 묶음으로 나눠 다른 묶음 선박만 참조(폴드 밖).
    test_dfs(시험 행): 학습 선박 전체 참조. 참조 = 학습 폴드 선박의 전체 기록 위치 + 라벨(yref)."""
    yref = np.asarray(yref, dtype=object)
    inner = pd.Series(np.random.default_rng(seed).integers(0, k_inner, len(trf)), index=trf.rfid_id.values)
    scale = k_inner / (k_inner - 1)

    def feats_for(d, ref, yr, sc):
        a = _prior(d, ref, yr, "home_lon", "home_lat", BW_HOME, "nb_home", sc)
        b = _prior(d, ref, yr, "op_lon_med", "op_lat_med", BW_OP, "nb_op", sc)
        return pd.concat([a, b], axis=1)

    res = []
    for d in train_dfs:
        g = inner.reindex(d.rfid_id.values).values
        parts = []
        for k in range(k_inner):
            rm = inner.values != k
            parts.append(feats_for(d[g == k], trf[rm], yref[rm], scale))
        res.append(pd.concat([d, pd.concat(parts).reindex(d.index)], axis=1))
    for d in test_dfs:
        res.append(pd.concat([d, feats_for(d, trf, yref, 1.0)], axis=1))
    pc = [c for c in res[0].columns if c.startswith("nb_")]
    return res, pc


def run2(full, sp_, feats, fold_col="fold", prior=False, drop_loc=False, label_shuffle=False):
    out = []
    for f in range(5):
        trf, tef = full[full[fold_col] != f], full[full[fold_col] == f]
        tes = sp_[(sp_[fold_col] == f) & sp_.rep.isin(EVAL_REPS)]
        tr = pd.concat([trf, sp_[(sp_[fold_col] != f) & sp_.rep.isin(AUG1)]], ignore_index=True)
        lab = trf.set_index("rfid_id").fishing_code
        if label_shuffle:
            lab = pd.Series(np.random.default_rng(f).permutation(lab.values), index=lab.index)
        y = lab.reindex(tr.rfid_id).values
        fs = [c for c in feats if not (drop_loc and c in LOC)]
        if prior:
            (tr, trf_x, tef, tes), pc = add_prior([tr, trf], [tef, tes], trf, lab.reindex(trf.rfid_id).values, seed=200 + f)
            fs = fs + pc
        else:
            trf_x = trf
        params, n_iter = tune(tr, trf, fs, y, seed=100 + f)
        m = hgb(params, n_iter).fit(tr[fs], y)
        out.append(dict(p_full=m.predict_proba(tef[fs]), p_sparse=m.predict_proba(tes[fs]),
                        id_full=tef.rfid_id.values, id_sparse=tes.rfid_id.values, rep_sparse=tes.rep.values,
                        train_acc=accuracy_score(trf.fishing_code, m.predict(trf_x[fs])),
                        setting=f"leaf {params['max_leaf_nodes']}, min {params['min_samples_leaf']}, l2 {params['l2_regularization']}, iter {n_iter}"))
        print(f"    fold {f}: {out[-1]['setting']}", flush=True)
    return out


def main():
    t0 = time.time()
    full, sp_, feats = load_data()
    print(f"선박 {len(full)}, 희소 표본 {len(sp_)}, 특징 {len(feats)}", flush=True)
    plan = [
        ("F. 1차 제출 후보 (재현)", lambda: run2(full, sp_, feats)),
        ("K. F + 주변 선박 업종 비율", lambda: run2(full, sp_, feats, prior=True)),
        ("L. K, 원 좌표 제외", lambda: run2(full, sp_, feats, prior=True, drop_loc=True)),
        ("M. 점검: K 라벨 뒤섞기", lambda: run2(full, sp_, feats, prior=True, label_shuffle=True)),
        ("RF. 미학습 지역 폴드: F", lambda: run2(full, sp_, feats, fold_col="rfold")),
        ("RK. 미학습 지역 폴드: K", lambda: run2(full, sp_, feats, fold_col="rfold", prior=True)),
        ("RL. 미학습 지역 폴드: L", lambda: run2(full, sp_, feats, fold_col="rfold", prior=True, drop_loc=True)),
    ]
    results, corr, preds = [], {}, []
    for name, fn in plan:
        t1 = time.time()
        print(f"[{name}]", flush=True)
        res, c, p = summarize(name, fn(), full, sp_)
        res["초"] = round(time.time() - t1, 1)
        results.append(res)
        corr[name] = c
        preds.append(p)
        print(json.dumps({k: res[k] for k in ("model", "희소모의_정확도", "희소모의_모의채점", "전체기록_정확도", "전체기록_모의채점",
                                              "희소모의_macroF1", "희소모의_업종별F1", "학습_정확도", "초")}, ensure_ascii=False), flush=True)
    n = [r["model"] for r in results]
    ids = corr[n[0]].index
    comp = {}
    for a, b in [(0, 1), (0, 2), (1, 2), (4, 5), (4, 6), (5, 6)]:
        d, ci = boot_diff(corr[n[a]].reindex(ids).values, corr[n[b]].reindex(ids).values)
        comp[f"{n[b]} − {n[a]}"] = {"차이_%p": d, "90%구간": ci, "유의": not (ci[0] <= 0 <= ci[1])}
    out = {"설정": {"이웃_반경_모항_km": BW_HOME, "이웃_반경_해역_km": BW_OP, "alpha": ALPHA, "증강": AUG1},
           "결과": results, "비교(희소모의, 선박단위 부트스트랩)": comp, "총_초": round(time.time() - t0, 1)}
    with open(os.path.join(REP, "results_round2.json"), "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1, default=str)
    pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in results]).to_csv(
        os.path.join(REP, "results_round2_table.csv"), index=False, encoding="utf-8-sig")
    pd.concat(preds).to_parquet(os.path.join(DATA, "predictions_round2.parquet"), index=False)
    print(json.dumps(comp, ensure_ascii=False, indent=1))
    print(f"총 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
