"""기준 예측 고정 → refs/algae_refs.npz, refs/vessel_refs.npz

대회에 낸 최종 모델의 예측을 flybench 행 순서에 맞춰 저장한다. 재학습은 하지 않는다.

녹조 ① 최종 제출 모델 (final_submission_20261106, 네 계열 앙상블 + 해평 상류 구성, +0.08)
  - 2020~2025: evidence/selected_backtest_predictions.csv (정답일 < Y−1년 1월 1일 학습, flybench와 같은 1년 공백)
  - 2019: evidence/*_2018_2019.csv 두 파일을 같은 규칙(해평 = 상류 구성, 나머지 = 기본 구성, 네 계열 평균 + 0.08)으로 합침
  - 2026: 제출 파일 PROB4602_prediction.csv (pred_cells 정수 → log10(x+1))
어선 ① 최종 제출 모델 (final_submission_064, v7 c_hWdd_np)
  - 선박 단위 5-fold 밖 확률 outputs/v7/oof_c_hWdd_np.npy(보기 0 = 전체 항적)에 자연 활동 보정(평가 fold 밖에서 계수 추정)
  - fold 배정과 정답이 flybench vessel.npz와 같다(아래에서 검사)

검사: 어선 모의채점 0.5924855734(제출 기록), 녹조 2020~2025 기준일 5/1~9/3 578행 연평균 lRMSE 0.752069(제출 기록)

실행: ../../.venv/bin/python refs.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COMP = HERE.parents[2] / "competition"  # 대회 작업 폴더(DNSN 레포 밖, AI+X/competition)
ALGAE_PKG = COMP / "PROB_4602_유해남조류" / "final_submission_20261106"
VESSEL_PKG = COMP / "PROB_4601_어선사고" / "final_submission_064" / "PROB4601_model"
OUT = HERE / "refs"

# 어선 v7 자연 활동 보정 (src/v7_stack.py의 DAY_EDGES, prior_ratio와 같은 정의)
DAY_EDGES = [1.5, 3.5, 10.5, 30.5, 60.5]
K = 4


def prior_ratio(y, days, view, m):
    b = np.digitize(days, DAY_EDGES)
    r = np.ones((len(DAY_EDGES) + 1, K))
    for i in range(len(DAY_EDGES) + 1):
        qv = np.bincount(y[m & (view > 0) & (b == i)], minlength=K) + 1.0
        qn = np.bincount(y[m & (view == 0) & (b == i)], minlength=K) + 1.0
        r[i] = (qn / qn.sum()) / (qv / qv.sum())
    return r


def algae():
    z = np.load(HERE / "bundle" / "algae.npz", allow_pickle=True)
    key = pd.DataFrame({"station_id": z["station"].astype(str), "base_date": pd.to_datetime(z["base_date"].astype(str))})
    ev = ALGAE_PKG / "PROB4602_model" / "evidence"
    sel = pd.read_csv(ev / "selected_backtest_predictions.csv", parse_dates=["base_date"])
    up = pd.read_csv(ev / "upstream_augmented_predictions_2018_2019.csv", parse_dates=["base_date"])
    bl = pd.read_csv(ev / "baseline_predictions_2018_2019.csv", parse_dates=["base_date"])
    comps = ["cb", "et", "svr", "mlp"]
    assert np.allclose(sel.p, sel[comps].mean(axis=1) + 0.08)  # 구성 규칙 확인
    s19 = pd.concat([up[up.station_id == "HP"], bl[bl.station_id != "HP"]])
    s19 = s19[s19.year == 2019].assign(p=lambda d: d[comps].mean(axis=1) + 0.08)
    bt = pd.concat([sel, s19], ignore_index=True)[["station_id", "base_date", "y", "p"]]
    sub = pd.read_csv(ALGAE_PKG / "PROB4602_prediction.csv", parse_dates=["base_date"])
    sub = sub.assign(p=np.log10(sub.pred_cells.astype(float) + 1))[["station_id", "base_date", "p"]]

    p_final = np.full(len(key), np.nan)
    m = key.reset_index().merge(bt, on=["station_id", "base_date"])
    assert len(m) == len(bt) == 968, len(m)
    assert np.abs(m.y - z["y"][m["index"]]).max() < 1e-5
    p_final[m["index"]] = m.p
    m26 = key.reset_index().merge(sub, on=["station_id", "base_date"])
    assert len(m26) == 124 and (z["split"][m26["index"]] == "test").all()
    p_final[m26["index"]] = m26.p

    # 검사: 제출 기록의 연평균 lRMSE(2020~2025, 기준일 5/1~9/3)
    d = pd.to_datetime(z["base_date"].astype(str))
    yr = d.year.to_numpy()
    win = (d.month >= 5) & ((d.month < 9) | ((d.month == 9) & (d.day <= 3)))
    ok = win & (yr >= 2020) & (yr <= 2025) & np.isfinite(p_final) & (z["split"] != "test")
    lr = [np.sqrt(np.mean((z["y"][ok & (yr == Y)] - p_final[ok & (yr == Y)]) ** 2)) for Y in range(2020, 2026)]
    print(f"녹조 ① 최종: 578행 검사 n={ok.sum()} 연평균 lRMSE {np.mean(lr):.6f} (제출 기록 0.752069)")
    assert ok.sum() == 578 and abs(np.mean(lr) - 0.752069) < 1e-5
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / "algae_refs.npz", p_final=p_final.astype(np.float64))
    print(f"  → {OUT / 'algae_refs.npz'} (백테스트 968행 + 2026 124행)")


def vessel():
    v = np.load(VESSEL_PKG / "outputs" / "v7" / "views_meta.npz")
    y, days, view, fold, vid = v["y"], v["days"], v["view"], v["fold"], v["vid"]
    A = np.load(VESSEL_PKG / "outputs" / "v7" / "oof_c_hWdd_np.npy")
    P = A.copy()
    for k in range(5):
        r = prior_ratio(y, days, view, fold != k)
        s = fold == k
        P[s] = A[s] * r[np.digitize(days[s], DAY_EDGES)]
    v0 = view == 0
    ves, P0, y0, f0 = vid[v0] // 10, P[v0], y[v0], fold[v0]
    P0 = P0 / P0.sum(1, keepdims=True)

    z = np.load(HERE / "bundle" / "vessel.npz")
    dv = z["day_vessel"]
    lab = pd.Series(z["day_y"]).groupby(dv).first()
    fb_fold = pd.Series(z["day_fold"]).groupby(dv).first()
    nrec = pd.Series(np.bincount(z["rec_day"], minlength=len(dv))).groupby(dv).sum()
    assert len(ves) == len(lab) == 7372 and set(ves) == set(lab.index)
    order = np.argsort(ves)
    ves, P0, y0, f0 = ves[order], P0[order], y0[order], f0[order]
    assert np.array_equal(lab.reindex(ves).to_numpy(), y0), "정답이 다름"
    assert np.array_equal(fb_fold.reindex(ves).to_numpy(), f0), "fold 배정이 다름"

    from comp_metrics import mock_score
    s, se, _ = mock_score(P0.argmax(1) == y0, nrec.reindex(ves).to_numpy())
    print(f"어선 ① 최종(v7 c_hWdd_np): 모의채점 {s:.10f} ± {se:.4f} (제출 기록 0.5924855734), 선박 정확도 {np.mean(P0.argmax(1) == y0):.4f}")
    assert abs(s - 0.5924855734475649) < 1e-12
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / "vessel_refs.npz", vessel=ves, y=y0, fold=f0, p_final=P0, n_rec=nrec.reindex(ves).to_numpy())
    print(f"  → {OUT / 'vessel_refs.npz'} (선박 7,372척)")


if __name__ == "__main__":
    algae()
    vessel()
