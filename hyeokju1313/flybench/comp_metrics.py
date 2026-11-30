"""대회 지표 계산 (METRICS.md 6절 코드를 모듈로 옮긴 것). numpy·pandas만 쓴다.

녹조: 대회 순위 지표 lRMSE·lMAE·NSE·R²(음의 상관·상수 예측은 0)와 보조 F1. 합산(대회 방식)과 연평균을 함께 낸다.
어선 Test A: 선박-일 확률을 선박마다 로그 확률 평균으로 합친 뒤 선박 단위 정확도(= micro-F1)와
테스트A 기록 수 분포로 가중한 모의채점.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------- 유해남조류 ----------
def algae_metrics(y_log, p_log, thr=10_000):
    y_log = np.asarray(y_log, float)
    p_log = np.asarray(p_log, float)
    t, p = 10 ** y_log - 1, 10 ** p_log - 1
    nse = 1 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2)
    r = np.corrcoef(t, p)[0, 1] if p.std() > 0 else 0.0
    r2 = r ** 2 if r > 0 else 0.0
    pos_t, pos_p = t > thr, p > thr
    f1 = 2 * np.sum(pos_t & pos_p) / max(pos_t.sum() + pos_p.sum(), 1)
    return {"n": len(y_log), "lRMSE": float(np.sqrt(np.mean((y_log - p_log) ** 2))),
            "lMAE": float(np.mean(np.abs(y_log - p_log))), "NSE": float(nse), "R2": float(r2), "F1": float(f1)}


ALGAE_KEYS = ("lRMSE", "lMAE", "NSE", "R2", "F1")


def algae_report(y_log, p_log, year):
    """합산(대회 방식)과 연평균을 함께 낸다."""
    y_log, p_log, year = map(np.asarray, (y_log, p_log, year))
    pooled = algae_metrics(y_log, p_log)
    per_year = [algae_metrics(y_log[year == Y], p_log[year == Y]) for Y in np.unique(year)]
    yearly = {k: float(np.mean([m[k] for m in per_year])) for k in ALGAE_KEYS}
    return pooled, yearly


def contest_rank(table):
    """table: 모델별 한 행, 열 lRMSE·lMAE·NSE·R2. 공지 721 방식의 순위 평균."""
    r = pd.DataFrame({
        "lRMSE": table["lRMSE"].rank(method="min"),
        "lMAE": table["lMAE"].rank(method="min"),
        "NSE": table["NSE"].rank(ascending=False, method="min"),
        "R2": table["R2"].rank(ascending=False, method="min"),
    })
    return r.mean(axis=1)


def date_blocks(base_date, block=14):
    """같은 해 기준일 14일 블록 번호."""
    d = pd.to_datetime(pd.Series(base_date))
    key = (d.dt.year * 100 + d.dt.dayofyear // block).to_numpy()
    return [np.flatnonzero(key == k) for k in np.unique(key)]


# ---------- 어선 Test A ----------
def vessel_level(prob, vessel, eps=1e-9):
    """선박-일 확률 prob [N, 4]를 선박마다 로그 확률 합(= 평균)으로 합친다. 반환: 선박 ID(정렬), 선박별 예측 업종."""
    ids, inv = np.unique(vessel, return_inverse=True)
    logp = np.zeros((len(ids), prob.shape[1]))
    np.add.at(logp, inv, np.log(np.asarray(prob, float) + eps))
    return ids, logp.argmax(1)


def cls_metrics(y, pred, k=4):
    y, pred = np.asarray(y), np.asarray(pred)
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    f1_c = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    micro = 2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum())
    return {"n": len(y), "micro_f1": float(micro), "acc": float(np.mean(y == pred)), "macro_f1": float(f1_c.mean()),
            "f1_by_class": f1_c}


ROW_BINS = [0, 1, 2, 5, 10, 20, 40, 80, 160, 320, 640, 10 ** 9]  # (lo, hi] 시간대 기록 수 구간
TESTA_COUNTS = np.array([17, 10, 9, 6, 4, 7, 15, 8, 5, 11, 8])  # 테스트A 100척의 구간별 선박 수


def row_bin(n_rec):
    return np.digitize(np.asarray(n_rec), ROW_BINS[1:], right=True)


def mock_score(correct, n_rec, counts=TESTA_COUNTS):
    """correct: 선박별 정답 여부, n_rec: 그 선박의 시간대 기록 수. 반환: (점수, 표준오차, 빈 구간 수)."""
    correct, n_rec = np.asarray(correct, float), np.asarray(n_rec)
    w = counts / counts.sum()
    b = row_bin(n_rec)
    n_b = np.bincount(b, minlength=len(w))
    ok = n_b > 0
    acc_b = np.bincount(b, weights=correct, minlength=len(w))[ok] / n_b[ok]
    score = np.sum(w[ok] * acc_b) / w[ok].sum()
    se = np.sqrt(np.sum(w[ok] ** 2 * acc_b * (1 - acc_b) / n_b[ok])) / w[ok].sum()
    return float(score), float(se), int((~ok).sum())
