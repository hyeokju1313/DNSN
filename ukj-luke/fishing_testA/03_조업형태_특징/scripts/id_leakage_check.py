#!/usr/bin/env python3
"""ID 암기(간접 식별) 점검

공식 원칙: "모델이 선박 ID를 단순 암기하지 못하도록 Test A는 Train에 없는 신규 선박으로 구성"
rfid를 특징으로 안 써도, 특징 조합이 '선박 지문'이 되면 사실상 ID를 암기할 수 있음.

A. 재식별 실험: 2025 특징 벡터의 최근접 이웃(2026 학습셋)이 같은 rfid인 비율
   (특징 세트별: 전체 / 위치 제외 / 위치+수신특성 제외)
B. 암기 효과 실험: 2026 학습셋 '전체'로 학습한 최종 모델로, 학습셋에도 있는 선박의 2025 항적을 예측
   vs 그 선박을 학습에서 뺀 모델로 예측(교차검증 fold).  차이 = 같은 선박을 학습에서 본 덕분에 오른 정확도
출력: reports/id_leakage_check.json
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import NearestNeighbors
from baseline_check import model, NON_FEAT, LOC, DATA, REP

RECV = ["raw_pts_per_hour_med", "n_parts_med", "mv_n_parts_p50", "mv_mp_share_pts_p50"]   # 단말·수신국 특성 (항적 형태와 무관)


def reid_rate(tr, te, feats):
    both = te[te.also_in_train].copy()
    A = tr[feats].astype(float)
    med = A.median()
    mu, sd = A.fillna(med).mean(), A.fillna(med).std().replace(0, 1)
    Z = ((A.fillna(med) - mu) / sd).values
    Q = ((both[feats].astype(float).fillna(med) - mu) / sd).values
    nn = NearestNeighbors(n_neighbors=10).fit(Z)
    _, idx = nn.kneighbors(Q)
    ids = tr.rfid_id.values[idx]
    truth = both.rfid_id.values[:, None]
    return {"top1": round(float((ids[:, 0] == truth[:, 0]).mean()), 4),
            "top10": round(float((ids == truth).any(1).mean()), 4),
            "random_top1": round(1 / len(tr), 5), "n": int(len(both))}


def memorization(tr, te, feats):
    lab = tr.set_index("rfid_id").fishing_code
    both = te[te.also_in_train]
    yb = lab.reindex(both.rfid_id).values
    # 같은 선박을 학습에서 '본' 모델
    full = model().fit(tr[feats], tr.fishing_code)
    p_seen = full.predict(both[feats])
    # 같은 선박을 학습에서 '뺀' 모델 (fold)
    p_unseen = pd.Series(index=both.rfid_id.values, dtype=object)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(tr[feats], tr.fishing_code):
        m = model().fit(tr[feats].iloc[a], tr.fishing_code.iloc[a])
        held = both.rfid_id.isin(set(tr.rfid_id.iloc[b])).values
        p_unseen[held] = m.predict(both.loc[held, feats])
    p_unseen = p_unseen.values
    train_acc = accuracy_score(tr.fishing_code, full.predict(tr[feats]))
    return {"seen_accuracy": round(accuracy_score(yb, p_seen), 4), "seen_macro_f1": round(f1_score(yb, p_seen, average="macro"), 4),
            "unseen_accuracy": round(accuracy_score(yb, p_unseen), 4), "unseen_macro_f1": round(f1_score(yb, p_unseen, average="macro"), 4),
            "gain_from_seeing_vessel_acc": round(accuracy_score(yb, p_seen) - accuracy_score(yb, p_unseen), 4),
            "train_in_sample_accuracy": round(train_acc, 4), "n": int(len(both))}


def main():
    tr = pd.read_parquet(os.path.join(DATA, "vessel_features_train.parquet"))
    te = pd.read_parquet(os.path.join(DATA, "vessel_features_test.parquet"))
    allf = [c for c in tr.columns if c not in NON_FEAT]
    sets = {"전체 특징": allf,
            "위치 제외": [f for f in allf if f not in LOC],
            "위치·수신특성 제외": [f for f in allf if f not in LOC + RECV]}
    out = {}
    for name, fs in sets.items():
        r = {"n_features": len(fs), "reidentification": reid_rate(tr, te, fs), "memorization": memorization(tr, te, fs)}
        out[name] = r
        print(name, json.dumps(r, ensure_ascii=False), flush=True)
    with open(os.path.join(REP, "id_leakage_check.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
