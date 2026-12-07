#!/usr/bin/env python3
"""1단계: 실제 Test A처럼 기록이 적은 선박의 특징 만들기 (희소 표본)

문제: 실제 Test A 100척은 기록이 매우 적다 (METRICS.md 3.1: 1~2시간 27척, 5시간 이하 36%).
      그런데 03_조업형태_특징은 학습 선박의 '전체 기록'으로만 특징을 만들어 학습·평가했다.
보완: 학습 선박마다 Test A 기록 수 분포에서 k를 뽑고, 연속된 k시간만 남겨
      모항까지 포함한 모든 특징을 다시 계산한다.
  - rep 0~2: 평가용 (희소 모의: 시험 폴드 선박을 이 표본으로 예측)
  - rep 3~8: 학습 증강용 (학습 폴드 선박의 희소 복사본, 3~5 기본 / 3~8 두 배)
  폴드는 03의 기준선과 같은 StratifiedKFold(5, shuffle, random_state=0).

실행: /usr/bin/python3 build_sparse_features.py   (시스템 Python, pandas 2.x)
출력: data/folds.csv, data/sparse_features.parquet
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROJ = os.path.dirname(ROOT)
F03 = os.path.join(PROJ, "03_조업형태_특징")
sys.path.insert(0, os.path.join(F03, "scripts"))
from extract_features import vessel_features  # noqa: E402

PRE = os.path.join(PROJ, "01_전처리", "data")
OUT = os.path.join(ROOT, "data")

# Test A(100척) 시간대 기록 수 분포 (METRICS.md 3.1, 1103_v2판에서 계산된 값)
BIN_EDGES = [0, 1, 2, 5, 10, 20, 40, 80, 160, 320, 640, 10 ** 9]
TESTA_COUNTS = np.array([17, 10, 9, 6, 4, 7, 15, 8, 5, 11, 8])
N_REPS = 9


def draw_k(n_rows, rng):
    """Test A 분포에서 구간을 뽑고 구간 안에서 k를 균등하게 뽑음. 641+ 구간은 전체 기록."""
    b = rng.choice(len(TESTA_COUNTS), size=len(n_rows), p=TESTA_COUNTS / TESTA_COUNTS.sum())
    lo = np.array(BIN_EDGES)[b] + 1
    hi = np.minimum(np.array(BIN_EDGES)[b + 1], 10 ** 6)
    k = np.where(b == len(TESTA_COUNTS) - 1, n_rows, rng.integers(lo, hi + 1))
    return np.minimum(k, n_rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    tr = pd.read_parquet(os.path.join(F03, "data", "vessel_features_train.parquet"))
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    fold = np.zeros(len(tr), int)
    for f, (_, b) in enumerate(skf.split(tr, tr.fishing_code)):
        fold[b] = f
    folds = pd.DataFrame({"rfid_id": tr.rfid_id, "fishing_code": tr.fishing_code, "fold": fold})
    folds.to_csv(os.path.join(OUT, "folds.csv"), index=False, encoding="utf-8-sig")

    cols = ["kind", "rfid_id", "part_dt", "ts", "n_raw_pts", "n_parts", "path_km_max_part",
            "is_moving", "is_stationary", "is_night", "cen_lon", "cen_lat", "seg_no"]
    hm = pd.read_parquet(os.path.join(PRE, "hourly_metrics.parquet"), columns=cols, filters=[("kind", "==", "train")])
    hs = pd.read_parquet(os.path.join(F03, "data", "hour_shape_features.parquet"), filters=[("kind", "==", "train")])
    hs = hs.drop(columns=["mp_n_pts"], errors="ignore")
    df = hm.merge(hs, on=["kind", "rfid_id", "ts"], how="left").sort_values(["rfid_id", "ts"]).reset_index(drop=True)
    del hm, hs
    print(f"시간 행 {len(df):,}, 선박 {df.rfid_id.nunique():,} ({time.time() - t0:.0f}s)", flush=True)

    ids, start = np.unique(df.rfid_id.values, return_index=True)
    n_rows = np.diff(np.append(start, len(df)))
    empty_hs = df[["kind", "rfid_id", "ts"]].iloc[:0]
    out = []
    for rep in range(N_REPS):
        rng = np.random.default_rng(1000 + rep)
        k = draw_k(n_rows, rng)
        s = rng.integers(0, n_rows - k + 1)                       # 연속 k시간의 시작 위치
        idx = np.repeat(start + s, k) + (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k))
        sub = df.iloc[idx].copy()
        sub["kind"] = f"r{rep}"
        stn = sub[sub.is_stationary]
        home = stn.groupby(["kind", "rfid_id"])[["cen_lon", "cen_lat"]].median().rename(
            columns={"cen_lon": "home_lon", "cen_lat": "home_lat"})
        vs = sub[["kind", "rfid_id"]].drop_duplicates().join(home, on=["kind", "rfid_id"])
        F = vessel_features(sub, empty_hs, vs)
        F["rep"] = rep
        out.append(F)
        print(f"rep {rep}: 선박 {len(F):,}, k 중앙값 {np.median(k):.0f}, 1~2시간 {np.mean(k <= 2):.1%} ({time.time() - t0:.0f}s)", flush=True)
    S = pd.concat(out, ignore_index=True).drop(columns=["kind"])
    S.to_parquet(os.path.join(OUT, "sparse_features.parquet"), index=False)
    print(f"완료: {S.shape} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
