"""어선 과제 1 벤치마크 입력 묶음 → bundle/vessel.npz

단위는 선박-일(① CatBoost의 '1일' 평가와 같은 399,025개)이다.
- 시간대 기록: 특징 41개(시간대 항적 37 + 시각·월·요일 4), 그 기록의 선박-일 번호와 시각(0~23)
- 선박-일: 정답(4종), fold(① 교차검증과 같은 선박 단위 5-fold), 선박 ID, ①의 1일 예측 확률
표준화는 하지 않는다(fold마다 학습 구간 통계로 학습 때 한다).

실행 (어선 프로젝트 가상환경, polars 필요):
  ../../../competition/PROB_4601_어선사고/.venv/bin/python prepare_vessel.py
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
V = HERE.parents[2] / "competition" / "PROB_4601_어선사고"  # 대회 작업 폴더(DNSN 레포 밖)
sys.path.insert(0, str(V / "src"))
from common import CLASSES, HOUR_FEATS, TIME_FEATS, add_time_feats, load_hours  # noqa: E402


def main():
    df = add_time_feats(load_hours(dedup="rank1"))  # ① 과제 1 교차검증과 같은 정제
    oof = pl.read_parquet(V / "outputs" / "task1_oof_day.parquet").with_row_index("day")
    df = df.with_columns(pl.col("date").cast(pl.Utf8).alias("win")).join(
        oof.select("rfid_id", "win", "day"), on=["rfid_id", "win"], how="inner")
    feats = HOUR_FEATS + TIME_FEATS
    assert df.height == 3887065, df.height
    out = HERE / "bundle" / "vessel.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        X=df.select(feats).to_numpy().astype(np.float32),
        rec_day=df["day"].to_numpy().astype(np.int32),
        rec_hour=df["rfid_time"].to_numpy().astype(np.int8),
        day_y=oof["y"].to_numpy().astype(np.int8),
        day_fold=oof["fold"].to_numpy().astype(np.int8),
        day_vessel=oof["rfid_id"].to_numpy().astype(np.int64),
        day_date=oof["win"].to_numpy().astype("U10"),
        p_catboost=oof.select([f"pc_{c}" for c in CLASSES]).to_numpy().astype(np.float32),
        feats=np.array(feats),
        classes=np.array(CLASSES),
    )
    print(f"시간대 기록 {df.height:,}, 선박-일 {oof.height:,}, 특징 {len(feats)} → {out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
