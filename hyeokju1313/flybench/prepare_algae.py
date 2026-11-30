"""녹조 벤치마크 입력 묶음 → bundle/algae.npz

단위는 (지점, 기준일) 조합 2,754개다. ① 앙상블과 같은 특징 83개(결측은 NaN 그대로)와
지점, 정답(log10(세포수+1)), 기준일 값, 날짜, 분할을 담는다.
①의 연도별 롤링 백테스트 예측(2019~2025, outputs/backtest_oof.pkl)도 같은 행에 붙인다.

실행 (녹조 프로젝트 가상환경):
  ../../../competition/PROB_4602_유해남조류/.venv/bin/python prepare_algae.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
A = HERE.parents[2] / "competition" / "PROB_4602_유해남조류"  # 대회 작업 폴더(DNSN 레포 밖)
sys.path.insert(0, str(A / "src"))
from common import load_all  # noqa: E402
from train_predict import feature_list  # noqa: E402


def main():
    X = load_all()
    feats = feature_list(X)
    oof = pd.read_pickle(A / "outputs" / "backtest_oof.pkl")
    p1 = pd.Series(np.nan, index=X.index)
    p1.loc[oof.index] = oof.p
    out = HERE / "bundle" / "algae.npz"
    np.savez_compressed(
        out,
        X=X[feats].to_numpy(dtype=np.float32),
        station=X.station_id.to_numpy().astype("U8"),
        y=X.y.to_numpy(dtype=np.float32),
        ly_k0=X.ly_k0.to_numpy(dtype=np.float32),
        base_date=X.base_date.dt.strftime("%Y-%m-%d").to_numpy().astype("U10"),
        target_date=X.target_date.dt.strftime("%Y-%m-%d").to_numpy().astype("U10"),
        split=X.split.to_numpy().astype("U10"),
        p_catboost=p1.to_numpy(dtype=np.float32),
        feats=np.array(feats),
    )
    print(f"조합 {len(X):,}, 특징 {len(feats)}, ① 백테스트 예측 {int(p1.notna().sum())}행 → {out}")


if __name__ == "__main__":
    main()
