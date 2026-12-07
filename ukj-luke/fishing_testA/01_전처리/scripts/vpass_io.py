"""전처리 결과(parquet)를 읽고 다루기 위한 공용 함수.

사용 예:
    import sys; sys.path.insert(0, ".../01_전처리/scripts")
    from vpass_io import load_tracks, load_hourly, iter_parts, to_wkt

    tr = load_tracks("train", months=[1])          # 좌표 포함 시간 단위 항적
    hm = load_hourly(kind="train")                  # 좌표 없는 시간 단위 지표 (가벼움)
    row = tr.iloc[0]
    for part in iter_parts(row):                    # part: (n, 2) ndarray [lon, lat]
        ...
"""
import os
import glob
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 01_전처리
DATA = os.path.join(ROOT, "data")

R_EARTH_KM = 6371.0088


def haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(a))


def load_tracks(kind, months=None, columns=None):
    """kind: 'train' | 'test'. months: [1..6] 중 일부(None이면 전체)."""
    files = sorted(glob.glob(os.path.join(DATA, "tracks", f"{kind}_*.parquet")))
    if months is not None:
        files = [f for f in files if int(os.path.basename(f)[-10:-8]) in months]
    return pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)


def load_hourly(kind=None, columns=None):
    df = pd.read_parquet(os.path.join(DATA, "hourly_metrics.parquet"), columns=columns)
    return df if kind is None else df[df["kind"] == kind].reset_index(drop=True)


def load_vessels():
    return pd.read_parquet(os.path.join(DATA, "vessels.parquet"))


def load_accidents():
    return pd.read_parquet(os.path.join(DATA, "accidents_clean.parquet"))


def iter_parts(row):
    """한 행(1척 x 1시간)의 정제된 항적을 part 단위 (n,2) 배열로 돌려줌. 점은 시간순."""
    lon = np.asarray(row["lon"], dtype=float)
    lat = np.asarray(row["lat"], dtype=float)
    starts = list(row["part_starts"]) + [len(lon)]
    for s, e in zip(starts[:-1], starts[1:]):
        yield np.column_stack([lon[s:e], lat[s:e]])


def to_wkt(row):
    parts = []
    for p in iter_parts(row):
        if len(p) == 1:          # 중복 제거 후 정지 구간은 점 1개가 될 수 있음 -> 같은 점 2번으로 표현
            p = np.vstack([p, p])
        parts.append("(" + ", ".join(f"{x} {y}" for x, y in p) + ")")
    return "MULTILINESTRING (" + ", ".join(parts) + ")"
