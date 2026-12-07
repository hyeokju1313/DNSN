#!/usr/bin/env python3
"""조업형태 판별(Test A)용 특징 추출

실행: python3 extract_features.py   (약 5분)

입력: 01_전처리/data/tracks/*.parquet, hourly_metrics.parquet, vessels.parquet
출력:
  data/hour_shape_features.parquet   시간 단위 형태 특징 (학습+테스트, 810만 행)
  data/vessel_features_train.parquet 선박 단위 특징 + 라벨 (학습, 2026)
  data/vessel_features_test.parquet  선박 단위 특징 (테스트, 2025) + Test A/B 표시
  reports/feature_dictionary.csv     특징 설명

원칙
  - 형태 특징(직선성, 방향 변화, 선회, 회전반경)은 '가장 긴 조각(main part)' 하나 안에서 계산
    (MULTILINESTRING 조각은 같은 시간을 겹쳐 기록한 사본인 경우가 많음: 02_사고매칭/README 3장)
  - 50m 미만 이동은 GPS 흔들림으로 보고 방향 계산에서 제외
  - rfid_id 자체는 특징에 넣지 않음 (공식 원칙: ID 암기 금지)
"""
import os
import sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROJ = os.path.dirname(ROOT)
PRE = os.path.join(PROJ, "01_전처리")
sys.path.insert(0, os.path.join(PRE, "scripts"))
from vpass_io import haversine_km as hav  # noqa: E402

OUT_DATA = os.path.join(ROOT, "data")
OUT_REP = os.path.join(ROOT, "reports")
MIN_STEP_KM = 0.05            # 50m 미만 이동은 GPS 흔들림으로 보고 방향 계산에서 제외 (항구 내 흔들림 20~40m)
GRID_DEG = 0.01               # 약 1km 격자
KX, KY = 111.32, 110.574

FILES = [("train", f"train_2026{m:02d}.parquet") for m in range(1, 7)] + [("test", f"test_2025{m:02d}.parquet") for m in range(1, 7)]


# ----------------------------------------------------------------------------
# 1) 시간 단위 형태 특징 (main part 기준, 벡터 연산)
# ----------------------------------------------------------------------------
def hour_shape(kind, fname):
    t = pq.read_table(os.path.join(PRE, "data", "tracks", fname), columns=["rfid_id", "ts", "lon", "lat", "part_starts"])
    N = t.num_rows
    lon_l = t.column("lon").combine_chunks()
    ps_l = t.column("part_starts").combine_chunks()
    lon = lon_l.flatten().to_numpy()
    lat = t.column("lat").combine_chunks().flatten().to_numpy()
    npts = pc.list_value_length(lon_l).to_numpy()
    nparts = pc.list_value_length(ps_l).to_numpy()
    rel = ps_l.flatten().to_numpy().astype(np.int64)
    row_off = np.concatenate([[0], np.cumsum(npts)])
    part_row = np.repeat(np.arange(N), nparts)
    gstart = row_off[part_row] + rel
    mark = np.zeros(len(lon), np.int64)
    mark[gstart] = 1
    pk = np.cumsum(mark) - 1
    rowid = np.repeat(np.arange(N), npts)

    # main part = 경로 길이가 가장 긴 조각 (같으면 점이 많은 조각)
    d = hav(lon[:-1], lat[:-1], lon[1:], lat[1:])
    sp = pk[1:] == pk[:-1]
    P = len(part_row)
    plen = np.bincount(pk[1:][sp], weights=d[sp], minlength=P)
    pcnt = np.bincount(pk, minlength=P)
    order = np.lexsort((-pcnt, -plen, part_row))
    first = np.ones(P, bool)
    first[1:] = part_row[order][1:] != part_row[order][:-1]
    main = np.empty(N, np.int64)
    main[part_row[order][first]] = order[first]
    keep = pk == main[rowid]
    lo, la, rw = lon[keep], lat[keep], rowid[keep]

    f = pd.DataFrame({"rfid_id": t.column("rfid_id").to_numpy(zero_copy_only=False),
                      "ts": t.column("ts").to_numpy()})
    f.insert(0, "kind", kind)
    n_main = np.bincount(rw, minlength=N)
    f["mp_n_pts"] = n_main.astype(np.int32)
    f["mp_share_pts"] = (n_main / npts).astype(np.float32)          # main part가 전체 점에서 차지하는 비율

    # 국지 평면 좌표 (행의 첫 점 기준, km)
    fidx = np.searchsorted(rw, np.arange(N), "left")
    lidx = np.searchsorted(rw, np.arange(N), "right") - 1
    lat0 = la[fidx][rw]
    cosl = np.cos(np.radians(lat0))
    x = (lo - lo[fidx][rw]) * cosl * KX
    y = (la - la[fidx][rw]) * KY

    same = rw[1:] == rw[:-1]
    dx, dy = np.diff(x), np.diff(y)
    L = np.hypot(dx, dy)
    sr = rw[1:]
    path = np.bincount(sr[same], weights=L[same], minlength=N)
    chord = np.hypot(x[lidx] - x[fidx], y[lidx] - y[fidx])
    f["mp_path_km"] = path.astype(np.float32)
    f["mp_chord_km"] = chord.astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        f["mp_straightness"] = np.where(path > 0.1, chord / path, np.nan).astype(np.float32)

    # 회전반경 (radius of gyration)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = np.bincount(rw, weights=x, minlength=N) / n_main
        my = np.bincount(rw, weights=y, minlength=N) / n_main
        rg2 = np.bincount(rw, weights=(x - mx[rw]) ** 2 + (y - my[rw]) ** 2, minlength=N) / n_main
    f["mp_rg_km"] = np.sqrt(np.maximum(rg2, 0)).astype(np.float32)
    f["mp_bbox_diag_km"] = np.hypot(
        (pd.Series(x).groupby(rw).max() - pd.Series(x).groupby(rw).min()).reindex(range(N)).values,
        (pd.Series(y).groupby(rw).max() - pd.Series(y).groupby(rw).min()).reindex(range(N)).values).astype(np.float32)

    # 방향 변화: MIN_STEP_KM 이상 이동한 연속 스텝 사이의 회전각
    v = same & (L >= MIN_STEP_KM)
    vi = np.where(v)[0]
    hd = np.arctan2(dx[vi], dy[vi])
    vrow = sr[vi]
    s2 = vrow[1:] == vrow[:-1]
    dth = np.abs((np.diff(hd) + np.pi) % (2 * np.pi) - np.pi)[s2]
    trow = vrow[1:][s2]
    nturn = np.bincount(trow, minlength=N)
    f["mp_n_valid_steps"] = np.bincount(vrow, minlength=N).astype(np.int32)
    f["mp_n_turns"] = nturn.astype(np.int32)
    with np.errstate(invalid="ignore", divide="ignore"):
        f["turn_mean_deg"] = np.degrees(np.bincount(trow, weights=dth, minlength=N) / nturn).astype(np.float32)
        for deg in (30, 60, 90, 150):
            f[f"turn_gt{deg}_frac"] = (np.bincount(trow[dth > np.radians(deg)], minlength=N) / nturn).astype(np.float32)
        f["turn_per_km"] = np.where(path > 0.1, np.degrees(np.bincount(trow, weights=dth, minlength=N)) / path, np.nan).astype(np.float32)
        Lv = L[vi]
        f["step_mean_km"] = (np.bincount(vrow, weights=Lv, minlength=N) / np.bincount(vrow, minlength=N)).astype(np.float32)
    smax = np.zeros(N)
    np.maximum.at(smax, vrow, Lv)
    f["step_max_km"] = smax.astype(np.float32)
    # 직선 구간: 30도 미만 회전이 이어지는 최장 연속 길이(스텝 수)
    straight = (dth < np.radians(30)).astype(np.int64)
    run = np.zeros(len(straight), np.int64)
    if len(straight):
        brk = np.ones(len(straight), bool)
        brk[1:] = (trow[1:] != trow[:-1]) | (straight[1:] == 0) | (straight[:-1] == 0)
        grp = np.cumsum(brk)
        cnt = np.bincount(grp, weights=straight)
        run = cnt[grp]
    mrun = np.zeros(N)
    np.maximum.at(mrun, trow, run)
    f["straight_run_max_steps"] = mrun.astype(np.float32)
    # turn 통계는 회전이 3개 이상일 때만 의미 -> 그 외 NaN
    few = nturn < 3
    for c in ["turn_mean_deg", "turn_gt30_frac", "turn_gt60_frac", "turn_gt90_frac", "turn_gt150_frac"]:
        f.loc[few, c] = np.nan
    return f


def run_hour(a):
    f = hour_shape(*a)
    print(f"  {a[1]}: {len(f):,}행", flush=True)
    return f


# ----------------------------------------------------------------------------
# 2) 선박 단위 집계
# ----------------------------------------------------------------------------
def q(s, p):
    return s.quantile(p)


def entropy(counts):
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def vessel_features(hm, hs, vessels):
    df = hm.merge(hs, on=["kind", "rfid_id", "ts"], how="left")
    df["hour"] = df.ts.dt.hour
    df["month"] = df.ts.dt.month
    key = ["kind", "rfid_id"]
    g = df.groupby(key)
    F = pd.DataFrame({
        "n_rows": g.size(),
        "n_days": g.part_dt.nunique(),
        "moving_ratio": g.is_moving.mean(),
        "stationary_ratio": g.is_stationary.mean(),
        "raw_pts_per_hour_med": g.n_raw_pts.median(),
        "n_parts_med": g.n_parts.median(),
    })
    F["active_days_ratio"] = F.n_days / g.ts.agg(lambda s: (s.max() - s.min()).days + 1)

    mv = df[df.is_moving]
    gm = mv.groupby(key)
    F["moving_hours"] = gm.size()
    F["moving_hours_per_day"] = F.moving_hours / F.n_days
    F["night_moving_ratio"] = gm.is_night.mean()
    for c, ps in [("path_km_max_part", (0.5, 0.9)), ("mp_straightness", (0.25, 0.5)), ("mp_rg_km", (0.5, 0.9)),
                  ("turn_mean_deg", (0.5,)), ("turn_gt30_frac", (0.5,)), ("turn_gt90_frac", (0.5,)), ("turn_gt150_frac", (0.5, 0.9)),
                  ("turn_per_km", (0.5,)), ("step_mean_km", (0.5,)), ("straight_run_max_steps", (0.5, 0.9)),
                  ("mp_bbox_diag_km", (0.5,)), ("n_parts", (0.5,)), ("mp_share_pts", (0.5,))]:
        for p in ps:
            F[f"mv_{c}_p{int(p * 100)}"] = gm[c].quantile(p)
    # 시간대(4시간 블록)별 이동 비율
    blk = (mv.hour // 4).astype(int)
    hb = pd.crosstab([mv.kind, mv.rfid_id], blk, normalize="index")
    for b in range(6):
        F[f"mv_hour_{b * 4:02d}_{b * 4 + 4:02d}"] = hb.get(b, pd.Series(0.0, index=hb.index))
    # 월별 이동 비율 (성어기)
    mb = pd.crosstab([mv.kind, mv.rfid_id], mv.month, normalize="index")
    for m in range(1, 7):
        F[f"mv_month_{m:02d}"] = mb.get(m, pd.Series(0.0, index=mb.index))

    # 모항 / 활동 해역
    V = vessels.set_index(key)[["home_lon", "home_lat"]]
    F = F.join(V)
    mv = mv.join(V, on=key)
    mv["from_home_km"] = hav(mv.home_lon.values, mv.home_lat.values, mv.cen_lon.values, mv.cen_lat.values)
    gm = mv.groupby(key)
    F["home_dist_p50_km"] = gm.from_home_km.median()
    F["home_dist_p90_km"] = gm.from_home_km.quantile(0.9)
    F["home_dist_max_km"] = gm.from_home_km.max()
    F["op_lon_med"] = gm.cen_lon.median()
    F["op_lat_med"] = gm.cen_lat.median()
    lo5, la5, lo95, la95 = gm.cen_lon.quantile(0.05), gm.cen_lat.quantile(0.05), gm.cen_lon.quantile(0.95), gm.cen_lat.quantile(0.95)
    F["op_extent_km"] = pd.Series(hav(lo5.values, la5.values, lo95.values, la95.values), index=lo5.index)
    cell = (np.floor(mv.cen_lon / GRID_DEG).astype(np.int64) * 100000 + np.floor(mv.cen_lat / GRID_DEG).astype(np.int64))
    mv = mv.assign(cell=cell)
    cg = mv.groupby(key + ["cell"]).size().rename("c").reset_index()
    cgg = cg.groupby(key)
    F["grid_cells"] = cgg.size()
    F["grid_top_share"] = cgg.c.max() / cgg.c.sum()
    F["grid_revisit"] = 1 - cgg.size() / cgg.c.sum()
    F["grid_entropy"] = cgg.c.apply(lambda s: entropy(s.values.astype(float)))
    # 같은 격자를 서로 다른 날 다시 찾는 정도 (통발: 같은 지점 반복 방문)
    cd = mv.groupby(key + ["cell"]).part_dt.nunique().rename("days").reset_index()
    F["grid_multi_day_share"] = cd.groupby(key).apply(lambda s: (s.days >= 3).mean())

    # 출항(연속 구간) 특징
    seg = df.groupby(key + ["seg_no"]).agg(len_h=("ts", "size"), mv_h=("is_moving", "sum"),
                                         start_h=("hour", "first")).reset_index()
    trips = seg[seg.mv_h > 0]
    gt = trips.groupby(key)
    F["n_trips"] = gt.size()
    F["trips_per_active_day"] = F.n_trips / F.n_days
    F["trip_len_h_p50"] = gt.len_h.median()
    F["trip_len_h_p90"] = gt.len_h.quantile(0.9)
    F["trip_multiday_frac"] = gt.len_h.apply(lambda s: (s >= 24).mean())
    first_mv = mv.sort_values("ts").groupby(key + ["seg_no"]).hour.first().reset_index()
    ang = 2 * np.pi * first_mv.hour / 24
    first_mv = first_mv.assign(c=np.cos(ang), s=np.sin(ang))
    fm = first_mv.groupby(key)
    F["depart_hour_cos"] = fm.c.mean()
    F["depart_hour_sin"] = fm.s.mean()

    F = F.reset_index()
    F["low_data"] = F.n_rows < 24
    return F


def feature_dictionary(cols):
    desc = {
        "n_rows": "전체 시간(행) 수", "n_days": "데이터가 있는 날 수", "active_days_ratio": "첫날~마지막날 중 데이터가 있는 날 비율",
        "moving_ratio": "이동 시간 비율 (최장 조각 0.5km 이상)", "stationary_ratio": "정지 시간 비율 (최장 조각 50m 미만)",
        "raw_pts_per_hour_med": "시간당 원본 점 수 중앙값 (수신 빈도)", "n_parts_med": "시간당 조각 수 중앙값 (수신국 중복 정도)",
        "moving_hours": "이동 시간 수", "moving_hours_per_day": "활동일당 이동 시간", "night_moving_ratio": "이동 시간 중 야간(19~04시) 비율",
        "home_lon": "모항 경도 (정지 위치 중앙값)", "home_lat": "모항 위도", "home_dist_p50_km": "이동 시 모항에서 떨어진 거리 중앙값",
        "home_dist_p90_km": "모항 거리 90분위", "home_dist_max_km": "모항 거리 최대", "op_lon_med": "이동 시 중심 경도 중앙값 (조업 해역)",
        "op_lat_med": "이동 시 중심 위도 중앙값", "op_extent_km": "조업 해역 범위 (중심점 5~95분위 대각선)",
        "grid_cells": "이동 시 방문한 1km 격자 수", "grid_top_share": "가장 많이 간 격자의 비중", "grid_revisit": "격자 재방문율 (1 - 고유격자/방문)",
        "grid_entropy": "격자 방문 분포 엔트로피", "grid_multi_day_share": "3일 이상 다른 날 방문한 격자 비율 (같은 어장 반복)",
        "n_trips": "출항 수 (이동을 포함한 연속 구간)", "trips_per_active_day": "활동일당 출항 수", "trip_len_h_p50": "출항 1회 시간 중앙값",
        "trip_len_h_p90": "출항 1회 시간 90분위", "trip_multiday_frac": "24시간 이상 출항 비율", "depart_hour_cos": "출항 시각 (원형 평균 cos)",
        "depart_hour_sin": "출항 시각 (원형 평균 sin)", "low_data": "24행 미만 (데이터 부족 플래그, 특징 아님)",
    }
    shape = {
        "path_km_max_part": "1시간 이동거리 (최장 조각)", "mp_straightness": "직선성 = 직선거리/경로", "mp_rg_km": "1시간 회전반경",
        "turn_mean_deg": "평균 회전각", "turn_gt30_frac": "30도 초과 회전 비율", "turn_gt90_frac": "90도 초과 회전 비율 (급선회)",
        "turn_gt150_frac": "150도 초과 회전 비율 (되돌아가기·왕복)", "turn_per_km": "km당 누적 회전각 (굴곡도)", "step_mean_km": "점 간격 평균",
        "straight_run_max_steps": "30도 미만 회전이 이어진 최장 직선 구간 (스텝 수)", "mp_bbox_diag_km": "1시간 범위 대각선",
        "n_parts": "조각 수", "mp_share_pts": "최장 조각의 점 비중",
    }
    rows = []
    for c in cols:
        if c in desc:
            rows.append((c, desc[c], "선박"))
        elif c.startswith("mv_hour_"):
            rows.append((c, f"이동 시간 중 {c[8:10]}~{c[11:13]}시 비율", "시간대"))
        elif c.startswith("mv_month_"):
            rows.append((c, f"이동 시간 중 {int(c[-2:])}월 비율 (성어기)", "계절"))
        elif c.startswith("mv_"):
            base, p = c[3:].rsplit("_p", 1)
            rows.append((c, f"이동 시간의 {shape.get(base, base)} — {p}분위", "형태"))
    return pd.DataFrame(rows, columns=["feature", "설명", "그룹"])


def main():
    for d in (OUT_DATA, OUT_REP):
        os.makedirs(d, exist_ok=True)
    print("1) 시간 단위 형태 특징", flush=True)
    with Pool(4) as pool:
        parts = pool.map(run_hour, FILES)
    hs = pd.concat(parts, ignore_index=True)
    del parts
    hs.to_parquet(os.path.join(OUT_DATA, "hour_shape_features.parquet"), index=False, compression="zstd")

    print("2) 선박 단위 집계", flush=True)
    hm = pd.read_parquet(os.path.join(PRE, "data", "hourly_metrics.parquet"),
                         columns=["kind", "rfid_id", "part_dt", "ts", "fishing_code", "n_raw_pts", "n_parts", "path_km_max_part",
                                  "is_moving", "is_stationary", "is_night", "cen_lon", "cen_lat", "seg_no"])
    vessels = pd.read_parquet(os.path.join(PRE, "data", "vessels.parquet"))
    F = vessel_features(hm, hs.drop(columns=["mp_n_pts"]), vessels)
    lab = vessels[vessels.kind == "train"].set_index("rfid_id").fishing_code
    flags = vessels.set_index(["kind", "rfid_id"])[["in_testA_sample", "in_testB_sample", "also_in_train"]]
    F = F.join(flags, on=["kind", "rfid_id"])
    tr = F[F.kind == "train"].drop(columns=["kind", "in_testA_sample", "in_testB_sample"]).copy()
    tr["fishing_code"] = tr.rfid_id.map(lab)
    te = F[F.kind == "test"].drop(columns=["kind"]).copy()
    tr.to_parquet(os.path.join(OUT_DATA, "vessel_features_train.parquet"), index=False)
    te.to_parquet(os.path.join(OUT_DATA, "vessel_features_test.parquet"), index=False)
    tr.to_csv(os.path.join(OUT_DATA, "vessel_features_train.csv"), index=False, encoding="utf-8-sig")
    te.to_csv(os.path.join(OUT_DATA, "vessel_features_test.csv"), index=False, encoding="utf-8-sig")
    fd = feature_dictionary([c for c in tr.columns if c not in ("rfid_id", "fishing_code", "also_in_train")])
    fd.to_csv(os.path.join(OUT_REP, "feature_dictionary.csv"), index=False, encoding="utf-8-sig")
    print(f"완료: train {tr.shape}, test {te.shape}, 특징 {len(fd)}개")


if __name__ == "__main__":
    main()
