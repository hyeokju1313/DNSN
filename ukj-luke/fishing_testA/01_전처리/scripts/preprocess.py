#!/usr/bin/env python3
"""어선사고 과제 전처리: 원본 vpass CSV(12개) + 사고현황 xlsx -> 정제된 parquet

실행:  python3 preprocess.py            (약 5~10분, 6개 프로세스 병렬)

처리 순서 (00_데이터_분석_요약.md 9장 기준)
  1. CSV 전용 로더로 읽기 (utf-8-sig, dtype=str, 앞 4~5열만) -> CRLF/BOM/빈 컬럼 처리
  2. 형식 오류 행 제거 (날짜/ID/시각/geom/라벨 검사) -> reports/dropped_rows.csv
  3. 좌표 정제
     3-1. 내륙 센티널 좌표 (127.329998, 36.049998) 제거
     3-2. A->B->A 튐 제거 (AB>2km, BC>2km, AC<0.5*min(AB,BC) 이면 B 제거)
     3-3. 같은 part 안에서 20km 초과 점프 -> part 분할
     3-4. 정제 과정에서 생긴 점 1개짜리 고립 조각 제거 (같은 행에 2점 이상 조각이 있을 때만)
     3-5. 같은 part 안 연속 중복 좌표 제거 (원래 점 개수는 n_raw_pts로 보존)
  4. 시간 단위 지표 계산 (이동거리, 직선거리, bbox, 중심, 최대 점간격, 상태 플래그)
     ※ MULTILINESTRING의 조각은 시간 순서 구간이 아니라 같은 시간을 겹쳐 기록한 사본인 경우가 많음
       -> 이동량/정지·이동 판정은 최장 조각 경로(path_km_max_part) 기준. path_km(조각 합계)은 참고용
  5. 선박별 시간 연속성: 이전 행과의 간격, 경계 점프, 연속 구간(seg_no), 수집 공백 플래그
  6. 선박 요약, 일별 행수, 수집 공백, 사고현황 정제, 제출 대상 ID 목록 저장
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vpass_io import haversine_km as hav  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # 01_전처리
PROJ = os.path.dirname(ROOT)                       # 어선사고
RAW = os.path.join(PROJ, "문제 데이터_수정_1027")
OUT_DATA = os.path.join(ROOT, "data")
OUT_TRACKS = os.path.join(OUT_DATA, "tracks")
OUT_REP = os.path.join(ROOT, "reports")

# ---- 파라미터 (분포를 보고 정한 초안 값) ----
SENTINELS = [(127.329998, 36.049998)]   # 내륙 센티널 좌표
SPIKE_KM = 2.0
JUMP_KM = 20.0
STATIONARY_KM = 0.05                   # 1시간 이동거리 < 50m -> 정지
MOVING_KM = 0.5                        # 1시간 이동거리 >= 0.5km -> 이동
SEG_JUMP_KM = 5.0                      # 연속 시간 경계 점프 > 5km -> 새 구간
NIGHT_HOURS = {19, 20, 21, 22, 23, 0, 1, 2, 3, 4}
LOW_DATA_ROWS = 24
VALID_CODES = {"연안복합", "자망", "통발", "채낚기연승낚시"}
CHUNK = 100_000

FILES = (
    [("train", 2026, m, os.path.join(RAW, "vpass_26년(1월_6월) 데이터", "vpass_1월_6월 데이터", f"vpass_{m}월 데이터.csv")) for m in range(1, 7)]
    + [("test", 2025, m, os.path.join(RAW, "테스트셋 및 결과제출 샘플", "테스트셋", f"vpass_{m}월 데이터.csv")) for m in range(1, 7)]
)

STAT_KEYS = ["n_raw_pts", "n_sentinel", "n_spike", "n_jump_split", "n_isolated", "n_dup"]


# ----------------------------------------------------------------------------
# 좌표 파싱/정제/지표 (청크 단위 벡터 연산)
# ----------------------------------------------------------------------------
def parse(geoms):
    vals, rowid, pk = [], [], []
    k = 0
    for i, g in enumerate(geoms):
        for p in g[18:-2].split("), ("):          # "MULTILINESTRING ((" ... "))"
            v = p.replace(",", " ").split()
            n = len(v) // 2
            vals.extend(v[:2 * n]); rowid.extend([i] * n); pk.extend([k] * n); k += 1
    a = np.asarray(vals, dtype=np.float64).reshape(-1, 2)
    return a[:, 0].copy(), a[:, 1].copy(), np.asarray(rowid, np.int64), np.asarray(pk, np.int64)


def clean(lon, lat, rowid, pk, N):
    st = {"n_raw_pts": np.bincount(rowid, minlength=N)}

    def keep(mask, lon, lat, rowid, pk):
        return lon[mask], lat[mask], rowid[mask], pk[mask]

    # 3-1 센티널
    bad = np.zeros(len(lon), bool)
    for slo, sla in SENTINELS:
        bad |= (np.abs(lon - slo) < 1e-6) & (np.abs(lat - sla) < 1e-6)
    st["n_sentinel"] = np.bincount(rowid[bad], minlength=N)
    lon, lat, rowid, pk = keep(~bad, lon, lat, rowid, pk)

    # 3-2 A->B->A 튐
    spike = np.zeros(len(lon), bool)
    if len(lon) >= 3:
        d = hav(lon[:-1], lat[:-1], lon[1:], lat[1:])
        sp = pk[1:] == pk[:-1]
        d13 = hav(lon[:-2], lat[:-2], lon[2:], lat[2:])
        spike[1:-1] = sp[:-1] & sp[1:] & (d[:-1] > SPIKE_KM) & (d[1:] > SPIKE_KM) & (d13 < 0.5 * np.minimum(d[:-1], d[1:]))
    st["n_spike"] = np.bincount(rowid[spike], minlength=N)
    lon, lat, rowid, pk = keep(~spike, lon, lat, rowid, pk)

    # 3-3 20km 초과 점프 -> part 분할
    newpart = np.ones(len(lon), bool)
    jump = np.zeros(max(len(lon) - 1, 0), bool)
    if len(lon) >= 2:
        d = hav(lon[:-1], lat[:-1], lon[1:], lat[1:])
        sp = pk[1:] == pk[:-1]
        jump = sp & (d > JUMP_KM)
        newpart[1:] = (~sp) | jump
    st["n_jump_split"] = np.bincount(rowid[1:][jump], minlength=N) if len(jump) else np.zeros(N, np.int64)
    pk = np.cumsum(newpart) - 1

    # 3-4 고립된 점 1개짜리 조각 제거 (원본에는 1점 조각이 0개였으므로 모두 정제 부산물)
    #     단, 같은 행에 점 2개 이상인 조각이 남아 있을 때만 제거 (그 행의 유일한 위치 정보는 보존)
    if len(pk):
        size = np.bincount(pk)[pk]
        row_has_big = np.bincount(rowid[size >= 2], minlength=N) > 0
        iso = (size == 1) & row_has_big[rowid]
    else:
        iso = np.zeros(0, bool)
    st["n_isolated"] = np.bincount(rowid[iso], minlength=N)
    lon, lat, rowid, pk = keep(~iso, lon, lat, rowid, pk)

    # 3-5 연속 중복 좌표 제거
    dup = np.zeros(len(lon), bool)
    if len(lon) >= 2:
        dup[1:] = (pk[1:] == pk[:-1]) & (lon[1:] == lon[:-1]) & (lat[1:] == lat[:-1])
    st["n_dup"] = np.bincount(rowid[dup], minlength=N)
    lon, lat, rowid, pk = keep(~dup, lon, lat, rowid, pk)
    return lon, lat, rowid, pk, st


def metrics(lon, lat, rowid, pk, N):
    n = len(lon)
    m = {}
    n_pts = np.bincount(rowid, minlength=N)
    has = n_pts > 0
    ps = np.ones(n, bool)
    if n > 1:
        ps[1:] = pk[1:] != pk[:-1]
    m["n_pts"] = n_pts
    m["n_parts"] = np.bincount(rowid[ps], minlength=N)
    path = np.zeros(N); ms = np.zeros(N); mg = np.zeros(N); pmax = np.zeros(N)
    if n > 1:
        d = hav(lon[:-1], lat[:-1], lon[1:], lat[1:])
        sp = pk[1:] == pk[:-1]
        gp = (rowid[1:] == rowid[:-1]) & ~sp
        r1 = rowid[1:]
        path = np.bincount(r1[sp], weights=d[sp], minlength=N)
        np.maximum.at(ms, r1[sp], d[sp])
        np.maximum.at(mg, r1[gp], d[gp])
        # 조각별 경로 길이 -> 행별 최댓값. 조각은 같은 시간을 겹쳐 기록한 사본인 경우가 많아서
        # (이동 중 다중 조각 행의 약 54%) 합계(path_km)는 과대 계산됨 -> 이동량은 최장 조각 기준을 사용
        part_len = np.bincount(pk[1:][sp], weights=d[sp], minlength=int(pk.max()) + 1)
        part_row = np.zeros(len(part_len), np.int64)
        part_row[pk] = rowid
        np.maximum.at(pmax, part_row, part_len)
    m["path_km"], m["path_km_max_part"], m["max_step_km"], m["max_part_gap_km"] = path, pmax, ms, mg

    first = np.searchsorted(rowid, np.arange(N), "left")
    last = np.searchsorted(rowid, np.arange(N), "right") - 1
    nan = np.full(N, np.nan)
    if n:
        fi, la = np.where(has, first, 0), np.where(has, last, 0)
        m["f_lon"], m["f_lat"] = np.where(has, lon[fi], nan), np.where(has, lat[fi], nan)
        m["l_lon"], m["l_lat"] = np.where(has, lon[la], nan), np.where(has, lat[la], nan)
        for name, fn, arr in [("min_lon", np.minimum, lon), ("max_lon", np.maximum, lon),
                              ("min_lat", np.minimum, lat), ("max_lat", np.maximum, lat)]:
            init = np.full(N, np.inf if fn is np.minimum else -np.inf)
            fn.at(init, rowid, arr)
            m[name] = np.where(has, init, nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            m["cen_lon"] = np.bincount(rowid, weights=lon, minlength=N) / n_pts
            m["cen_lat"] = np.bincount(rowid, weights=lat, minlength=N) / n_pts
    else:
        for k in ["f_lon", "f_lat", "l_lon", "l_lat", "min_lon", "max_lon", "min_lat", "max_lat", "cen_lon", "cen_lat"]:
            m[k] = nan.copy()
    m["chord_km"] = hav(m["f_lon"], m["f_lat"], m["l_lon"], m["l_lat"])
    m["is_stationary"] = has & (pmax < STATIONARY_KM)
    m["is_moving"] = pmax >= MOVING_KM

    # arrow 리스트 컬럼용 오프셋
    row_off = np.concatenate([[0], np.cumsum(n_pts)]).astype(np.int32)
    idx_ps = np.where(ps)[0]
    rel = (idx_ps - first[rowid[idx_ps]]).astype(np.int32) if n else np.zeros(0, np.int32)
    part_off = np.concatenate([[0], np.cumsum(m["n_parts"])]).astype(np.int32)
    return m, row_off, part_off, rel


# ----------------------------------------------------------------------------
# 파일 단위 처리
# ----------------------------------------------------------------------------
def validate(ch, kind, year, month):
    ym = f"{year}{month:02d}"
    reason = pd.Series("", index=ch.index)

    def mark(mask, why):
        reason[(reason == "") & mask] = why

    mark(~(ch.part_dt.str.fullmatch(r"\d{8}", na=False) & ch.part_dt.str.startswith(ym, na=False)), "bad_date")
    mark(~ch.rfid_id.str.fullmatch(r"\d{8}", na=False), "bad_rfid")
    h_ok = ch.rfid_time.str.fullmatch(r"\d{1,2}", na=False)
    mark(~h_ok, "bad_hour")
    mark(h_ok & (pd.to_numeric(ch.rfid_time, errors="coerce") > 23), "bad_hour")
    g = ch.geom.fillna("")
    mark(g.str.strip() == "", "empty_geom")
    mark(~(g.str.startswith("MULTILINESTRING ((") & g.str.endswith("))")), "malformed_geom")
    if kind == "train":
        mark(~ch.fishing_code.isin(VALID_CODES), "bad_or_empty_label")
    return reason


def process_file(arg):
    kind, year, month, path = arg
    t0 = time.time()
    cols = [0, 1, 2, 3, 4] if kind == "train" else [0, 1, 2, 3]
    out_path = os.path.join(OUT_TRACKS, f"{kind}_{year}{month:02d}.parquet")
    writer = None
    schema = None
    log = {"kind": kind, "file": os.path.relpath(path, RAW), "year": year, "month": month,
           "raw_rows": 0, "dropped_format": 0, "dropped_no_points": 0, "kept_rows": 0}
    for k in STAT_KEYS:
        log[k] = 0
    log["final_pts"] = 0
    dropped, hourly = [], []

    for ch in pd.read_csv(path, encoding="utf-8-sig", usecols=cols, dtype=str, chunksize=CHUNK):
        log["raw_rows"] += len(ch)
        reason = validate(ch, kind, year, month)
        bad = reason != ""
        if bad.any():
            b = ch[bad].copy()
            b["reason"] = reason[bad]
            b["geom_head"] = b.geom.fillna("").str[:60]
            b["kind"], b["source_month"] = kind, month
            dropped.append(b.drop(columns="geom"))
            log["dropped_format"] += int(bad.sum())
        ch = ch[~bad].reset_index(drop=True)
        N = len(ch)
        if N == 0:
            continue

        lon, lat, rowid, pk = parse(ch.geom.tolist())
        lon, lat, rowid, pk, st = clean(lon, lat, rowid, pk, N)
        m, row_off, part_off, rel = metrics(lon, lat, rowid, pk, N)

        meta = pd.DataFrame({"rfid_id": ch.rfid_id.values, "part_dt": ch.part_dt.values})
        meta["rfid_time"] = ch.rfid_time.astype(int).astype(np.int8).values
        meta["ts"] = pd.to_datetime(meta.part_dt, format="%Y%m%d") + pd.to_timedelta(meta.rfid_time.astype(int), unit="h")
        if kind == "train":
            meta["fishing_code"] = ch.fishing_code.values
        for k in STAT_KEYS:
            meta[k] = st[k].astype(np.int32)
        for k, v in m.items():
            meta[k] = v.astype(np.int32) if v.dtype.kind in "iu" else v

        keep = (m["n_pts"] > 0)
        log["dropped_no_points"] += int((~keep).sum())
        if (~keep).any():
            nb = meta.loc[~keep, ["rfid_id", "part_dt", "rfid_time"]].copy()
            nb["reason"], nb["kind"], nb["source_month"] = "no_points_after_cleaning", kind, month
            dropped.append(nb)

        tbl = pa.Table.from_pandas(meta, preserve_index=False)
        offs = pa.array(row_off, pa.int32())
        tbl = tbl.append_column("lon", pa.ListArray.from_arrays(offs, pa.array(lon, pa.float64())))
        tbl = tbl.append_column("lat", pa.ListArray.from_arrays(offs, pa.array(lat, pa.float64())))
        tbl = tbl.append_column("part_starts", pa.ListArray.from_arrays(pa.array(part_off, pa.int32()), pa.array(rel, pa.int32())))
        tbl = tbl.filter(pa.array(keep))
        if writer is None:
            schema = tbl.schema
            writer = pq.ParquetWriter(out_path, schema, compression="zstd")
        writer.write_table(tbl.cast(schema))

        for k in STAT_KEYS:
            log[k] += int(st[k].sum())
        log["final_pts"] += int(len(lon))
        log["kept_rows"] += int(keep.sum())
        h = meta[keep].copy()
        h.insert(0, "kind", kind)
        hourly.append(h)

    if writer is not None:
        writer.close()
    log["seconds"] = round(time.time() - t0, 1)
    log["out_file"] = os.path.relpath(out_path, ROOT)
    return log, (pd.concat(dropped, ignore_index=True) if dropped else pd.DataFrame()), pd.concat(hourly, ignore_index=True)


# ----------------------------------------------------------------------------
# 전체 후처리
# ----------------------------------------------------------------------------
def collection_gaps(hm):
    rows = []
    for kind, d in hm.groupby("kind"):
        year = 2026 if kind == "train" else 2025
        full = pd.date_range(f"{year}-01-01 00:00", f"{year}-06-30 23:00", freq="h")
        cnt = d.groupby("ts").size().reindex(full, fill_value=0)
        zero = cnt[cnt == 0]
        if zero.empty:
            continue
        run = (zero.index.to_series().diff() != pd.Timedelta(hours=1)).cumsum()
        for _, z in zero.groupby(run.values):
            rows.append({"kind": kind, "start": z.index[0], "end": z.index[-1], "hours": len(z)})
    return pd.DataFrame(rows, columns=["kind", "start", "end", "hours"])


def add_continuity(hm, gaps):
    hm = hm.sort_values(["kind", "rfid_id", "ts"]).reset_index(drop=True)
    g = hm.groupby(["kind", "rfid_id"], sort=False)
    prev_ts = g.ts.shift(1)
    prev_l_lon, prev_l_lat = g.l_lon.shift(1), g.l_lat.shift(1)
    gap_h = (hm.ts - prev_ts) / pd.Timedelta(hours=1)
    hm["prev_gap_h"] = gap_h.astype("float32")
    j = hav(prev_l_lon.values, prev_l_lat.values, hm.f_lon.values, hm.f_lat.values)
    hm["jump_from_prev_km"] = np.where(gap_h.values == 1, j, np.nan).astype("float32")
    new_seg = prev_ts.isna() | (gap_h != 1) | (hm.jump_from_prev_km > SEG_JUMP_KM)
    hm["seg_no"] = new_seg.astype(np.int32).groupby([hm.kind, hm.rfid_id], sort=False).cumsum().astype(np.int32)
    # 이전 행과의 사이에 전 선박 수집 공백이 끼어 있는지
    hm["prev_gap_in_outage"] = False
    for _, gp in gaps.iterrows():
        sel = (hm.kind == gp.kind) & (prev_ts < gp.start) & (hm.ts > gp.end)
        hm.loc[sel, "prev_gap_in_outage"] = True
    hm["is_night"] = hm.rfid_time.isin(list(NIGHT_HOURS))
    return hm


def vessel_table(hm, ids_a, ids_b):
    g = hm.groupby(["kind", "rfid_id"])
    v = pd.DataFrame({
        "n_rows": g.size(),
        "n_days": g.part_dt.nunique(),
        "first_ts": g.ts.min(),
        "last_ts": g.ts.max(),
        "n_segments": g.seg_no.max(),
        "moving_ratio": g.is_moving.mean(),
        "stationary_ratio": g.is_stationary.mean(),
        "path_km_total": g.path_km.sum(),
    })
    mv = hm[hm.is_moving]
    v["night_moving_ratio"] = mv.groupby(["kind", "rfid_id"]).is_night.mean()
    stn = hm[hm.is_stationary]
    v["home_lon"] = stn.groupby(["kind", "rfid_id"]).cen_lon.median()
    v["home_lat"] = stn.groupby(["kind", "rfid_id"]).cen_lat.median()
    lab = hm[hm.kind == "train"].groupby("rfid_id").fishing_code.agg(lambda s: s.mode().iat[0])
    v = v.reset_index()
    v["fishing_code"] = np.where(v.kind == "train", v.rfid_id.map(lab), None)
    v["low_data"] = v.n_rows < LOW_DATA_ROWS
    v["always_stationary"] = v.stationary_ratio >= 0.95
    tr_ids = set(v.loc[v.kind == "train", "rfid_id"])
    te_ids = set(v.loc[v.kind == "test", "rfid_id"])
    v["also_in_train"] = v.rfid_id.isin(tr_ids)
    v["also_in_test"] = v.rfid_id.isin(te_ids)
    v["in_testA_sample"] = v.rfid_id.isin(ids_a) & (v.kind == "test")
    v["in_testB_sample"] = v.rfid_id.isin(ids_b) & (v.kind == "test")
    return v


def clean_accidents():
    a = pd.read_excel(os.path.join(RAW, "26년 1~6월 어선 사고현황(테스트 데이터).xlsx"))
    a = a.sort_values("발생일시").reset_index(drop=True)
    a.insert(0, "accident_id", [f"ACC{i + 1:03d}" for i in range(len(a))])
    a["ts"] = a["발생일시"]
    a["ts_hour"] = a["발생일시"].dt.floor("h")
    a["lat"] = a["위도(변환)"]
    a["lon"] = a["경도(변환)"]
    a["fishing_code"] = a["어업면허"].replace({"연승": "채낚기연승낚시"})
    a["unmanned"] = a["발생인원"] == 0                       # 무인 계류선 추정 -> 항적 신호 약함
    a["multi_vessel"] = a["사고선박수"] > 1
    a["coord_precision_m"] = 30                             # 위경도가 초(1/3600도) 단위
    return a


def main():
    t0 = time.time()
    for d in (OUT_TRACKS, OUT_REP):
        os.makedirs(d, exist_ok=True)

    with Pool(6) as pool:
        results = []
        for log, dropped, hourly in pool.imap_unordered(process_file, FILES):
            print(f"  {log['kind']} {log['month']}월: {log['kept_rows']:,}행 저장 ({log['seconds']}s)", flush=True)
            results.append((log, dropped, hourly))
    results.sort(key=lambda r: (r[0]["kind"] != "train", r[0]["month"]))

    logs = pd.DataFrame([r[0] for r in results])
    logs.to_csv(os.path.join(OUT_REP, "cleaning_log.csv"), index=False, encoding="utf-8-sig")
    dr = [r[1] for r in results if len(r[1])]
    (pd.concat(dr, ignore_index=True) if dr else pd.DataFrame()).to_csv(
        os.path.join(OUT_REP, "dropped_rows.csv"), index=False, encoding="utf-8-sig")

    hm = pd.concat([r[2] for r in results], ignore_index=True)
    del results
    print("  연속성/구간 계산...", flush=True)
    gaps = collection_gaps(hm)
    gaps.to_csv(os.path.join(OUT_REP, "collection_gaps.csv"), index=False, encoding="utf-8-sig")
    hm = add_continuity(hm, gaps)
    hm.to_parquet(os.path.join(OUT_DATA, "hourly_metrics.parquet"), index=False, compression="zstd")

    daily = hm.groupby(["kind", "part_dt"]).agg(n_rows=("rfid_id", "size"), n_vessels=("rfid_id", "nunique")).reset_index()
    daily.to_csv(os.path.join(OUT_REP, "daily_counts.csv"), index=False, encoding="utf-8-sig")

    sub = os.path.join(RAW, "테스트셋 및 결과제출 샘플", "제출샘플.xlsx")
    ids_a = pd.read_excel(sub, sheet_name="테스트A", dtype=str).rfid_id
    ids_b = pd.read_excel(sub, sheet_name="테스트B", dtype=str).rfid_id
    pd.DataFrame({"rfid_id": ids_a}).to_csv(os.path.join(OUT_DATA, "testA_ids.csv"), index=False)
    pd.DataFrame({"rfid_id": ids_b}).to_csv(os.path.join(OUT_DATA, "testB_ids.csv"), index=False)

    v = vessel_table(hm, set(ids_a), set(ids_b))
    v.to_parquet(os.path.join(OUT_DATA, "vessels.parquet"), index=False)
    v.to_csv(os.path.join(OUT_REP, "vessels.csv"), index=False, encoding="utf-8-sig")

    acc = clean_accidents()
    acc.to_parquet(os.path.join(OUT_DATA, "accidents_clean.parquet"), index=False)
    acc.to_csv(os.path.join(OUT_DATA, "accidents_clean.csv"), index=False, encoding="utf-8-sig")

    summary = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "params": {"SENTINELS": SENTINELS, "SPIKE_KM": SPIKE_KM, "JUMP_KM": JUMP_KM,
                   "STATIONARY_KM": STATIONARY_KM, "MOVING_KM": MOVING_KM, "SEG_JUMP_KM": SEG_JUMP_KM,
                   "LOW_DATA_ROWS": LOW_DATA_ROWS, "NIGHT_HOURS": sorted(NIGHT_HOURS)},
        "totals": logs.drop(columns=["file", "out_file", "year", "month", "seconds"]).groupby("kind").sum().to_dict("index"),
        "collection_gaps": gaps.astype(str).to_dict("records"),
        "vessels": v.groupby("kind").agg(n=("rfid_id", "size"), low_data=("low_data", "sum"),
                                         always_stationary=("always_stationary", "sum")).to_dict("index"),
        "accidents": int(len(acc)),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_REP, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=lambda o: int(o) if isinstance(o, np.integer) else str(o))
    print(json.dumps(summary["totals"], ensure_ascii=False, indent=1, default=int))
    print(f"완료 ({summary['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
