"""Prepare causal, unscaled algae windows and METRICS.md evaluation folds.

Only source dates at or before each base date enter observations. ASOS day D
becomes available at D+1. Water publication times are unavailable, so this is
event-time retrospective prediction. Target matching dates are label metadata.

The first 15 X channels deliberately retain NaN before the first known value.
Fit imputation/scaling with fit_scaler on the CURRENT fold's training rows only.
No scaler is fit while creating this shared cache.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

WATER = ['iem_wtrtp', 'iem_ph', 'iem_doc', 'iem_trp', 'iem_tur', 'iem_chla', 'iem_bgalage_cell_co']
WEATHER = ['avgTa', 'minTa', 'maxTa', 'sumRn', 'avgWs', 'avgRhm', 'sumSsHr', 'sumGsr']
TARGET = 'iem_bgalage_cell_co'
VALUE_FEATURES = len(WATER) + len(WEATHER)
DEFAULT_RAW = r'inputs/algae'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def _numeric(frame, columns, audit, prefix):
    for name in columns:
        if name not in frame:
            raise ValueError(f'Missing {prefix} column {name}')
        original = frame[name]
        parsed = pd.to_numeric(original, errors='coerce')
        finite = np.isfinite(parsed.to_numpy(dtype=float))
        audit[f'{prefix}.{name}'] = {
            'source_missing': int(original.isna().sum()),
            'non_numeric_coerced': int((original.notna() & parsed.isna()).sum()),
            'nonfinite_to_missing': int((parsed.notna() & ~finite).sum()),
        }
        frame[name] = parsed.where(finite)


def _daily_station(water, weather, station, calendar):
    water_series = water.loc[water.station_id.eq(station.station_id)].set_index('date')[WATER]
    weather_series = weather.loc[weather.station_key.eq(station.asos_key)].set_index('available_date')[WEATHER]
    raw = pd.concat([water_series.reindex(calendar), weather_series.reindex(calendar)], axis=1)
    observed = raw.notna().to_numpy(dtype=np.float32)
    causal_values = raw.ffill().to_numpy(dtype=np.float64)
    ages = np.empty_like(causal_values, dtype=np.float32)
    time = np.arange(len(calendar))
    for column in range(raw.shape[1]):
        last = np.maximum.accumulate(np.where(observed[:, column] > 0, time, -100000))
        ages[:, column] = np.minimum(time - last, 365) / 365.0
    return causal_values, observed, ages


def build_arrays(water, weather, stations, pairs, lookback=56):
    """Pure preparation function; preserves the supplied pair order and split."""
    if lookback < 1:
        raise ValueError('lookback must be positive')
    water, weather, stations, pairs = (frame.copy() for frame in (water, weather, stations, pairs))
    for frame, required, name in [
        (water, ['station_id', 'chck_de', *WATER], 'water'),
        (weather, ['stnId', 'tm', *WEATHER], 'weather'),
        (stations, ['station_id', 'asos_stn_id'], 'stations'),
        (pairs, ['station_id', 'base_date', 'target_date', 'split'], 'pairs'),
    ]:
        missing = set(required) - set(frame.columns)
        if missing:
            raise ValueError(f'Missing {name} columns: {sorted(missing)}')
    audit = {}
    _numeric(water, WATER, audit, 'water')
    _numeric(weather, WEATHER, audit, 'weather')
    for frame in [water, stations, pairs]:
        if frame.station_id.isna().any():
            raise ValueError('Missing station ID')
        frame['station_id'] = frame.station_id.astype(str)
    water['date'] = pd.to_datetime(water.chck_de, errors='raise').dt.normalize()
    weather['observation_date'] = pd.to_datetime(weather.tm, errors='raise').dt.normalize()
    weather['available_date'] = weather.observation_date + pd.Timedelta(days=1)
    weather['station_key'] = pd.to_numeric(weather.stnId, errors='raise').astype(int).astype(str)
    stations['asos_key'] = pd.to_numeric(stations.asos_stn_id, errors='raise').astype(int).astype(str)
    pairs['base_date'] = pd.to_datetime(pairs.base_date, errors='raise').dt.normalize()
    pairs['target_date'] = pd.to_datetime(pairs.target_date, errors='raise').dt.normalize()
    if water.duplicated(['station_id', 'date']).any():
        raise ValueError('Duplicate water station/date')
    if weather.duplicated(['station_key', 'available_date']).any():
        raise ValueError('Duplicate weather station/date')
    if stations.station_id.duplicated().any():
        raise ValueError('Duplicate station metadata')
    if pairs.duplicated(['station_id', 'base_date']).any():
        raise ValueError('Duplicate prediction station/base_date')
    if not set(pairs.split).issubset({'train', 'valid', 'test', 'excluded'}):
        raise ValueError('Unknown official split')
    if not set(pairs.station_id).issubset(set(stations.station_id)):
        raise ValueError('Unknown target station')
    lead_days = (pairs.target_date - pairs.base_date).dt.days
    if not lead_days.between(4, 10).all():
        raise ValueError('Target outside base+7 +/-3 days')
    raw_target = water.set_index(['station_id', 'date'])[TARGET]
    index = pd.MultiIndex.from_arrays([pairs.station_id, pairs.target_date])
    y_raw = raw_target.reindex(index).to_numpy(dtype=np.float64)
    if not np.isfinite(y_raw).all() or np.any(y_raw < 0):
        raise ValueError('Missing, nonfinite or negative target label')
    if water[TARGET].dropna().lt(0).any():
        raise ValueError('Negative historical cell count')
    # This transformation stays inside the observed history, before causal LOCF.
    water[TARGET] = np.log10(water[TARGET] + 1)
    start = min(pairs.base_date.min() - pd.Timedelta(days=lookback - 1),
                water.date.min(), weather.available_date.min())
    calendar = pd.date_range(start, pairs.base_date.max(), freq='D')
    station_ids = sorted(stations.station_id.unique().tolist())
    station_pos = {name: i for i, name in enumerate(station_ids)}
    lookup = {name: _daily_station(water, weather, row, calendar)
              for name, row in stations.set_index('station_id', drop=False).iterrows()}
    rows = len(pairs)
    values = np.empty((rows, lookback, VALUE_FEATURES), dtype=np.float32)
    masks = np.empty_like(values)
    ages = np.empty_like(values)
    aux = np.zeros((rows, lookback, len(station_ids) + 2), dtype=np.float32)
    ly_k0 = np.empty(rows, dtype=np.float64)
    available = np.empty(rows, dtype=bool)
    current_observed = np.empty(rows, dtype=bool)
    current_age_days = np.empty(rows, dtype=np.int16)
    cell_column = WATER.index(TARGET)
    for i, row in enumerate(pairs.itertuples(index=False)):
        end = (row.base_date - calendar[0]).days + 1
        begin = end - lookback
        if begin < 0:
            raise ValueError('Insufficient history padding')
        series, actual, elapsed = lookup[row.station_id]
        values[i], masks[i], ages[i] = (array[begin:end] for array in (series, actual, elapsed))
        aux[i, :, station_pos[row.station_id]] = 1
        day_of_year = calendar[begin:end].dayofyear.to_numpy(dtype=float)
        aux[i, :, -2] = np.sin(2 * np.pi * day_of_year / 365.25)
        aux[i, :, -1] = np.cos(2 * np.pi * day_of_year / 365.25)
        cell = series[end - 1, cell_column]
        available[i] = bool(np.isfinite(cell))
        ly_k0[i] = cell if available[i] else 0.0
        current_observed[i] = bool(actual[end - 1, cell_column] > 0)
        current_age_days[i] = int(np.rint(elapsed[end - 1, cell_column] * 365))
    names = ['water.' + name for name in WATER] + ['weather.' + name for name in WEATHER]
    feature_names = (names + ['observed.' + name for name in names] +
                     ['age365.' + name for name in names] +
                     ['station.' + name for name in station_ids] + ['dayofyear.sin', 'dayofyear.cos'])
    X = np.concatenate([values, masks, ages, aux], axis=2)
    if np.isinf(X).any() or not np.isfinite(X[:, :, VALUE_FEATURES:]).all():
        raise ValueError('Invalid prepared feature values or masks')
    arrays = {
        'X': X, 'y_log': np.log10(y_raw + 1), 'y_raw': y_raw, 'ly_k0': ly_k0,
        'split': pairs.split.to_numpy(dtype='<U8'),
        'group': pairs.station_id.to_numpy(dtype=str),
        'base_date': pairs.base_date.dt.strftime('%Y-%m-%d').to_numpy(dtype='<U10'),
        'target_date': pairs.target_date.dt.strftime('%Y-%m-%d').to_numpy(dtype='<U10'),
        'sample_id': np.asarray([f'{s}:{d:%Y-%m-%d}' for s, d in zip(pairs.station_id, pairs.base_date)], dtype=str),
        'feature_names': np.asarray(feature_names, dtype=str),
        'ly_k0_available': available, 'ly_k0_observed': current_observed,
        'ly_k0_age_days': current_age_days,
    }
    split_counts = {s: int(np.sum(arrays['split'] == s)) for s in ['train', 'valid', 'test', 'excluded']}
    crossing = pairs.loc[pairs.split.eq('train') & pairs.target_date.ge(pd.Timestamp('2025-01-01')),
                         ['station_id', 'base_date', 'target_date']]
    meta = {
        'schema_version': 1, 'dataset': 'algae', 'rows': rows, 'lookback': lookback,
        'shape': list(X.shape), 'feature_names': feature_names, 'value_feature_count': VALUE_FEATURES,
        'split_counts': split_counts, 'official_split_preserved': True,
        'source_numeric_audit': audit, 'stations': station_ids, 'weather_lag_days': 1,
        'raw_window_missing_values': int(np.isnan(values).sum()),
        'raw_window_scaler_fitted': False,
        'base_cell_missing_by_split': {s: int(np.sum((arrays['split'] == s) & ~current_observed)) for s in split_counts},
        'base_cell_no_past_observation': int(np.sum(~available)),
        'late_train_labels_kept': crossing.astype(str).to_dict('records'),
        'baseline': 'ly_k0 = log10(last_nonmissing_cell_count_asof_base_date + 1); no past observation -> 0, with availability/mask/age saved separately',
        'neural_target': 'delta_log = y_log - ly_k0; prediction=max(0, ly_k0 + network_output)',
        'availability_assumption': 'Retrospective water event time <= base_date; ASOS observed day D available D+1. Water lab publication timestamps unavailable.',
        'fold_scaling': 'First 15 value channels only; training-window median imputation and mean/std fitted separately for every fold. Remaining masks/ages/station/calendar unchanged.',
        'audit': {'future_interpolation': False, 'causal_forward_fill_only': True,
                  'target_date_or_lag_days_in_features': False, 'target_matching_join_in_features': False,
                  'missing_rain_forced_observed_zero': False, 'test_predictions_computed': False,
                  'excluded_inputs': ['target_date', 'lag_days', 'dominant_genus', 'over_caution',
                                      'dam_operation_api', 'unverified_upstream_dams'],
                  'age_cap_days': 365},
    }
    return arrays, meta


def make_splits(arrays, years=range(2019, 2026), include_official=True):
    """Return shared index folds; dates select rows, never become model inputs."""
    base = pd.DatetimeIndex(arrays['base_date'])
    target = np.asarray(arrays['target_date'], dtype='datetime64[D]')
    n = len(base)
    folds = {}
    for year in years:
        year = int(year)
        masks = {
            'train': target < np.datetime64(f'{year - 1}-01-01'),
            'valid': (base.year == year - 1) & np.isin(base.month, range(5, 11)),
            'test': (base.year == year) & np.isin(base.month, range(5, 11)),
        }
        fold = {name: np.flatnonzero(mask).tolist() for name, mask in masks.items()}
        fold.update(kind='rolling', evaluation_year=year,
                    train_target_before=f'{year - 1}-01-01',
                    counts={name: len(index) for name, index in fold.items()})
        if sum(len(v) for k, v in fold.items() if k in ['train', 'valid', 'test']) != len(set(fold['train'] + fold['valid'] + fold['test'])):
            raise ValueError(f'Overlapping rolling fold {year}')
        folds[f'rolling_{year}'] = fold
    if include_official:
        split = np.asarray(arrays['split'])
        fold = {name: np.flatnonzero(split == name).tolist() for name in ['train', 'valid', 'test']}
        fold.update(kind='official_split', evaluation_year=2026,
                    counts={name: len(index) for name, index in fold.items()},
                    train_target_before=None, late_training_labels_kept=True)
        folds['official_2026'] = fold
    for name, fold in folds.items():
        used = np.asarray(fold['train'] + fold['valid'] + fold['test'], dtype=np.int64)
        fold['unused'] = np.setdiff1d(np.arange(n), used).tolist()
        fold['sample_id_sha256'] = {
            split: hashlib.sha256('\n'.join(np.asarray(arrays['sample_id'])[fold[split]].astype(str)).encode()).hexdigest()
            for split in ['train', 'valid', 'test']}
    return folds


def fit_scaler(X, train_idx, value_features=VALUE_FEATURES):
    """Fit value-channel statistics on THIS fold's training input windows only."""
    X = np.asarray(X)
    index = np.asarray(train_idx, dtype=np.int64)
    if X.ndim != 3 or not len(index):
        raise ValueError('Need nonempty training rows in [rows,time,features]')
    if value_features < 1 or value_features > X.shape[-1]:
        raise ValueError('Invalid value feature count')
    if np.any(index < 0) or np.any(index >= len(X)) or len(np.unique(index)) != len(index):
        raise ValueError('Invalid or duplicate training indices')
    fit = np.asarray(X[index, :, :value_features], dtype=np.float64).reshape(-1, value_features)
    if np.isinf(fit).any():
        raise ValueError('Infinite training feature')
    median = np.zeros(value_features)
    for j in range(value_features):
        known = fit[np.isfinite(fit[:, j]), j]
        median[j] = float(np.median(known)) if len(known) else 0.0
    filled = np.where(np.isfinite(fit), fit, median)
    mean = filled.mean(0)
    std = filled.std(0)
    std[std < 1e-8] = 1.0
    return {'value_features': int(value_features), 'median': median.tolist(), 'mean': mean.tolist(),
            'std': std.tolist(), 'clip': [-20.0, 20.0], 'fit_rows': len(index),
            'fit_index_sha256': hashlib.sha256(index.tobytes()).hexdigest(),
            'policy': 'train-window-only; repeated historical dates retain repeated window weight'}


def transform(X, scaler):
    """Apply a previously fitted fold scaler, retaining masks and auxiliaries."""
    X = np.asarray(X)
    count = int(scaler['value_features'])
    out = X.astype(np.float32, copy=True)
    values = np.asarray(X[:, :, :count], dtype=np.float64)
    if np.isinf(values).any():
        raise ValueError('Infinite feature value')
    filled = np.where(np.isfinite(values), values, np.asarray(scaler['median']))
    out[:, :, :count] = np.clip((filled - np.asarray(scaler['mean'])) / np.asarray(scaler['std']), *scaler['clip'])
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite transformed input')
    return out


def prepare(raw_dir=DEFAULT_RAW, output_dir='data', lookback=56):
    raw, out = Path(raw_dir), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    used = ['algae_measure.csv', 'asos_daily.csv', 'stations.csv', 'eval_pairs.csv']
    frames = {name: pd.read_csv(raw / name) for name in used}
    arrays, meta = build_arrays(frames[used[0]], frames[used[1]], frames[used[2]], frames[used[3]], lookback)
    folds = make_splits(arrays)
    source_names = used + [name for name in ['README.md', 'dam_daily.csv', 'dam_operation_api.csv'] if (raw / name).is_file()]
    meta['source_files'] = [{'name': name, 'path': str((raw / name).resolve()),
                             'bytes': (raw / name).stat().st_size, 'sha256': sha256(raw / name),
                             'used_in_features_or_labels': name in used} for name in source_names]
    meta['preparation_source_sha256'] = sha256(__file__)
    target = out / 'algae_raw.npz'
    temporary = out / 'algae_raw.tmp.npz'
    np.savez_compressed(temporary, **arrays)
    temporary.replace(target)
    meta['dataset_sha256'] = sha256(target)
    meta['fold_counts'] = {name: fold['counts'] for name, fold in folds.items()}
    meta['rolling_test_total'] = sum(len(fold['test']) for name, fold in folds.items() if name.startswith('rolling_'))
    _write_json(out / 'algae_metadata.json', meta)
    _write_json(out / 'algae_splits.json', {'schema_version': 1, 'dataset_sha256': meta['dataset_sha256'], 'folds': folds})
    print(json.dumps({'dataset': str(target), 'shape': meta['shape'], 'split_counts': meta['split_counts'],
                      'fold_counts': meta['fold_counts'], 'rolling_test_total': meta['rolling_test_total'],
                      'dataset_sha256': meta['dataset_sha256']}, ensure_ascii=False), flush=True)
    return arrays, meta, folds


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', default=DEFAULT_RAW)
    parser.add_argument('--out', default='data')
    parser.add_argument('--lookback', type=int, default=56)
    args = parser.parse_args()
    prepare(args.raw, args.out, args.lookback)
