"""Shared, fold-local input preparation for every model family.

Public API: load_bundle, get_splits, select_days, fit_transformer,
transform_batch, get_features, make_fold. Fish test days are never capped.
make_fold returns (bundle, full_split, selected_split, transformer, manifest).

Large fishing X is memory-mapped when fishing_raw_X.npy is present; the X
member of the compressed NPZ is not opened in that case. File fingerprints
are SHA256-verified once per (resolved path, size, mtime_ns), then reused by
workers through a stat-checked cache. Set DATAIO_VERIFY_HASH=1 to rehash.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from common import atomic_replace
from prepare_algae import fit_scaler, transform as _scale_values

SELECTION_SEED = 20261116
SCHEMA_VERSION = 1


def _task(task):
    aliases = {'fish': 'fishing', 'vessel': 'fishing', 'fishing': 'fishing', 'algae': 'algae'}
    if task not in aliases:
        raise ValueError(f'Unknown task {task}')
    return aliases[task]


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _canonical_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                   indent=2, allow_nan=False), encoding='utf-8')
    atomic_replace(temporary,path)


def _fingerprint(path, data_dir, expected=None):
    path, data_dir = Path(path).resolve(), Path(data_dir).resolve()
    cache_file = data_dir / '.dataio_fingerprints.json'
    try:
        cache = _read_json(cache_file)
    except (FileNotFoundError, json.JSONDecodeError):
        cache = {}
    stat = path.stat()
    identity = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    old = cache.get(str(path), {})
    if os.environ.get('DATAIO_VERIFY_HASH') != '1' and all(old.get(k) == v for k, v in identity.items()) and len(old.get('sha256', '')) == 64:
        digest = old['sha256']
    else:
        digest = _sha256(path)
        final = path.stat()
        if final.st_size != stat.st_size or final.st_mtime_ns != stat.st_mtime_ns:
            raise ValueError(f'Data file changed during fingerprinting: {path}')
        cache[str(path)] = {**identity, 'sha256': digest}
        _write_json(cache_file, cache)
    if expected is not None and digest != expected:
        raise ValueError(f'Prepared dataset checksum mismatch: {path}')
    return digest


def _indices(index, n, name='indices', allow_empty=True, unique=True):
    values = np.asarray(index)
    if values.ndim != 1 or values.dtype.kind not in 'iu':
        raise ValueError(f'{name} must be an integer index vector')
    values = values.astype(np.int64, copy=False)
    if (not allow_empty and not len(values)) or np.any(values < 0) or np.any(values >= n):
        raise ValueError(f'Invalid {name}')
    if unique and len(np.unique(values)) != len(values):
        raise ValueError(f'Duplicate {name}')
    return values


def load_bundle(task, data_dir='data'):
    """Load labels/metadata, and mmap fishing X without decompressing NPZ X."""
    task, data_dir = _task(task), Path(data_dir)
    raw_path = data_dir / f'{task}_raw.npz'
    meta_path = data_dir / f'{task}_metadata.json'
    if not raw_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f'{task} preparation is incomplete: need {raw_path} and {meta_path}')
    metadata = _read_json(meta_path)
    mmap_path = data_dir / metadata.get('mmap_X', 'fishing_raw_X.npy')
    use_mmap = task == 'fishing' and mmap_path.is_file()
    with np.load(raw_path, allow_pickle=False) as archive:
        bundle = {key: archive[key] for key in archive.files if key != 'X'}
        bundle['X'] = np.load(mmap_path, mmap_mode='r', allow_pickle=False) if use_mmap else archive['X']
    X = bundle['X']
    if X.ndim != 3 or X.dtype != np.float32:
        raise ValueError('Expected float32 X[rows, timesteps, features]')
    if metadata.get('shape') and list(X.shape) != metadata['shape']:
        raise ValueError('Dataset shape differs from preparation metadata')
    required = ['group', 'sample_id', 'base_date', 'y', 'fold', 'n_rec'] if task == 'fishing' else ['group', 'sample_id', 'base_date', 'target_date', 'y_log', 'ly_k0', 'split']
    # Compatibility aliases are canonicalized without recomputing source values.
    if 'group' not in bundle and 'groups' in bundle:
        bundle['group'] = bundle['groups']
    if 'base_date' not in bundle and 'date' in bundle:
        bundle['base_date'] = bundle['date']
    if 'n_rec' not in bundle and 'n_records' in bundle:
        bundle['n_rec'] = bundle['n_records']
    for name in required:
        if name not in bundle or len(bundle[name]) != len(X):
            raise ValueError(f'Missing or unaligned {task} field {name}')
    if len(np.unique(bundle['sample_id'])) != len(X):
        raise ValueError('Duplicate prepared sample_id')
    source_sha = {
        'raw_npz': _fingerprint(raw_path, data_dir, metadata.get('dataset_sha256')),
        'metadata': _fingerprint(meta_path, data_dir),
    }
    if use_mmap:
        source_sha['raw_X_npy'] = _fingerprint(mmap_path, data_dir)
    if task == 'algae':
        splits_path = data_dir / 'algae_splits.json'
        split_file = _read_json(splits_path)
        if split_file.get('dataset_sha256') != source_sha['raw_npz']:
            raise ValueError('Algae splits refer to a different dataset')
        source_sha['splits'] = _fingerprint(splits_path, data_dir)
        bundle['_algae_folds'] = split_file['folds']
    bundle.update(task=task, metadata=metadata, source_sha=source_sha,
                  fingerprint=_canonical_hash(source_sha), dataset_sha256=source_sha['raw_npz'],
                  data_dir=str(data_dir.resolve()), X_is_mmap=use_mmap,
                  fingerprint_policy='SHA256 verified once per path/size/mtime_ns; DATAIO_VERIFY_HASH=1 forces verification')
    return bundle


def get_splits(bundle, task):
    """Return cv0..cv4 for vessels, or the eight named algae folds."""
    task = _task(task)
    if task != bundle.get('task', task):
        raise ValueError('Bundle/task mismatch')
    n = len(bundle['X'])
    if task == 'algae':
        folds = {name: {key: _indices(fold[key], n, f'{name}/{key}') for key in ['train', 'valid', 'test']}
                 for name, fold in bundle['_algae_folds'].items()}
    else:
        fold_ids = np.asarray(bundle['fold'])
        if fold_ids.shape != (n,) or not np.isin(fold_ids, range(5)).all():
            raise ValueError('Fishing fold IDs must be 0..4')
        groups, inv = np.unique(bundle['group'], return_inverse=True)
        minimum = np.full(len(groups), 5, dtype=np.int64)
        maximum = np.full(len(groups), -1, dtype=np.int64)
        np.minimum.at(minimum, inv, fold_ids)
        np.maximum.at(maximum, inv, fold_ids)
        if not np.array_equal(minimum, maximum):
            raise ValueError('Fishing vessel crosses fold boundaries')
        folds = {f'cv{f}': {'train': np.flatnonzero((fold_ids != f) & (fold_ids != (f + 1) % 5)),
                            'valid': np.flatnonzero(fold_ids == (f + 1) % 5),
                            'test': np.flatnonzero(fold_ids == f)} for f in range(5)}
    for name, fold in folds.items():
        combined = np.concatenate([fold[key] for key in ['train', 'valid', 'test']])
        if len(np.unique(combined)) != len(combined):
            raise ValueError(f'Overlapping row partitions in {name}')
    return folds


def select_days(bundle, indices, max_days, seed):
    """Choose at most max_days independently per vessel, then sort by date.

    Use the same selection seed for all model families and initialization
    seeds. Pass None to retain all supplied rows. make_fold never caps test.
    """
    index = _indices(indices, len(bundle['X']))
    if not len(index):
        return index
    order = np.lexsort((index, np.asarray(bundle['base_date'])[index], np.asarray(bundle['group'])[index]))
    ordered = index[order]
    if max_days is None:
        return ordered
    if not isinstance(max_days, (int, np.integer)) or max_days < 1:
        raise ValueError('max_days must be a positive integer or None')
    names = np.asarray(bundle['group'])[ordered]
    boundaries = np.r_[0, np.flatnonzero(names[1:] != names[:-1]) + 1, len(ordered)]
    rng = np.random.default_rng(seed)
    pieces = []
    for begin, end in zip(boundaries[:-1], boundaries[1:]):
        rows = ordered[begin:end]
        if len(rows) > max_days:
            rows = rows[np.sort(rng.choice(len(rows), size=max_days, replace=False))]
        pieces.append(rows)
    return np.concatenate(pieces)


def fit_transformer(bundle, train_idx):
    """Fit only the selected training windows; fixed age conversion is not fit."""
    task = _task(bundle['task'])
    index = _indices(train_idx, len(bundle['X']), 'training indices', allow_empty=False)
    result = fit_scaler(bundle['X'], index, value_features=24 if task == 'fishing' else 15)
    result.update(schema_version=SCHEMA_VERSION, task=task,
                  fixed_feature_divisors={'25': 24.0} if task == 'fishing' else {},
                  fixed_age_policy='Raw hours_since_geometry is capped at24 by preparation; divide by24 to get0..1 for every model family' if task == 'fishing' else 'Age channels are already capped365 days and divided by365',
                  fit_sample_id_sha256=_sample_hash(bundle, index))
    return result


def transform_batch(X, transformer):
    """Impute/scale values and apply the fixed age unit conversion, once."""
    output = _scale_values(X, transformer)
    for column, divisor in transformer.get('fixed_feature_divisors', {}).items():
        output[:, :, int(column)] /= float(divisor)
    if not np.isfinite(output).all():
        raise ValueError('Nonfinite batch after fold-local transformation')
    return output


def get_features(bundle, idx, scaler):
    # Repeated rows are legitimate in sampling-with-replacement training batches.
    index = _indices(idx, len(bundle['X']), unique=False)
    return transform_batch(bundle['X'][index], scaler)


def _sample_hash(bundle, index):
    values = np.asarray(bundle['sample_id'])[index].astype(str)
    return hashlib.sha256('\n'.join(values).encode()).hexdigest()


def _fold_name(task, fold):
    value = str(fold)
    if task == 'fishing':
        for prefix in ['fold', 'cv']:
            if value.startswith(prefix):
                value = value[len(prefix):]
        if value not in ['0', '1', '2', '3', '4']:
            raise ValueError('Fishing fold must be 0..4 / cv0..cv4')
        return 'cv' + value
    if value == '2026':
        return 'official_2026'
    if value.isdigit() and int(value) in range(2019, 2026):
        return 'rolling_' + value
    return value


def _record_summary(bundle, index):
    if 'n_rec' not in bundle:
        return None
    values = np.asarray(bundle['n_rec'])[index]
    return {'sum': int(values.sum()), 'min': int(values.min()),
            'median': float(np.median(values)), 'max': int(values.max())} if len(values) else {'sum': 0, 'min': None, 'median': None, 'max': None}


def budget_training_rows(bundle, index, cap, seed):
    """Sample proportionally inside the training partition before fitting scalers."""
    if not isinstance(cap, int) or cap < 1:
        raise ValueError('max_train_examples must be a positive integer')
    if len(index) <= cap:
        return index.copy()
    if bundle['task'] == 'fishing':
        strata = bundle['y'][index]
    else:
        years = bundle['base_date'][index].astype('U4')
        strata = np.char.add(np.char.add(bundle['group'][index].astype(str), ':'), years)
    _, groups, counts = np.unique(strata, return_inverse=True, return_counts=True)
    # Largest-remainder apportionment preserves the observed stratum proportions.
    quotas, remainders = np.divmod(counts * cap, len(index))
    extra = cap - int(quotas.sum())
    quotas[np.argsort(-remainders, kind='stable')[:extra]] += 1
    rng = np.random.default_rng(seed)
    chosen = [rng.choice(index[groups == group], size=int(quota), replace=False)
              for group, quota in enumerate(quotas) if quota]
    return np.sort(np.concatenate(chosen))


def make_fold(task, fold, data_dir='data', max_train_days=5, max_valid_days=1, max_train_examples=None):
    """Return (bundle, full_split, selected_split, transformer, manifest).

    Fish selects at most five train days and one validation day per vessel by
    default. Full test is retained exactly. Algae never applies vessel day caps.
    The selection seed is 20261116+outer_fold, independent of init/model seed.
    Cached scalers are keyed by source/selection/caps and preprocessing code.
    """
    task = _task(task)
    bundle = load_bundle(task, data_dir)
    name = _fold_name(task, fold)
    all_folds = get_splits(bundle, task)
    if name not in all_folds:
        raise KeyError(f'Unknown {task} fold {fold}; available: {sorted(all_folds)}')
    split = all_folds[name]
    if not all(len(split[key]) for key in ['train', 'valid', 'test']):
        raise ValueError('Training, validation and test must all be nonempty')
    if task == 'fishing':
        seed = SELECTION_SEED + int(name[2:])
        selected = {'train': select_days(bundle, split['train'], max_train_days, seed),
                    'valid': select_days(bundle, split['valid'], max_valid_days, seed),
                    'test': split['test'].copy()}
    else:
        seed = SELECTION_SEED + int(name.rsplit('_', 1)[1])
        selected = {key: index.copy() for key, index in split.items()}
    if max_train_examples is not None:
        selected['train'] = budget_training_rows(bundle, selected['train'], max_train_examples, seed)
    full_hashes = {key: _sample_hash(bundle, index) for key, index in split.items()}
    chosen_hashes = {key: _sample_hash(bundle, index) for key, index in selected.items()}
    identity = {'schema_version': SCHEMA_VERSION, 'dataset_fingerprint': bundle['fingerprint'],
                'task': task, 'fold': name, 'selection_seed': seed,
                'max_train_days': max_train_days if task == 'fishing' else None,
                'max_valid_days': max_valid_days if task == 'fishing' else None,
                'selected_id_hashes': chosen_hashes, 'preprocessor_sha256': _sha256(__file__),
                'value_preprocessor_sha256': _sha256(Path(__file__).with_name('prepare_algae.py'))}
    identity_hash = _canonical_hash(identity)
    cache_path = Path(data_dir) / 'preprocessors' / task / f'{name}-{identity_hash[:16]}.json'
    if cache_path.is_file():
        cached = _read_json(cache_path)
        if cached.get('identity') != identity:
            raise ValueError('Fold transformer cache identity mismatch')
        transformer = cached['transformer']
    else:
        transformer = fit_transformer(bundle, selected['train'])
        _write_json(cache_path, {'identity': identity, 'transformer': transformer})
    groups = {key: np.unique(np.asarray(bundle['group'])[index]) for key, index in split.items()}
    disjoint = {f'{a}_{b}': not np.intersect1d(groups[a], groups[b]).size
                for a, b in [('train', 'valid'), ('train', 'test'), ('valid', 'test')]}
    if task == 'fishing' and not all(disjoint.values()):
        raise ValueError('Fishing vessel group leakage')
    manifest = {
        'schema_version': SCHEMA_VERSION, 'task': task, 'fold': name,
        'dataset_sha256': bundle['dataset_sha256'], 'dataset_fingerprint': bundle['fingerprint'],
        'source_sha': bundle['source_sha'], 'shape': list(bundle['X'].shape),
        'split_counts': {key: len(index) for key, index in split.items()},
        'selected_counts': {key: len(index) for key, index in selected.items()},
        'split_id_hashes': full_hashes, 'selected_id_hashes': chosen_hashes,
        'full_valid_count': len(split['valid']), 'full_test_count': len(split['test']),
        'full_test_kept': np.array_equal(selected['test'], split['test']),
        'group_counts': {key: len(value) for key, value in groups.items()},
        'group_disjoint': disjoint if task == 'fishing' else None,
        'group_policy': 'Disjoint vessels' if task == 'fishing' else 'Stations intentionally recur across chronological folds',
        'selection_seed': seed, 'selection_independent_of_model_and_init_seed': True,
        'max_train_days': max_train_days if task == 'fishing' else None,
        'max_valid_days': max_valid_days if task == 'fishing' else None,
        'max_train_examples': max_train_examples,
        'training_strata': 'gear after one day per vessel' if task == 'fishing' else 'station and base year',
        'test_day_cap': None, 'record_count_summary': {key: _record_summary(bundle, index) for key, index in selected.items()},
        'transformer': transformer, 'transformer_sha256': _canonical_hash(transformer),
        'transformer_fit_sample_id_sha256': chosen_hashes['train'],
        'preprocessor_cache_identity': identity_hash,
        'mmap_X': bundle['X_is_mmap'], 'fingerprint_policy': bundle['fingerprint_policy'],
    }
    return bundle, split, selected, transformer, manifest
