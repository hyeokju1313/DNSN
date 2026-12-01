"""CPU-only, offline reports from COMPLETED prediction files.

No fitting, checkpoint selection or inference happens here. In particular,
official-2026 truths/persistence are scored only when the worker has already
written an official predictions.npz AND metrics.json. Missing fits remain
missing. Dataset X tensors are never loaded by this module.
"""
from __future__ import annotations

import argparse
import csv
import html
import hashlib
import json
import math
import os
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from metrics import (ALGAE_KEYS, algae_metrics, algae_report, aggregate_vessels,
                     cls_metrics, mock_report, vessel_report, contest_rank,
                     algae_error_sensitivity, TESTA_COUNTS)

MODELS = ("catboost", "gru", "matched_gru", "connectome", "rewired")
SEEDS = (0, 1, 2)
FOLDS = {"fishing": tuple(f"cv{i}" for i in range(5)),
         "algae": tuple([f"rolling_{y}" for y in range(2019, 2026)] + ["official_2026"])}
LABELS = {"catboost": "CatBoost", "gru": "일반 GRU", "matched_gru": "파라미터 제한 GRU",
          "connectome": "초파리 커넥톰", "rewired": "재배선", "persistence": "기준일 값 유지"}
COLORS = dict(zip(MODELS, ["#356b9b", "#bb5967", "#4e9bb2", "#197b6e", "#b17d49"]))
COLORS["persistence"] = "#777777"
SCOPE_LABELS = {"fishing_oof": "어선 5-fold OOF", "algae_backtest_yearly": "녹조 2019~2025 연평균",
                "algae_backtest_pooled": "녹조 2019~2025 합산", "algae_2026": "녹조 2026 공식 split"}
STATIONS = {"HP": "해평", "GJGR": "강정·고령", "CS": "칠서", "MGMR": "물금·매리", "DCHN": "대청호 회남"}
CLASS_LABELS = ("연안복합", "자망", "통발", "채낚기연승낚시")


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else default


def clean(value):
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value): return None
    return value


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _find(objects, keys, default=None):
    for obj in objects:
        for key in keys:
            value = obj
            for part in key.split("."):
                if not isinstance(value, dict) or part not in value:
                    value = None; break
                value = value[part]
            if value is not None: return value
    return default


def _hash_fields(value, prefix=""):
    """Collect small provenance hashes without copying long selected-ID lists."""
    found = {}
    if not isinstance(value, dict): return found
    for key, item in value.items():
        name = prefix+str(key)
        if isinstance(item, dict): found.update(_hash_fields(item, name+"."))
        elif isinstance(item, str) and len(item) == 64 and all(c in "0123456789abcdef" for c in item.lower()): found[name] = item
    return found


def _canonical_hash(value):
    return hashlib.sha256(json.dumps(clean(value), sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):digest.update(block)
    return digest.hexdigest()


def _training_events(directory):
    # training.jsonl is the actual restarted worker contract. The legacy name
    # is read only for standalone synthetic/earlier-compatible artifacts.
    for filename in ["training.jsonl","train_log.jsonl"]:
        path=Path(directory)/filename
        if path.exists():
            return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    return []


def _check_declared_identity(directory, raw, manifest, fold_manifest, prediction_identity, data, idx, task, fold, model, seed, pred_path):
    """Validate worker-declared provenance without loading feature tensors."""
    identity=manifest.get("identity",{})
    for name,expected in [("task",task),("fold",fold),("model",model),("seed",seed)]:
        for obj in [raw,identity]:
            if name in obj and obj[name]!=expected:raise ValueError(f"Case {name} identity mismatch {directory}")
    identifiers=[v for v in [raw.get("identity_hash"),manifest.get("identity_hash"),prediction_identity] if v is not None]
    if len(set(identifiers))>1:raise ValueError(f"Prediction/manifest identity mismatch {directory}")
    if raw.get("prediction_sha256") and _sha256(pred_path)!=raw["prediction_sha256"]:
        raise ValueError(f"Stored prediction SHA256 mismatch {directory}")
    raw_sha=_find([fold_manifest,manifest,raw],["dataset_sha256","data_sha256","identity.dataset_sha256","identity.data_sha256"])
    expected_sha=data["metadata"].get("dataset_sha256")
    if raw_sha and expected_sha and raw_sha!=expected_sha:raise ValueError(f"Dataset raw SHA256 mismatch {directory}")
    fingerprints=[v for v in [raw.get("data_fingerprint"),raw.get("dataset_fingerprint"),identity.get("dataset_fingerprint"),fold_manifest.get("dataset_fingerprint")] if v is not None]
    if len(set(fingerprints))>1:raise ValueError(f"Dataset fingerprint mismatch {directory}")
    if fold_manifest:
        if identity.get("fold_manifest_sha256") and _canonical_hash(fold_manifest)!=identity["fold_manifest_sha256"]:
            raise ValueError(f"Fold manifest hash mismatch {directory}")
        if fold_manifest.get("source_sha") and fold_manifest.get("dataset_fingerprint"):
            if _canonical_hash(fold_manifest["source_sha"])!=fold_manifest["dataset_fingerprint"]:
                raise ValueError(f"Dataset source fingerprint mismatch {directory}")
        if identity.get("transformer_sha256") and identity["transformer_sha256"]!=fold_manifest.get("transformer_sha256"):
            raise ValueError(f"Transformer identity mismatch {directory}")
        if fold_manifest.get("full_test_kept") is False or fold_manifest.get("test_day_cap") is not None:
            raise ValueError(f"Test-day capping is disallowed {directory}")
        expected_ids="\n".join(data["sample_id"][np.sort(idx)].astype(str))
        expected_id_hash=hashlib.sha256(expected_ids.encode()).hexdigest()
        for key in ["selected_id_hashes","split_id_hashes"]:
            declared=fold_manifest.get(key,{}).get("test")
            if declared is not None and declared!=expected_id_hash:raise ValueError(f"Test sample-ID hash mismatch {directory}")
    if raw.get("n_test") is not None and raw["n_test"]!=len(idx):raise ValueError(f"Evaluation row count mismatch {directory}")
    if raw.get("n_test_groups") is not None and raw["n_test_groups"]!=len(np.unique(data["group"][idx])):
        raise ValueError(f"Evaluation group count mismatch {directory}")


def _check_common_fold_inputs(records):
    """Selection/scalers are fixed across BOTH family and initialization seed."""
    for task in FOLDS:
        for fold in FOLDS[task]:
            selected=[r for r in records if r["task"]==task and r["fold"]==fold]
            for key in ["dataset_fingerprint","transformer_sha256","selected_id_hashes","split_id_hashes","selected_counts","selection_seed","max_train_days","max_valid_days"]:
                values=[r["fold_manifest"][key] for r in selected if key in r["fold_manifest"]]
                if len({_canonical_hash(v) for v in values})>1:raise ValueError(f"Shared fold inputs differ across models/seeds: {task}/{fold}/{key}")


def load_source(project, task):
    """Only small score/identity arrays: deliberately NEVER access z['X']."""
    project = Path(project)
    allowed = {"fishing": ["y", "group", "groups", "sample_id", "n_rec", "n_records", "base_date", "date", "fold", "source_version"],
               "algae": ["y_log", "ly_k0", "group", "sample_id", "base_date", "target_date", "split", "ly_k0_available"]}[task]
    with np.load(project/"data"/f"{task}_raw.npz", allow_pickle=False) as z:
        d = {key: z[key] for key in allowed if key in z.files}
    if task == "fishing":
        if "group" not in d and "groups" in d: d["group"] = d["groups"]
        if "n_rec" not in d and "n_records" in d: d["n_rec"] = d["n_records"]
        if "base_date" not in d and "date" in d: d["base_date"] = d["date"]
    required = ["y", "group", "sample_id", "n_rec", "base_date", "fold"] if task == "fishing" else ["y_log", "ly_k0", "group", "sample_id", "base_date", "split"]
    missing = set(required)-set(d)
    if missing: raise ValueError(f"Missing {task} score metadata: {sorted(missing)}")
    n = len(d["sample_id"])
    if len(np.unique(d["sample_id"])) != n: raise ValueError(f"Duplicate {task} sample IDs")
    if any(len(d[key]) != n for key in required): raise ValueError("Metadata array lengths differ")
    d["metadata"] = read_json(project/"data"/f"{task}_metadata.json", {})
    return d


def expected_test_indices(project, task, fold, data):
    if task == "fishing":
        return np.flatnonzero(data["fold"] == int(fold[2:]))
    splits = read_json(Path(project)/"data"/"algae_splits.json", {})
    if fold in splits.get("folds", {}):
        return np.asarray(splits["folds"][fold]["test"], dtype=np.int64)
    if fold == "official_2026": return np.flatnonzero(data["split"] == "test")
    year = int(fold.rsplit("_", 1)[-1]); dates = pd.to_datetime(data["base_date"])
    return np.flatnonzero((dates.year == year) & (dates.month >= 5) & (dates.month <= 10))


def load_cases(run, project, models=MODELS, seeds=SEEDS):
    run, project = Path(run), Path(project)
    records, missing, source, warnings = [], [], {}, []
    for task, folds in FOLDS.items():
        for fold in folds:
            for model in models:
                for seed in seeds:
                    directory = run/task/fold/model/f"seed{seed}"
                    pred_path, metric_path = directory/"predictions.npz", directory/"metrics.json"
                    if not pred_path.exists() or not metric_path.exists():
                        missing.append({"task": task, "fold": fold, "model": model, "seed": seed}); continue
                    if task not in source: source[task] = load_source(project, task)
                    d = source[task]
                    with np.load(pred_path, allow_pickle=False) as z:
                        if not {"idx", "pred"}.issubset(z.files): raise ValueError(f"Invalid prediction schema {pred_path}")
                        idx, pred = z["idx"], z["pred"]
                        prediction_identity=str(z["identity_hash"].item()) if "identity_hash" in z.files else None
                    if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer): raise ValueError(f"idx must be integer global row IDs: {directory}")
                    idx = idx.astype(np.int64)
                    if not len(idx) or len(np.unique(idx)) != len(idx) or np.any((idx < 0) | (idx >= len(d["sample_id"]))):
                        raise ValueError(f"Invalid/duplicate prediction indices {directory}")
                    expected = expected_test_indices(project, task, fold, d)
                    if not np.array_equal(np.sort(idx), np.sort(expected)):
                        raise ValueError(f"Incomplete/wrong test rows in {directory}; full held-out fold is required")
                    if task == "fishing":
                        if pred.shape != (len(idx), 4): raise ValueError(f"Fishing pred shape {directory}")
                        aggregate_vessels(pred, d["group"][idx], y=d["y"][idx], n_rec=d["n_rec"][idx], day_id=d["sample_id"][idx])
                    else:
                        if pred.shape == (len(idx), 1): pred = pred[:, 0]
                        if pred.shape != (len(idx),) or not np.isfinite(pred).all(): raise ValueError(f"Algae pred shape/values {directory}")
                        if np.any(pred < 0): raise ValueError(f"Stored algae predictions must already be final nonnegative log counts: {directory}")
                    order = np.argsort(idx); idx, pred = idx[order], pred[order]
                    raw = read_json(metric_path); manifest = read_json(directory/"manifest.json", {})
                    fold_manifest=read_json(directory/"fold_manifest.json",{})
                    model_manifest=read_json(directory/"model_manifest.json",{})
                    _check_declared_identity(directory,raw,manifest,fold_manifest,prediction_identity,d,idx,task,fold,model,seed,pred_path)
                    fits=raw.get("fit",{})
                    resource_objects=[fits,raw,manifest,model_manifest]
                    records.append({"task": task, "fold": fold, "model": model, "seed": seed, "idx": idx, "pred": pred,
                                    "raw": raw, "manifest": manifest, "fold_manifest":fold_manifest,"directory": directory,
                                    "parameters": _find(resource_objects, ["trainable_parameters", "parameters", "P_train", "model_metadata.trainable_parameters", "model.trainable_parameters"]),
                                    "train_seconds": _find(resource_objects, ["train_seconds", "fit_seconds", "timing.train_seconds", "elapsed_seconds"]),
                                    "validation_seconds":_find([fits,raw],["validation_seconds"]),
                                    "evaluation_seconds_this_attempt":raw.get("evaluation_seconds_this_attempt"),
                                    "peak_gib": _find(resource_objects, ["peak_allocated_gib", "peak_gib", "resources.peak_allocated_gib"]),
                                    "evaluation_peak_gib":raw.get("evaluation_peak_allocated_gib"),
                                    "source_hashes": _find([manifest], ["source_hashes", "identity.source_hashes"], {})})
    _check_common_fold_inputs(records)
    return records, missing, source, warnings


def _gather(records, task, scope, model, seed):
    folds = FOLDS[task] if task == "fishing" else (FOLDS[task][:-1] if scope == "backtest" else ("official_2026",))
    selected = [r for r in records if r["task"] == task and r["model"] == model and r["seed"] == seed and r["fold"] in folds]
    if not selected: return None
    idx = np.concatenate([r["idx"] for r in selected]); pred = np.concatenate([r["pred"] for r in selected])
    if len(np.unique(idx)) != len(idx): raise ValueError("OOF predictions contain duplicate global rows")
    order = np.argsort(idx)
    return {"idx": idx[order], "pred": pred[order], "records": selected,
            "complete": len(selected) == len(folds), "folds_completed": sorted(r["fold"] for r in selected),
            "folds_expected": list(folds), "model": model, "seed": seed}


def gather_results(records, source, models=MODELS, seeds=SEEDS):
    rows, gathered, sensitivities = [], {}, {}
    for task in ["fishing", "algae"]:
        if task not in source: continue
        d = source[task]
        for scope in (["oof"] if task == "fishing" else ["backtest", "2026"]):
            for model in models:
                for seed in seeds:
                    g = _gather(records, task, scope, model, seed)
                    if g is None: continue
                    idx, pred = g["idx"], g["pred"]
                    common = {"task": task, "model": model, "seed": seed, "complete": g["complete"],
                              "n_rows": len(idx), "folds_completed": g["folds_completed"], "folds_expected": g["folds_expected"]}
                    parameters = [r["parameters"] for r in g["records"] if isinstance(r["parameters"], (float, int))]
                    timings = [r["train_seconds"] for r in g["records"] if isinstance(r["train_seconds"], (float, int))]
                    peaks = [r["peak_gib"] for r in g["records"] if isinstance(r["peak_gib"], (float, int))]
                    validations=[r["validation_seconds"] for r in g["records"] if isinstance(r["validation_seconds"],(float,int))]
                    evaluations=[r["evaluation_seconds_this_attempt"] for r in g["records"] if isinstance(r["evaluation_seconds_this_attempt"],(float,int))]
                    common.update(parameters=float(np.mean(parameters)) if parameters else None,
                                  train_seconds=float(np.sum(timings)) if len(timings) == len(g["records"]) else None,
                                  peak_gib=float(np.max(peaks)) if peaks else None,
                                  validation_seconds=float(np.sum(validations)) if len(validations)==len(g["records"]) else None,
                                  evaluation_seconds_this_attempt_sum=float(np.sum(evaluations)) if len(evaluations)==len(g["records"]) else None)
                    if task == "fishing":
                        metrics = vessel_report(d["y"][idx], pred, d["group"][idx], n_rec=d["n_rec"][idx],
                                                day_id=d["sample_id"][idx], fold=d["fold"][idx])
                        # A held-out vessel may belong to exactly one OOF fold.
                        g["vessel"] = aggregate_vessels(pred, d["group"][idx], y=d["y"][idx], n_rec=d["n_rec"][idx],
                                                        day_id=d["sample_id"][idx], fold=d["fold"][idx])
                        rows.append({**common, "scope": "fishing_oof", **metrics})
                    else:
                        year = pd.to_datetime(d["base_date"][idx]).year.to_numpy()
                        if scope == "backtest":
                            pooled, yearly = algae_report(d["y_log"][idx], pred, year)
                            rows.append({**common, "scope": "algae_backtest_pooled", **pooled})
                            rows.append({**common, "scope": "algae_backtest_yearly", **yearly})
                        else: rows.append({**common, "scope": "algae_2026", **algae_metrics(d["y_log"][idx], pred)})
                    gathered[(task, scope, model, seed)] = g
            if task == "algae":
                # Baselines never reveal a future scope before a prediction file
                # actually exists. Prefer the full scope, otherwise clearly partial.
                candidates = [g for (t, s, _, _), g in gathered.items() if t == task and s == scope]
                if candidates:
                    anchor = sorted(candidates, key=lambda x: (-int(x["complete"]), -len(x["idx"]), x["model"], x["seed"]))[0]
                    idx = anchor["idx"]; baseline = np.maximum(d["ly_k0"][idx], 0)
                    common = {"task": "algae", "model": "persistence", "seed": None, "complete": anchor["complete"],
                              "n_rows": len(idx), "folds_completed": anchor["folds_completed"], "folds_expected": anchor["folds_expected"],
                              "parameters": 0, "train_seconds": 0, "peak_gib": None}
                    year = pd.to_datetime(d["base_date"][idx]).year.to_numpy()
                    if scope == "backtest":
                        pooled, yearly = algae_report(d["y_log"][idx], baseline, year)
                        rows += [{**common, "scope": "algae_backtest_pooled", **pooled}, {**common, "scope": "algae_backtest_yearly", **yearly}]
                    else: rows.append({**common, "scope": "algae_2026", **algae_metrics(d["y_log"][idx], baseline)})
                    per_seed = {}
                    for fitted_seed in seeds:
                        comparable = {model: g["pred"] for (t, s, model, seed), g in gathered.items()
                                      if t == "algae" and s == scope and g["complete"] and np.array_equal(g["idx"], idx) and seed == fitted_seed}
                        if comparable and len(idx) >= 7:
                            per_seed[str(fitted_seed)] = algae_error_sensitivity(d["y_log"][idx], comparable, baseline, 5)
                    if per_seed:
                        sensitivities[scope] = {"reference": "persistence ly_k0", "fitted_seeds": per_seed,
                                               "not_for_selection_or_primary_ranking": True}
    return rows, gathered, sensitivities


def summarize(rows, seeds=SEEDS):
    summaries = []
    keys = [(scope, model) for scope in SCOPE_LABELS for model in (*MODELS, "persistence")]
    for scope, model in keys:
        selected = [r for r in rows if r["scope"] == scope and r["model"] == model]
        if not selected: continue
        complete = [r for r in selected if r["complete"]]
        used = complete if complete else selected
        resource_fields=("parameters","train_seconds","validation_seconds","evaluation_seconds_this_attempt_sum","peak_gib")
        fields = ("acc", "micro_f1", "macro_f1", "balanced_accuracy",*resource_fields) if scope == "fishing_oof" else (*ALGAE_KEYS,*resource_fields)
        out = {"scope": scope, "model": model, "seed_count": len([r for r in used if r["seed"] is not None]),
               "seed_values": sorted(r["seed"] for r in used if r["seed"] is not None),
               "scope_complete": all(r["complete"] for r in used),
               "all_planned_seeds_complete": model == "persistence" or len(complete) == len(seeds),
               "n_rows_per_seed": [r["n_rows"] for r in used], "partial_seed_rows_not_mixed_into_full_scope_mean": bool(complete and len(complete) != len(selected))}
        for field in fields:
            values = [r.get(field) for r in used]
            finite = [v for v in values if isinstance(v, (float, int)) and np.isfinite(v)]
            out[field+"_mean"] = float(np.mean(finite)) if len(finite) == len(values) else None
            out[field+"_seed_sd"] = float(np.std(finite, ddof=1)) if len(finite) == len(values) and len(finite) > 1 and model != "persistence" else None
        if scope == "fishing_oof":
            for name in ["score", "se", "covered_testA_weight"]:
                values = [r["mock"][name] for r in used]
                out["mock_"+name+"_mean"] = float(np.mean(values))
                out["mock_"+name+"_seed_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            out["n_vessels_per_seed"] = [r["n"] for r in used]
            out["class_f1_seed_mean"] = np.mean([r["f1_by_class"] for r in used], axis=0).tolist()
        summaries.append(out)
    return summaries


def _bootstrap_units(numerators, denominators, *, reducer, n=5000, seed=0, unit="cluster", confidence=.9):
    """Fast paired cluster bootstrap with sufficient statistics.

    Every model uses the same sampled units. Fish accuracy uses correct/one,
    annual mean uses yearly lRMSE/one; pooled lRMSE uses yearly/block SSE/n.
    Draw batching changes memory use, not the paired sampling distribution.
    """
    names = list(numerators); denom = np.asarray(denominators, float)
    if n < 2 or len(names) < 2: return {"status": "disabled_or_insufficient_models", "pairs": []}
    if denom.ndim != 1 or len(denom) == 0 or np.any(denom <= 0): raise ValueError("Invalid bootstrap units")
    arrays = {name: np.asarray(numerators[name], float) for name in names}
    if any(a.shape != denom.shape or not np.isfinite(a).all() for a in arrays.values()): raise ValueError("Unpaired bootstrap statistics")
    apply = np.sqrt if reducer == "rmse" else (lambda x: x)
    points = {name: float(apply(a.sum()/denom.sum())) for name, a in arrays.items()}
    samples = np.empty((n, len(names))); rng = np.random.default_rng(seed)
    batch = max(1, min(256, int(2_000_000/len(denom))))
    for start in range(0, n, batch):
        count = min(batch, n-start)
        draw = rng.integers(0, len(denom), size=(count, len(denom)))
        resampled_denom = denom[draw].sum(1)
        for j, name in enumerate(names): samples[start:start+count, j] = apply(arrays[name][draw].sum(1)/resampled_denom)
    alpha = (1-confidence)/2; pairs = []
    for a, b in zip(names[:-1], names[1:]):
        diff = samples[:, names.index(b)]-samples[:, names.index(a)]
        interval = np.quantile(diff, [alpha, 1-alpha]) if len(denom) >= 2 else [None, None]
        pairs.append({"model_a": a, "model_b": b, "difference_b_minus_a": points[b]-points[a],
                      "ci_low": interval[0], "ci_high": interval[1], "valid_replicates": n,
                      "undefined_replicates": 0, "n_clusters": len(denom)})
    return {"status": "defined" if len(denom) >= 2 else "insufficient_independent_clusters", "pairs": pairs,
            "confidence": confidence, "n_bootstrap": n, "sampling_unit": unit, "seed": seed,
            "same_draws_for_all_models": True, "conditional_on_fitted_seed": True,
            "small_cluster_warning": "Few independent units; seven years do not provide high-precision inference" if len(denom) < 10 else None}


def paired_intervals(gathered, source, models=MODELS, seeds=SEEDS, repeats=5000):
    results = []
    if repeats == 0: return [{"status": "disabled", "reason": "bootstrap repeats set to zero"}]
    for task, scopes in [("fishing", ["oof"]), ("algae", ["backtest", "2026"])]:
        if task not in source: continue
        d = source[task]
        for scope in scopes:
            for seed in seeds:
                entries = {m: gathered[(task, scope, m, seed)] for m in models
                           if (task, scope, m, seed) in gathered and gathered[(task, scope, m, seed)]["complete"]}
                # Preserve the specified adjacent-family comparisons: do not
                # connect unrelated families across missing intermediate models.
                for left, right in zip(models[:-1], models[1:]):
                    if left not in entries or right not in entries: continue
                    a, b = entries[left], entries[right]
                    if not np.array_equal(a["idx"], b["idx"]): raise ValueError("Paired models use different OOF rows")
                    idx = a["idx"]
                    if task == "fishing":
                        va, vb = a["vessel"], b["vessel"]
                        if not np.array_equal(va["ids"], vb["ids"]): raise ValueError("Paired vessel IDs differ")
                        numerator = {left: (va["prediction"] == va["y"]).astype(float), right: (vb["prediction"] == vb["y"]).astype(float)}
                        r = _bootstrap_units(numerator, np.ones(len(va["ids"])), reducer="mean", n=repeats, seed=seed+719, unit="vessel")
                        results.append({"scope": "fishing_oof", "fitted_seed": seed, "metric": "accuracy_micro_f1", **r})
                    else:
                        y = d["y_log"][idx]; date = pd.to_datetime(d["base_date"][idx])
                        if scope == "backtest":
                            unit = date.year.to_numpy()
                        else: unit = (date.year.astype(str)+":"+(date.dayofyear//14).astype(str)).to_numpy()
                        unique, inverse = np.unique(unit, return_inverse=True)
                        count = np.bincount(inverse, minlength=len(unique)).astype(float)
                        squared = {m: np.bincount(inverse, weights=(g["pred"]-y)**2, minlength=len(unique)) for m, g in [(left,a),(right,b)]}
                        r = _bootstrap_units(squared, count, reducer="rmse", n=repeats, seed=seed+719, unit="year" if scope == "backtest" else "calendar14day_all_stations")
                        results.append({"scope": "algae_backtest_pooled" if scope == "backtest" else "algae_2026", "fitted_seed": seed, "metric": "lRMSE", **r})
                        if scope == "backtest":
                            annual = {m: np.sqrt(sse/count) for m, sse in squared.items()}
                            r = _bootstrap_units(annual, np.ones(len(unique)), reducer="mean", n=repeats, seed=seed+719, unit="year")
                            results.append({"scope": "algae_backtest_yearly", "fitted_seed": seed, "metric": "lRMSE", **r})
    return results


def _font():
    path = Path("C:/Windows/Fonts/malgun.ttf")
    if path.exists():
        font_manager.fontManager.addfont(str(path)); plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(path)).get_name()
    plt.rcParams["axes.unicode_minus"] = False


def _save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig)


def _blank(ax, message="완료된 예측이 없습니다"):
    ax.text(.5, .5, message, transform=ax.transAxes, ha="center", va="center", color="#63746e"); ax.set_axis_off()


def _bars(ax, summaries, scope, metric, *, title, ylabel):
    rows = [r for r in summaries if r["scope"] == scope and r.get(metric+"_mean") is not None]
    if not rows: _blank(ax); return
    positions = np.arange(len(rows)); values = [r[metric+"_mean"] for r in rows]
    ax.bar(positions, values, color=[COLORS[r["model"]] for r in rows], alpha=.88)
    # Unknown (single-seed) SD is not drawn as a zero-width error bar.
    for position,value,row in zip(positions,values,rows):
        deviation=row.get(metric+"_seed_sd")
        if deviation is not None:ax.errorbar(position,value,yerr=deviation,fmt="none",ecolor="#222222",capsize=3,elinewidth=1)
    ax.set_xticks(positions, [LABELS[r["model"]]+(" [부분]" if not r["scope_complete"] else "") for r in rows], rotation=22, ha="right", fontsize=8)
    ax.set(title=title, ylabel=ylabel); ax.grid(axis="y", alpha=.15); ax.set_axisbelow(True)
    for x, value, row in zip(positions, values, rows):
        ax.annotate(f"{value:.3f}\nn={row['seed_count']}" if row["model"] != "persistence" else f"{value:.3f}", (x,value),
                    xytext=(0,4 if value >= 0 else -22), textcoords="offset points", ha="center", fontsize=7)
    ax.margins(y=.25)


def plot_fishing(summaries, gathered, source, out):
    fig, axes = plt.subplots(1,3,figsize=(14,4.6),layout="constrained")
    for ax, metric, name in zip(axes,["acc","mock_score","macro_f1"],["선박 정확도 = micro-F1 ↑","Test-A 분포 모의채점 ↑","선박 macro-F1 · 보조 ↑"]):
        _bars(ax,summaries,"fishing_oof",metric,title=name,ylabel="점수")
        if ax.axison:ax.set_ylim(0,1.1)
    fig.suptitle("어선 5-fold OOF · 막대 오차는 학습 seed 표준편차",fontsize=12);_save(fig,out/"fishing_comparison.png")
    fig,axes=plt.subplots(2,3,figsize=(12,8.3),layout="constrained")
    for ax,model in zip(axes.flat,MODELS):
        options=[g for (t,s,m,_),g in gathered.items() if t=="fishing" and m==model]
        if not options:_blank(ax);continue
        g=sorted(options,key=lambda x:(not x["complete"],x["seed"]))[0];v=g["vessel"]
        cm=np.asarray(cls_metrics(v["y"],v["prediction"])["confusion_matrix"])
        ax.imshow(cm,cmap="Blues");ax.set(title=f"{LABELS[model]} · seed {g['seed']} · {len(v['ids'])}척"+(" [부분]" if not g["complete"] else ""),xlabel="예측",ylabel="정답")
        ax.set_xticks(range(4),["연안복합","자망","통발","채낚기"],rotation=25,fontsize=7);ax.set_yticks(range(4),["연안복합","자망","통발","채낚기"],fontsize=7)
        for i in range(4):
            for j in range(4):ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=8,color="white" if cm[i,j]>cm.max()*.55 else "#173b35")
    for ax in list(axes.flat)[len(MODELS):]:ax.axis("off")
    fig.suptitle("선박별 로그 확률 평균의 혼동행렬 · 가장 작은 완료 seed",fontsize=12);_save(fig,out/"fishing_confusion.png")


def plot_algae(summaries, gathered, source, out):
    fig,axes=plt.subplots(3,5,figsize=(20,11),layout="constrained")
    for row,scope in enumerate(["algae_backtest_yearly","algae_backtest_pooled","algae_2026"]):
        for col,key in enumerate(ALGAE_KEYS):
            _bars(axes[row,col],summaries,scope,key,title=f"{SCOPE_LABELS[scope]}\n{key} {'↓' if key in ['lRMSE','lMAE'] else '↑'}",ylabel=key)
    fig.suptitle("녹조 지표 · seed 표준편차와 표본 재추출 구간은 별개",fontsize=13);_save(fig,out/"algae_comparison.png")
    fig,axes=plt.subplots(1,2,figsize=(13,4.8),layout="constrained")
    d=source.get("algae")
    if d is None:
        for ax in axes:_blank(ax)
    else:
        for model in (*MODELS,"persistence"):
            by_year={}
            for (task,scope,name,seed),g in gathered.items():
                if task!="algae" or scope!="backtest" or (model!="persistence" and name!=model):continue
                if model=="persistence" and name!=next(iter([k[2] for k in gathered if k[0]=="algae" and k[1]=="backtest"]),None):continue
                idx=g["idx"];year=pd.to_datetime(d["base_date"][idx]).year.to_numpy()
                pred=d["ly_k0"][idx] if model=="persistence" else g["pred"]
                for y in np.unique(year):
                    metric=algae_metrics(d["y_log"][idx][year==y],pred[year==y])["lRMSE"]
                    by_year.setdefault(int(y),[]).append(metric)
            if by_year:
                xs=sorted(by_year);ys=[np.mean(by_year[x]) for x in xs];sd=[np.std(by_year[x],ddof=1) if len(by_year[x])>1 else 0 for x in xs]
                axes[0].errorbar(xs,ys,yerr=sd,label=LABELS[model],color=COLORS[model],marker="o",markersize=3,linewidth=1,capsize=2)
        axes[0].set(title="연도별 lRMSE · 연도당 별도 학습",xlabel="평가 연도",ylabel="lRMSE ↓");axes[0].grid(alpha=.15)
        handles,_=axes[0].get_legend_handles_labels()
        if handles:axes[0].legend(fontsize=7,ncol=2)
        else:_blank(axes[0])
        # A station view only uses already written official predictions; if
        # absent, it explicitly shows the completed backtest instead.
        display_scope="2026" if any(t=="algae" and s=="2026" for t,s,_,_ in gathered) else "backtest"
        stations=sorted(np.unique(d["group"]))
        for model in MODELS:
            station_values={s:[] for s in stations}
            for (t,s,m,_),g in gathered.items():
                if t!="algae" or s!=display_scope or m!=model:continue
                for station in stations:
                    selected=d["group"][g["idx"]]==station
                    if selected.any():station_values[station].append(algae_metrics(d["y_log"][g["idx"]][selected],g["pred"][selected])["lRMSE"])
            values=[np.mean(station_values[s]) if station_values[s] else np.nan for s in stations]
            if np.isfinite(values).any():axes[1].plot(range(len(stations)),values,marker="o",markersize=3,linewidth=1,label=LABELS[model],color=COLORS[model])
        axes[1].set(title=f"지점별 lRMSE · {'2026' if display_scope=='2026' else '완료 백테스트'}",ylabel="lRMSE ↓")
        axes[1].set_xticks(range(len(stations)),[STATIONS.get(str(s),str(s)) for s in stations],rotation=20,ha="right",fontsize=8);axes[1].grid(alpha=.15)
        if not axes[1].lines:_blank(axes[1])
        else:axes[1].legend(fontsize=7,ncol=2)
    _save(fig,out/"algae_year_station.png")
    fig,axes=plt.subplots(5,1,figsize=(13,12),layout="constrained")
    if d is None:
        for ax in axes:_blank(ax)
    else:
        display_scope="2026" if any(t=="algae" and s=="2026" for t,s,_,_ in gathered) else "backtest"
        options=[g for (t,s,_,_),g in gathered.items() if t=="algae" and s==display_scope]
        if not options:
            for ax in axes:_blank(ax)
        else:
            anchor=sorted(options,key=lambda g:(not g["complete"],-len(g["idx"]),g["seed"]))[0]
            idx=anchor["idx"]
            if display_scope=="backtest":
                years=pd.to_datetime(d["base_date"][idx]).year.to_numpy();idx=idx[years==years.max()]
            stations=sorted(np.unique(d["group"][idx]))
            for ax,station in zip(axes,stations):
                si=idx[d["group"][idx]==station];si=si[np.argsort(d["base_date"][si])]
                dates=pd.to_datetime(d["base_date"][si]);truth=10**d["y_log"][si]-1
                ax.plot(dates,truth,"k.-",label="실측",linewidth=1.1,markersize=3)
                ax.plot(dates,10**d["ly_k0"][si]-1,color=COLORS["persistence"],linestyle=":",linewidth=.9,label="기준일 값 유지")
                for model in MODELS:
                    vectors=[]
                    for (t,s,m,_),g in gathered.items():
                        if t!="algae" or s!=display_scope or m!=model:continue
                        lookup={int(i):float(p) for i,p in zip(g["idx"],g["pred"])}
                        if all(int(i) in lookup for i in si):vectors.append([lookup[int(i)] for i in si])
                    if vectors:
                        display=np.mean(vectors,axis=0)
                        if display.max()<300:ax.plot(dates,10**display-1,label=LABELS[model],color=COLORS[model],linewidth=.8,alpha=.8)
                        else:ax.text(.01,.95,f"{LABELS[model]}: 큰 값의 곡선 생략 · 원 지표 유지",transform=ax.transAxes,va="top",fontsize=7,color=COLORS[model])
                ax.set(title=STATIONS.get(str(station),str(station)),ylabel="cells/mL · symlog",yscale="symlog");ax.grid(alpha=.15)
            for ax in axes[len(stations):]:ax.axis("off")
            if stations:axes[0].legend(fontsize=7,ncol=4)
    fig.suptitle("완료된 예측만 표시 · 곡선은 seed별 로그 예측 평균의 시각화(성능은 seed별 평가)",fontsize=11);_save(fig,out/"algae_predictions.png")


def plot_learning_resources(records,summaries,out):
    fig,axes=plt.subplots(1,2,figsize=(13,4.4),layout="constrained")
    for ax,task in zip(axes,["fishing","algae"]):
        choices=[r for r in records if r["task"]==task and r["model"]!="catboost"]
        preferred="cv0" if task=="fishing" else ("official_2026" if any(r["fold"]=="official_2026" for r in choices) else "rolling_2025")
        if choices and not any(r["fold"]==preferred for r in choices):
            preferred=sorted({r["fold"] for r in choices},reverse=task=="algae")[0]
        for model in MODELS:
            candidates=[r for r in choices if r["model"]==model and r["fold"]==preferred]
            if not candidates:continue
            r=sorted(candidates,key=lambda x:x["seed"])[0];events=_training_events(r["directory"])
            xy=[(_find([e],["validation_round","epoch","epochs","step"]),_find([e],["val_loss","valid_loss","validation_loss"])) for e in events]
            xy=[(x,y) for x,y in xy if x is not None and y is not None]
            if xy:ax.plot([x for x,y in xy],[y for x,y in xy],color=COLORS[model],label=f"{LABELS[model]} · {preferred} seed{r['seed']}",linewidth=1)
        if ax.lines:ax.set(title="어선 검증 손실" if task=="fishing" else "녹조 검증 손실",xlabel="검증 round (전체 데이터 pass와 다름)",ylabel="검증 손실");ax.grid(alpha=.15);ax.legend(fontsize=7)
        else:_blank(ax,"아직 완료 모델의 검증 손실 로그가 없습니다")
    _save(fig,out/"learning.png")
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for col,scope in enumerate(["fishing_oof","algae_2026"]):
        metric="acc_mean" if col==0 else "lRMSE_mean"
        for row,xkey in enumerate(["parameters_mean","train_seconds_mean"]):
            ax=axes[row,col]
            for r in summaries:
                if r["scope"]!=scope or r["model"]=="persistence" or r.get(xkey) is None or r.get(metric) is None or r[xkey]<=0:continue
                ax.scatter(r[xkey],r[metric],s=45,color=COLORS[r["model"]],label=LABELS[r["model"]])
            if ax.collections:
                ax.set(xlabel="학습 파라미터 수" if row==0 else "학습 시간 합계 / 초",ylabel="accuracy ↑" if col==0 else "lRMSE ↓",title=SCOPE_LABELS[scope],xscale="log");ax.grid(alpha=.15)
            else:_blank(ax)
    legend={}
    for ax in axes.flat:
        handles,labels=ax.get_legend_handles_labels()
        for handle,label in zip(handles,labels):legend.setdefault(label,handle)
    if legend:fig.legend(list(legend.values()),list(legend),loc="outside lower center",ncol=5,fontsize=8,frameon=False)
    _save(fig,out/"resources.png")


def _csv(path,rows):
    if not rows: Path(path).write_text("",encoding="utf-8-sig");return
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(clean(v),ensure_ascii=False) if isinstance(v,(dict,list,tuple,np.ndarray)) else clean(v) for k,v in row.items()})


def _format(mean,sd=None):
    if mean is None:return "—"
    return f"{mean:.4f}"+(f" ± {sd:.4f}" if sd is not None else "")


def _html_table(headers,rows):
    return '<div class="table"><table><thead><tr>'+''.join(f'<th>{html.escape(str(h))}</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{html.escape(str(v))}</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def report(run, out=None, *, project=None, models=MODELS, seeds=SEEDS, bootstrap=5000):
    project=Path(project or Path(__file__).parent).resolve();run=Path(run).resolve();out=Path(out or run/"report").resolve();out.mkdir(parents=True,exist_ok=True)
    _font();records,missing,source,warnings=load_cases(run,project,models,seeds)
    rows,gathered,sensitivity=gather_results(records,source,models,seeds);summaries=summarize(rows,seeds)
    intervals=paired_intervals(gathered,source,models,seeds,bootstrap)
    expected=len(models)*len(seeds)*sum(len(folds) for folds in FOLDS.values())
    coverage={"expected_cases":expected,"completed_cases":len(records),"missing_cases":missing,
              "models":list(models),"seeds":list(seeds),"folds":FOLDS,"all_complete":not missing,
              "case_count_unit":"completed evaluations with predictions.npz and metrics.json; fitting progress is reported separately",
              "official_2026_scored_only_after_completed_prediction_file":True,
              "features_X_loaded":False}
    # Only complete scopes with all requested seeds participate in auxiliary
    # contest rank tables; never rank a partially completed model against full.
    ranks={}
    for scope in ["algae_backtest_yearly","algae_backtest_pooled","algae_2026"]:
        eligible=[r for r in summaries if r["scope"]==scope and r["scope_complete"] and r["all_planned_seeds_complete"]]
        table=[{"model":r["model"],**{k:r.get(k+"_mean") for k in ["lRMSE","lMAE","NSE","R2"]}} for r in eligible]
        valid=[r for r in table if all(r[k] is not None for k in ["lRMSE","lMAE","NSE","R2"])]
        ranks[scope]=contest_rank(valid).to_dict("records") if len(valid)>=2 else []
    for name,value in [("coverage.json",coverage),("per_seed_metrics.json",rows),("summary.json",summaries),
                       ("paired_intervals.json",intervals),("sensitivity.json",sensitivity),("contest_rank.json",ranks)]:write_json(out/name,value)
    _csv(out/"summary.csv",summaries);_csv(out/"per_seed_metrics.csv",rows)
    paired_rows=[{"scope":r.get("scope"),"fitted_seed":r.get("fitted_seed"),"metric":r.get("metric"),"sampling_unit":r.get("sampling_unit"),**p} for r in intervals for p in r.get("pairs",[])]
    _csv(out/"paired_intervals.csv",paired_rows)
    plot_fishing(summaries,gathered,source,out);plot_algae(summaries,gathered,source,out);plot_learning_resources(records,summaries,out)
    figure=lambda name,alt:f'<figure><a href="{name}" title="원본 크기 그림 열기"><img src="{name}" alt="{html.escape(alt)}" loading="lazy"></a></figure>'
    summary_rows=[]
    for r in summaries:
        if r["scope"]=="fishing_oof": values=[_format(r.get(k+"_mean"),r.get(k+"_seed_sd")) for k in ["acc","mock_score","macro_f1"]]
        else:values=[_format(r.get(k+"_mean"),r.get(k+"_seed_sd")) for k in ALGAE_KEYS]
        summary_rows.append([SCOPE_LABELS[r["scope"]],LABELS[r["model"]],str(r["seed_values"]),"완료" if r["scope_complete"] else "부분",*values])
    fish_rows=[];algae_rows=[]
    for r in summaries:
        if r["scope"]=="fishing_oof":fish_rows.append([LABELS[r["model"]],str(r["seed_values"]),"완료" if r["scope_complete"] else "부분",_format(r.get("acc_mean"),r.get("acc_seed_sd")),_format(r.get("mock_score_mean"),r.get("mock_score_seed_sd")),_format(r.get("mock_se_mean")),_format(r.get("mock_covered_testA_weight_mean")),_format(r.get("macro_f1_mean"),r.get("macro_f1_seed_sd")),str([round(v,4) for v in r.get("class_f1_seed_mean",[])])])
        else:algae_rows.append([SCOPE_LABELS[r["scope"]],LABELS[r["model"]],str(r["seed_values"]),"완료" if r["scope_complete"] else "부분",*[_format(r.get(k+"_mean"),r.get(k+"_seed_sd")) for k in ALGAE_KEYS]])
    ci_rows=[[SCOPE_LABELS.get(r["scope"],r["scope"]),r["fitted_seed"],f"{LABELS.get(r['model_a'],r['model_a'])} → {LABELS.get(r['model_b'],r['model_b'])}",_format(r["difference_b_minus_a"]),f"[{_format(r['ci_low'])}, {_format(r['ci_high'])}]",r["n_clusters"]] for r in paired_rows]
    relative=lambda path:Path(os.path.relpath(path,out)).as_posix()
    links=[('summary.csv','요약 CSV'),('per_seed_metrics.json','seed별 전체 지표'),('paired_intervals.json','쌍체 부트스트랩 JSON'),('sensitivity.json','원단위 오차 민감도'),('coverage.json','완료/누락 목록'),('contest_rank.json','보조 대회식 순위'),('source_provenance.json','원자료 버전·실행 해시')]
    for filename,label in [("METRICS_SOURCE.md","제공 지표 정의서"),("PROTOCOL.md","실험 프로토콜"),("protocol.json","동결 프로토콜 JSON"),("README.md","실행 안내")]:
        path=project/filename
        if path.exists():links.append((relative(path),label))
    run_protocol=read_json(run/"protocol.json",{})
    if run_protocol:links.append((relative(run/"protocol.json"),"실행 프로토콜 JSON"))
    notice=f"예정 평가 {expected}개 중 {len(records)}개 완료. 미완료 모델·fold·seed의 점수는 생성하지 않았습니다. 학습 진행 상태는 별도의 진행 화면을 확인하세요." if missing else f"예정 {expected}개 평가가 모두 완료됐습니다."
    mock_metadata=source.get("fishing",{}).get("metadata",{}).get("mock_reference",{})
    local_counts=mock_metadata.get("local_1027_counts_independently_checked")
    version_note="로컬1027 분포의 독립 확인 정보는 아직 보고서 입력에 없습니다."
    if local_counts is not None:
        same=np.array_equal(np.asarray(local_counts),TESTA_COUNTS)
        version_note="로컬1027 분포와 문서 가중치의 일치를 확인했습니다." if same else "독립 확인한 로컬1027 분포는 문서1103_v2 가중치와 다릅니다. 로컬 Test-A의 학습 ID 중복 때문에 해당 제출셋을 신규 선박 정답 평가로 사용하지 않습니다."
    provenance={"datasets":{task:{key:d["metadata"].get(key) for key in ["dataset_sha256","source_version","mock_reference","testB","availability_assumption","baseline"] if key in d["metadata"]} for task,d in source.items()},
                "document_mock_weights":TESTA_COUNTS.tolist(),"case_manifest_hashes":[{"task":r["task"],"fold":r["fold"],"model":r["model"],"seed":r["seed"],"hashes":_hash_fields(r["manifest"]),"fold_hashes":_hash_fields(r["fold_manifest"])} for r in records]}
    write_json(out/"source_provenance.json",provenance)
    css='body{font:16px/1.75 "Malgun Gothic",system-ui,sans-serif;background:#f3f6f1;color:#183c34;margin:0}main{max-width:1240px;margin:auto;padding:30px 24px}h1{font-size:30px;line-height:1.4}h2{font-size:23px;margin-top:36px}figure{margin:20px 0}img{display:block;width:100%;height:auto;background:white}.notice{border-left:4px solid #b57945;background:#f1e7d9;padding:14px 18px}.table{overflow:auto}table{width:100%;border-collapse:collapse;background:white;font-size:12px}td,th{padding:9px;border:1px solid #cbd7ce;text-align:left;vertical-align:top}th{background:#28594e;color:white}pre{font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere}a{color:#197667}details{margin:16px 0;padding:10px;border-bottom:1px solid #d1dbd2}@media(max-width:600px){main{padding:22px 14px}h1{font-size:25px}h2{font-size:21px}}'
    body=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>METRICS 기반 독립 벤치마크</title><style>{css}</style><main>
<h1>METRICS 기반 초파리 커넥톰 24시간 예산 벤치마크</h1><p>분할별 학습 표본은 최대 800개입니다. 어선은 선박당 하루를 뽑은 뒤 조업형태별로, 남조류는 관측소·연도별로 표집합니다. 신경망은 1,000회 업데이트하며 선택한 표본을 모두 본 시점 이후의 검증 손실로 가중치를 고릅니다. 각 분할의 시험 표본을 모두 평가합니다.</p><p>어선 조업형태와 유해남조류 예측은 별도의 학습·검증·시험 구간과 가중치를 사용합니다. 과제 원점수를 합산하지 않습니다.</p>
<p class="notice">{html.escape(notice)}</p>
<p>‘부분’ 점수는 완료된 fold에 따라 시험 표본이 다를 수 있어 모델 우열 판단에 사용하지 않습니다. 표의 ‘구간 완료’는 표시된 seed의 모든 fold가 평가됐다는 뜻입니다. 계획한 모든 seed의 완료 여부는 목록을 확인하세요. 보조 순위는 전체 계획 seed가 완료된 scope만, 쌍체 구간은 같은 seed의 동일한 전체 시험 표본만 사용합니다.</p>
<p>막대의 ±는 완료된 학습 seed 간 표본 표준편차(ddof=1)입니다. 시험 표본을 다시 뽑은 90% 쌍체 구간은 아래에 별도로 보고하며, 학습 seed 변동과 합치지 않습니다. 하나의 seed만 완료되면 표준편차를 만들지 않습니다.</p>
<h2>어선 Test A 조건의 선박 교차검증</h2><p>공식 Test A·B 정답은 보유하지 않습니다. 2026년 1~6월의 선박 단위 5-fold OOF를 평가합니다. 선박-일 확률의 <b>로그 평균</b>을 선박별로 합쳐 정확도(=micro-F1)를 주 지표로 냅니다. macro-F1과 업종별 F1은 보조 지표입니다. 모든 시험 선박-일에 대한 예측이 있어야 해당 fold를 완료로 인정합니다.</p>
<p class="notice">모의채점 가중치는 제공 문서의 수정1103_v2 Test-A 100척 분포입니다. {html.escape(version_note)} 모의채점은 공식 제출 점수가 아니며, 빈 기록 구간의 가중치와 커버리지를 함께 표시합니다.</p>
{figure('fishing_comparison.png','선박 정확도 모의채점과 macro-F1')}
{_html_table(['모델','완료 seed','구간','정확도=micro-F1','모의채점','모의채점 SE 평균','Test-A 가중치 커버리지','macro-F1','업종별 F1 평균'],fish_rows)}
{figure('fishing_confusion.png','선박별 로그 확률 평균 혼동행렬')}
<h2>녹조 연도 백테스트와 2026 평가</h2><p>2019~2025 백테스트는 연평균과 합산을 구분합니다. 2026은 제공 split의 train2310/valid256/test124를 그대로 쓰고 검증256건을 최종 학습에 포함하지 않습니다. 2026 지표와 기준일 유지값도 실제 완료된 공식 평가 예측 파일이 있을 때만 계산합니다.</p>
<p>lRMSE·lMAE는 로그 공간, NSE·R²는 원 단위입니다. R²는 양의 피어슨 상관의 제곱이며 NSE와 다릅니다. F1은10,000 cells/mL <b>초과</b>의 보조 지표입니다. 원 단위 지표는 극단적인 몇 관측에 민감하므로 아래 JSON에 공통 persistence 오차 상위5건 제외와 모델별 상위5건 제외 민감도를 분리했습니다. 모델별 제외는 서로 다른 표본이므로 순위 근거로 쓰지 않습니다.</p>
{figure('algae_comparison.png','녹조 연평균 합산 공식 평가의 다섯 지표')}
{_html_table(['구간','모델','완료 seed','상태',*ALGAE_KEYS],algae_rows)}
{figure('algae_year_station.png','연도별 지점별 예측 오차')}{figure('algae_predictions.png','이미 완료된 예측의 실측과 예측 곡선')}
<h2>이웃 모델의 쌍체 차이와90% 구간</h2><p>차이는 오른쪽 모델−왼쪽 모델입니다. 어선 정확도는 양수가 좋고, 녹조 lRMSE는 음수가 좋습니다. 어선은 선박, 녹조 백테스트는 연도,2026은 기준일14일 블록(같은 날짜의 모든 지점 포함)을 함께 다시 뽑습니다. 구간은 각 학습 seed의 고정 모델에 조건부입니다.7개 연도는 독립 재추출 단위가7개뿐이므로 불확실성 추정이 제한됩니다. 이웃 모델 양쪽의 해당 scope가 완료된 경우에만 계산합니다.</p>
{_html_table(['구간','학습 seed','차이 B−A','점차이','90% 구간','재추출 단위 수'],ci_rows)}
<h2>학습·자원</h2>{figure('learning.png','대표 fold의 검증 손실')}{figure('resources.png','학습 파라미터 및 학습 시간 대비 주 성능')}
<p>학습 시간은 optimizer 구간의 합계이며 검증·최종 평가·그래프 구성을 제외합니다. 자원 점은 완료 fold의 이 시간을 합산하고 seed별 값을 평균한 것입니다. CSV에는 검증 시간과 최종 평가의 현재 실행 시도 시간도 별도로 남깁니다. 최종 평가 시간은 중단 후 재개 이전의 시간을 포함한 전체 벽시계 시간이 아닐 수 있습니다. epoch은 고정 업데이트 뒤의 검증 round를 뜻하며 전체 학습 데이터 반복 횟수와 다릅니다. 실제 노출은 fit의full_dataset_passes·examples_seen을 확인하세요.</p><p>학습 파라미터 수만으로 고정 커넥톰의 뉴런·연결·상태·계산량을 비교할 수는 없습니다. CatBoost의 트리 크기는 신경망 P와 직접 대응하지 않습니다. 단계별 원본 로그와manifest는 각 run 폴더에 있습니다.</p>
<h2>평가하지 않은 부분과 해석</h2><p>Test B는 시간대별 이상도/사고시각 모델과 검증된 약한 매칭 자료가 없으므로 평가하지 않았습니다. 점수를0으로 만들거나 공식 Test-B 성능으로 표시하지 않습니다. hard/linear 시간 F1·기대F1 계산 함수는 구현돼 있으며 공식 미공개 감점 함수와 구별합니다. Test A와B를 합친 추정 종합점수도 만들지 않습니다.</p>
<p>지표 정의서의 참고 수치는 원 자료·분할·버전·입력·학습 조건이 다른 외부 비교값입니다. 이 보고서의 실제 재학습 결과로 복사하지 않습니다. 모델 선택은 검증 손실만 사용해야 하며,2026 평가 결과를 보고 설정을 바꾸면 새로운 확증 평가가 필요합니다.</p>
<details><summary>대회식 보조 순위</summary><pre>{html.escape(json.dumps(clean(ranks),ensure_ascii=False,indent=2))}</pre></details>
<details><summary>완료·누락 상태</summary><pre>{html.escape(json.dumps(clean(coverage),ensure_ascii=False,indent=2))}</pre></details>
<details><summary>모델별 seed 전체 지표</summary><pre>{html.escape(json.dumps(clean(rows),ensure_ascii=False,indent=2))}</pre></details>
<p>{' · '.join(f'<a href="{html.escape(url)}">{html.escape(label)}</a>' for url,label in links)}</p>
</main></html>'''
    (out/"index.html").write_text(body,encoding="utf-8")
    write_json(out/"report_audit.json",{"completed_cases":len(records),"expected_cases":expected,"full_scope_seed_rows":sum(r["complete"] for r in rows),
                                       "prediction_fold_indices_checked":True,"duplicate_global_OOF_rows_rejected":True,
                                       "vessel_label_fold_conflicts_rejected":True,"X_never_accessed":True,
                                       "worker_manifest_declared_hashes_checked_when_present":True,
                                       "cases_with_fold_manifests":sum(bool(r["fold_manifest"]) for r in records),
                                       "shared_fold_selection_scaler_checked_when_present":True,
                                       "testB_evaluated":False,"official2026_has_prediction_files":any(r["fold"]=="official_2026" for r in records),
                                       "seed_sd_and_paired_bootstrap_separate":True,"warnings":warnings})
    print(f"REPORT {len(records)}/{expected} cases: {out/'index.html'}",flush=True)
    return {"coverage":coverage,"summaries":summaries,"intervals":intervals,"records":records}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',default='runs/reproduction');p.add_argument('--out');p.add_argument('--project')
    p.add_argument('--bootstrap-repeats','--n-boot',type=int,default=5000);p.add_argument('--models',nargs='+',default=list(MODELS));p.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));a=p.parse_args()
    if a.bootstrap_repeats not in [0] and a.bootstrap_repeats<2:p.error('bootstrap repeats must be zero or >=2')
    if any(m not in MODELS for m in a.models):p.error('Unknown model name')
    report(a.run,a.out,project=a.project,models=tuple(a.models),seeds=tuple(a.seeds),bootstrap=a.bootstrap_repeats)


if __name__=='__main__':main()
