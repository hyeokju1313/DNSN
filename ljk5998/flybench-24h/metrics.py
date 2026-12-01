"""Shared benchmark metrics following METRICS.md (2026-11-09), section 6.

Additional explicit numerical policies: predictions in log10(cells+1) are
clipped below at zero; targets must be nonnegative. Empty/non-finite data are
errors. NSE on a constant target is undefined and returned as None, rather
than silently assigning a favourable score. Constant/negative correlation R2
is zero. No high prediction clipping is used to improve raw-unit scores.

Bootstrap intervals condition on already fitted models. They measure paired
test-sample uncertainty, not variation caused by training seeds or selection.
No function in this module selects hyperparameters or training checkpoints.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from itertools import combinations
import math
import numpy as np
import pandas as pd

ALGAE_KEYS = ("lRMSE", "lMAE", "NSE", "R2", "F1")
ROW_BINS = np.array([0, 1, 2, 5, 10, 20, 40, 80, 160, 320, 640, 10**9])
TESTA_COUNTS = np.array([17, 10, 9, 6, 4, 7, 15, 8, 5, 11, 8])


def _vector(value, name, *, finite=True, nonempty=True):
    a = np.asarray(value)
    if a.ndim != 1 or (nonempty and len(a) == 0):
        raise ValueError(f"{name} must be a nonempty one-dimensional array")
    if finite:
        try:
            a = a.astype(np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be numeric") from exc
        if not np.isfinite(a).all():
            raise ValueError(f"{name} must be finite")
    return a


def _same_length(**arrays):
    if len({len(a) for a in arrays.values()}) > 1:
        raise ValueError("Array lengths differ: " + ", ".join(arrays))


def _labels(value, name, k):
    a = _vector(value, name)
    if not np.equal(a, np.floor(a)).all() or np.any((a < 0) | (a >= k)):
        raise ValueError(f"{name} must contain integer classes 0..{k-1}")
    return a.astype(np.int64)


def _identity(value, name):
    a = _vector(value, name, finite=False)
    if pd.isna(a).any():
        raise ValueError(f"{name} cannot contain missing identifiers")
    return a


def _raw_from_log(values):
    with np.errstate(over="ignore", invalid="ignore"):
        raw = np.power(10.0, values) - 1.0
    if not np.isfinite(raw).all():
        raise ValueError("Log prediction exceeds the float64 raw-unit range; no upper clipping is applied")
    return raw


def algae_to_pred(baseline_log, delta_log, bias_log=0.0):
    """Predict an absolute nonnegative log count from the learned log change.

    The caller must determine bias_log from validation residuals only, and use
    the same predeclared correction rule for all comparable neural models.
    """
    base = _vector(baseline_log, "baseline_log")
    delta = _vector(delta_log, "delta_log")
    _same_length(base=base, delta=delta)
    if not np.isfinite(bias_log):
        raise ValueError("bias_log must be finite")
    return np.maximum(base + delta + float(bias_log), 0.0)


def algae_metrics(y_log, p_log, thr=10_000):
    """lRMSE/lMAE in log space; NSE/positive Pearson R2 in raw units.

    F1 uses strict cells/mL > thr, equivalently log > log10(thr+1). Comparing
    the logarithms avoids falsely crossing an exact boundary on inversion.
    Undefined NSE is None and nse_status explains why. R2 remains zero when
    either raw vector is constant. Overflow of NSE is explicitly undefined.
    """
    y = _vector(y_log, "y_log")
    original_p = _vector(p_log, "p_log")
    _same_length(y=y, p=original_p)
    if np.any(y < 0) or not np.isfinite(thr) or thr < 0:
        raise ValueError("Targets and threshold must be nonnegative")
    p = np.maximum(original_p, 0.0)
    t, raw_p = _raw_from_log(y), _raw_from_log(p)
    error = y - p
    # Scaled raw vectors avoid overflow when computing Pearson correlation.
    scale_t = max(float(np.max(np.abs(t))), 1.0)
    scale_p = max(float(np.max(np.abs(raw_p))), 1.0)
    centered_t = t / scale_t - np.mean(t / scale_t)
    centered_p = raw_p / scale_p - np.mean(raw_p / scale_p)
    sst_scaled = float(np.dot(centered_t, centered_t))
    ssp_scaled = float(np.dot(centered_p, centered_p))
    nse_status = "defined"
    if sst_scaled == 0:
        nse, nse_status = None, "constant_target"
    else:
        error_scale = max(scale_t, scale_p)
        raw_error_scaled = t / error_scale - raw_p / error_scale
        sse_scaled = float(np.dot(raw_error_scaled, raw_error_scaled))
        if sse_scaled == 0:
            nse = 1.0
        else:
            log_ratio = math.log(sse_scaled / sst_scaled) + 2 * math.log(error_scale / scale_t)
            if log_ratio > math.log(np.finfo(np.float64).max):
                nse, nse_status = None, "raw_sse_ratio_overflow"
            else:
                nse = float(1 - math.exp(log_ratio))
    if sst_scaled > 0 and ssp_scaled > 0:
        r = float(np.dot(centered_t, centered_p) / math.sqrt(sst_scaled * ssp_scaled))
        r = float(np.clip(r, -1.0, 1.0))
    else:
        r = 0.0
    positive_y, positive_p = y > np.log10(thr + 1), p > np.log10(thr + 1)
    denom = int(positive_y.sum() + positive_p.sum())
    return {"n": len(y), "lRMSE": float(np.sqrt(np.mean(error**2))),
            "lMAE": float(np.mean(np.abs(error))), "NSE": nse,
            "R2": float(max(r, 0.0)**2),
            "F1": float(2 * np.sum(positive_y & positive_p) / denom) if denom else 0.0,
            "nse_status": nse_status, "raw_correlation": r,
            "negative_predictions_clipped": int(np.sum(original_p < 0))}


def algae_report(y_log, p_log, year):
    """Return (pooled metrics, equal-year metric means), as in METRICS.md.

    An undefined annual NSE makes the annual NSE mean None. Undefined years
    are never silently dropped to produce a more favourable annual mean.
    """
    y, p = _vector(y_log, "y_log"), _vector(p_log, "p_log")
    years = _identity(year, "year")
    _same_length(y=y, p=p, years=years)
    pooled = algae_metrics(y, p)
    per_year = {str(k): algae_metrics(y[years == k], p[years == k]) for k in np.unique(years)}
    yearly = {k: float(np.mean([m[k] for m in per_year.values()]))
              if all(m[k] is not None for m in per_year.values()) else None for k in ALGAE_KEYS}
    yearly["n_years"] = len(per_year)
    yearly["per_year"] = per_year
    return pooled, yearly


def contest_rank(table):
    """Minimum tied ranks; average four ranks; source-specified tiebreaks."""
    frame = pd.DataFrame(table).copy()
    keys = ["lRMSE", "lMAE", "NSE", "R2"]
    if not set(keys).issubset(frame):
        raise ValueError("Ranking needs lRMSE, lMAE, NSE and R2")
    if not np.isfinite(frame[keys].to_numpy(dtype=float)).all():
        raise ValueError("Do not rank undefined/nonfinite metrics")
    ranks = pd.DataFrame({k: frame[k].rank(method="min", ascending=k in ["lRMSE", "lMAE"])
                          for k in keys}, index=frame.index)
    out = frame.assign(rank_mean=ranks.mean(axis=1))
    return out.sort_values(["rank_mean", "lRMSE", "NSE", "lMAE", "R2"],
                           ascending=[True, True, False, True, False], kind="stable")


def cls_metrics(y, pred, k=4):
    """One class per observation: micro-F1 is exactly accuracy."""
    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be positive")
    y, pred = _labels(y, "y", k), _labels(pred, "pred", k)
    _same_length(y=y, pred=pred)
    cm = np.bincount(y*k + pred, minlength=k*k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    denom = 2*tp + fp + fn
    f1 = np.divide(2*tp, denom, out=np.zeros(k), where=denom > 0)
    recall = np.divide(tp, cm.sum(1), out=np.zeros(k), where=cm.sum(1) > 0)
    accuracy = float(np.mean(y == pred))
    return {"n": len(y), "micro_f1": accuracy, "acc": accuracy, "accuracy": accuracy,
            "macro_f1": float(f1.mean()), "f1_by_class": f1.tolist(),
            "recall_by_class": recall.tolist(), "balanced_accuracy": float(recall.mean()),
            "confusion_matrix": cm.tolist()}


def aggregate_vessels(prob, vessel, *, y=None, n_rec=None, day_id=None, fold=None, eps=1e-9):
    """Average daily LOG probabilities, with one output per vessel.

    n_rec counts hourly records actually used for each daily prediction, not
    unobserved records or padded hours. Repeated vessels across distinct days
    are intended; duplicate day_id within a vessel is rejected if supplied.
    A vessel must have one truth label and, for OOF data, one held-out fold.
    """
    prob = np.asarray(prob, dtype=np.float64)
    vessel = _identity(vessel, "vessel")
    if prob.ndim != 2 or len(prob) == 0 or prob.shape[1] != 4 or len(prob) != len(vessel):
        raise ValueError("prob must be [N,4] with one vessel ID per row")
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError("Invalid class probabilities")
    if not np.allclose(prob.sum(1), 1.0, rtol=0, atol=1e-5):
        raise ValueError("Each probability row must sum to one")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive")
    ids, inv = np.unique(vessel, return_inverse=True)
    days = np.bincount(inv, minlength=len(ids))
    mean_logp = np.zeros((len(ids), 4))
    np.add.at(mean_logp, inv, np.log(prob + eps))
    mean_logp /= days[:, None]
    stable = mean_logp - mean_logp.max(1, keepdims=True)
    normalized = np.exp(stable); normalized /= normalized.sum(1, keepdims=True)
    result = {"ids": ids, "prediction": mean_logp.argmax(1), "mean_log_probability": mean_logp,
              "probability": normalized, "n_days": days}
    if day_id is not None:
        day_id = _identity(day_id, "day_id"); _same_length(vessel=vessel, day=day_id)
        if pd.MultiIndex.from_arrays([vessel, day_id]).duplicated().any():
            raise ValueError("A vessel-day prediction is duplicated")
    for name, values in [("y", y), ("fold", fold)]:
        if values is not None:
            arr = _labels(values, "y", 4) if name == "y" else _identity(values, "fold")
            _same_length(vessel=vessel, **{name: arr})
            grouped = []
            for j in range(len(ids)):
                choices = np.unique(arr[inv == j])
                if len(choices) != 1:
                    raise ValueError(f"A vessel has conflicting {name} values")
                grouped.append(choices[0])
            result[name] = np.asarray(grouped)
    if n_rec is not None:
        rec = _vector(n_rec, "n_rec"); _same_length(vessel=vessel, n_rec=rec)
        if np.any(rec < 1) or not np.equal(rec, np.floor(rec)).all():
            raise ValueError("n_rec must count positive integer hourly records")
        result["n_rec"] = np.bincount(inv, weights=rec, minlength=len(ids)).astype(np.int64)
    return result


def vessel_level(prob, vessel, eps=1e-9):
    """Section-6-compatible (vessel IDs, log-probability-mean predictions)."""
    result = aggregate_vessels(prob, vessel, eps=eps)
    return result["ids"], result["prediction"]


def mock_report(correct, n_rec, counts=TESTA_COUNTS):
    """Test-A record-distribution weighting, renormalized over covered bins.

    The final bin is unbounded (>640), rather than treating 10**9 as a true
    maximum. Coverage is the original Test-A weight retained after missing
    bins, so a capped-day experiment cannot conceal absent high-record bins.
    """
    correct, rec = _vector(correct, "correct"), _vector(n_rec, "n_rec")
    _same_length(correct=correct, rec=rec)
    if np.any((correct != 0) & (correct != 1)):
        raise ValueError("correct must contain booleans/0/1")
    if np.any(rec < 1) or not np.equal(rec, np.floor(rec)).all():
        raise ValueError("n_rec must contain positive integer record counts")
    count = _vector(counts, "counts")
    if len(count) != 11 or np.any(count < 0) or count.sum() <= 0:
        raise ValueError("counts needs eleven nonnegative bin weights")
    w = count / count.sum()
    bucket = np.digitize(rec, ROW_BINS[1:-1], right=True)
    n_b = np.bincount(bucket, minlength=11)
    successes = np.bincount(bucket, weights=correct, minlength=11)
    covered = n_b > 0
    coverage = float(w[covered].sum())
    if coverage <= 0:
        raise ValueError("No evaluated vessel falls in a positive-weight bin")
    accuracy = np.divide(successes, n_b, out=np.zeros(11), where=covered)
    score = float(np.sum(w[covered]*accuracy[covered]) / coverage)
    se = float(np.sqrt(np.sum(w[covered]**2*accuracy[covered]*(1-accuracy[covered])/n_b[covered])) / coverage)
    details = [{"bin": j, "records_gt": int(ROW_BINS[j]),
                "records_le": int(ROW_BINS[j+1]) if j < 10 else None,
                "testa_count": float(count[j]), "testa_weight": float(w[j]),
                "n_vessels": int(n_b[j]), "accuracy": float(accuracy[j]) if covered[j] else None}
               for j in range(11)]
    return {"score": score, "se": se, "empty_bins": int((~covered).sum()),
            "covered_testA_weight": coverage, "missing_testA_weight": 1-coverage,
            "n_vessels": len(rec), "bins": details}


def mock_score(correct, n_rec, counts=TESTA_COUNTS):
    result = mock_report(correct, n_rec, counts)
    return result["score"], result["se"], result["empty_bins"]


def vessel_report(y, prob, vessel, *, n_rec=None, day_id=None, fold=None):
    result = aggregate_vessels(prob, vessel, y=y, n_rec=n_rec, day_id=day_id, fold=fold)
    metrics = cls_metrics(result["y"], result["prediction"])
    metrics["vessel_day"] = cls_metrics(y, np.asarray(prob).argmax(1))
    metrics["aggregation"] = "mean daily log(probability + 1e-9), then argmax"
    metrics["mock"] = mock_report(result["y"] == result["prediction"], result["n_rec"]) if n_rec is not None else None
    metrics["predicted_class_counts"] = np.bincount(result["prediction"], minlength=4).tolist()
    return metrics


def _cluster_indices(cluster):
    cluster = _identity(cluster, "cluster")
    unique, inv = np.unique(cluster, return_inverse=True)
    return [np.flatnonzero(inv == i) for i in range(len(unique))]


def paired_index_bootstrap(score_functions: Mapping[str, Callable], cluster, *, n=5000,
                           confidence=0.90, seed=0, unit="cluster"):
    """Evaluate every model on exactly the SAME cluster draws.

    Callbacks accept sampled row indices. They may calculate a scalar score
    or return None for an undefined statistic. A CI is not emitted if more
    than 5% of replicates are undefined. Pairwise differences are always B-A.
    """
    if len(score_functions) < 2 or not isinstance(n, int) or n < 2 or not 0 < confidence < 1:
        raise ValueError("Need two models, n>=2, and 0<confidence<1")
    groups = _cluster_indices(cluster); count = sum(len(g) for g in groups)
    names = list(score_functions)
    all_indices = np.arange(count)
    def numeric(value):
        return float(value) if value is not None and np.isfinite(value) else np.nan
    points = np.array([numeric(score_functions[name](all_indices)) for name in names])
    values = np.empty((n, len(names)), dtype=float)
    rng = np.random.default_rng(seed)
    for b in range(n):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        values[b] = [numeric(score_functions[name](idx)) for name in names]
    pairs = []
    alpha = (1-confidence)/2
    for i, j in combinations(range(len(names)), 2):
        diff = values[:, j] - values[:, i]; keep = np.isfinite(diff)
        point = points[j]-points[i]
        enough = keep.sum() >= math.ceil(0.95*n) and len(groups) >= 2
        interval = np.quantile(diff[keep], [alpha, 1-alpha]).tolist() if enough and np.isfinite(point) else [None, None]
        pairs.append({"model_a": names[i], "model_b": names[j],
                      "difference_b_minus_a": float(point) if np.isfinite(point) else None,
                      "ci_low": interval[0], "ci_high": interval[1],
                      "valid_replicates": int(keep.sum()), "undefined_replicates": int((~keep).sum()),
                      "status": "defined" if interval[0] is not None else "undefined_or_insufficient_valid_replicates"})
    warnings = []
    if len(groups) < 2:
        warnings.append("Fewer than two independent clusters: no inferential interval is emitted")
    elif len(groups) < 10:
        warnings.append("Few independent clusters: interval estimates are unstable (seven backtest years are only seven units)")
    return {"pairs": pairs, "confidence": confidence, "n_bootstrap": n, "n_clusters": len(groups),
            "sampling_unit": unit, "seed": seed, "difference_direction": "model_b - model_a",
            "same_draws_for_all_models": True,
            "bootstrap_warnings": warnings,
            "uncertainty_scope": "paired test-sample uncertainty conditional on fitted models; training-seed variation is separate"}


def paired_bootstrap_models(y, predictions: Mapping[str, np.ndarray], cluster, score_fn, **kwargs):
    y = _vector(y, "y")
    cluster = _identity(cluster, "cluster"); _same_length(y=y, cluster=cluster)
    pred = {name: np.asarray(value) for name, value in predictions.items()}
    if any(len(p) != len(y) or not np.isfinite(p).all() for p in pred.values()):
        raise ValueError("All model predictions must be finite and paired on the same rows")
    callbacks = {name: (lambda idx, p=p: score_fn(y[idx], p[idx])) for name, p in pred.items()}
    return paired_index_bootstrap(callbacks, cluster, **kwargs)


def algae_year_boot_diff(y_log, p_a, p_b, year, metric="lRMSE", *, aggregation="yearly_mean", n=5000, seed=0, confidence=0.90):
    """Resample entire years, for annual-mean OR pooled estimands explicitly.

    For the annual mean, resample precomputed annual metric values: repeated
    years retain their multiplicity. Regrouping duplicate sampled years and
    then averaging unique labels would incorrectly erase that multiplicity.
    """
    y, pa, pb = _vector(y_log, "y"), _vector(p_a, "p_a"), _vector(p_b, "p_b")
    years = _identity(year, "year"); _same_length(y=y, pa=pa, pb=pb, year=years)
    if metric not in ALGAE_KEYS:
        raise ValueError("Unknown algae metric")
    if aggregation == "pooled":
        result = paired_bootstrap_models(y, {"a": pa, "b": pb}, years,
                                        lambda yt, pt: algae_metrics(yt, pt)[metric],
                                        n=n, seed=seed, confidence=confidence, unit="year")
    elif aggregation == "yearly_mean":
        unique = np.unique(years)
        annual_a = np.array([algae_metrics(y[years == k], pa[years == k])[metric] for k in unique], dtype=float)
        annual_b = np.array([algae_metrics(y[years == k], pb[years == k])[metric] for k in unique], dtype=float)
        callbacks = {"a": lambda idx: np.mean(annual_a[idx]), "b": lambda idx: np.mean(annual_b[idx])}
        result = paired_index_bootstrap(callbacks, unique, n=n, seed=seed, confidence=confidence, unit="year")
    else:
        raise ValueError("aggregation must be yearly_mean or pooled")
    return {**result["pairs"][0], **{k: v for k, v in result.items() if k != "pairs"},
            "metric": metric, "aggregation": aggregation}


def algae_block_boot_diff(base_date, y_log, p_a, p_b, metric="lRMSE", *, block=14, n=5000, seed=0, confidence=0.90):
    """Calendar blocks as section 6: bucket = dayofyear // block.

    This intentionally retains METRICS.md's exact boundary convention: day
    14 starts block 1 when block=14. All stations on a date share the block.
    Tuple-like string keys avoid year collisions for custom short blocks.
    """
    if not isinstance(block, int) or block < 1 or metric not in ALGAE_KEYS:
        raise ValueError("Invalid block length or metric")
    dates = pd.to_datetime(pd.Series(base_date), errors="raise")
    if dates.isna().any():
        raise ValueError("base_date contains missing dates")
    cluster = (dates.dt.year.astype(str) + ":" + (dates.dt.dayofyear // block).astype(str)).to_numpy()
    result = paired_bootstrap_models(y_log, {"a": p_a, "b": p_b}, cluster,
                                    lambda yt, pt: algae_metrics(yt, pt)[metric],
                                    n=n, seed=seed, confidence=confidence, unit=f"calendar_{block}day_block_all_stations")
    return {**result["pairs"][0], **{k: v for k, v in result.items() if k != "pairs"},
            "metric": metric, "block_days": block, "block_boundary": "dayofyear // block"}


def block_boot_diff(base_date, y_log, p_a, p_b, metric="lRMSE", block=14, n=5000, seed=0):
    """Legacy section-6 return shape: point difference, 90% CI array."""
    r = algae_block_boot_diff(base_date, y_log, p_a, p_b, metric=metric, block=block, n=n, seed=seed)
    return r["difference_b_minus_a"], np.array([r["ci_low"], r["ci_high"]], dtype=float)


def vessel_boot_diff(y, prob_a, prob_b, vessel, *, metric="acc", n_rec=None, day_id=None, n=5000, seed=0, confidence=0.90):
    """Aggregate vessel-days FIRST, then resample paired vessels."""
    a = aggregate_vessels(prob_a, vessel, y=y, n_rec=n_rec, day_id=day_id)
    b = aggregate_vessels(prob_b, vessel, y=y, n_rec=n_rec, day_id=day_id)
    if not np.array_equal(a["ids"], b["ids"]):
        raise ValueError("Model vessel IDs differ")
    if metric == "mock":
        if n_rec is None:
            raise ValueError("Mock bootstrap requires actual used hourly-record counts")
        callbacks = {name: (lambda idx, r=r: mock_report(r["y"][idx] == r["prediction"][idx], r["n_rec"][idx])["score"])
                     for name, r in [("a", a), ("b", b)]}
    else:
        if metric not in ["acc", "accuracy", "micro_f1", "macro_f1", "balanced_accuracy"]:
            raise ValueError("Unknown vessel metric")
        callbacks = {name: (lambda idx, r=r: cls_metrics(r["y"][idx], r["prediction"][idx])[metric])
                     for name, r in [("a", a), ("b", b)]}
    result = paired_index_bootstrap(callbacks, a["ids"], n=n, seed=seed, confidence=confidence, unit="vessel")
    return {**result["pairs"][0], **{k: v for k, v in result.items() if k != "pairs"}, "metric": metric}


def algae_error_sensitivity(y_log, predictions: Mapping[str, np.ndarray], reference_log_predictions, n_remove=5):
    """A posthoc sensitivity table, NEVER the primary score or selection data.

    Exclude one SHARED set: the top n_remove raw-unit absolute errors of a
    predeclared reference (normally persistence). Squared errors have exactly
    the same ranking. Every model is rescored on that same remaining set.
    In addition, model-specific error-topk exclusions are returned as a purely
    descriptive diagnostic requested by the document. Those use DIFFERENT
    rows for each model and must never establish paired differences/ranking.
    Stable ties use row order. Neither analysis replaces the full-data score.
    """
    y, reference = _vector(y_log, "y"), _vector(reference_log_predictions, "reference")
    _same_length(y=y, reference=reference)
    if not isinstance(n_remove, int) or n_remove < 0 or len(y)-n_remove < 2:
        raise ValueError("Sensitivity must retain at least two observations")
    target_raw = _raw_from_log(y)
    reference_raw = _raw_from_log(np.maximum(reference, 0))
    order = np.argsort(-np.abs(target_raw-reference_raw), kind="stable")
    removed = order[:n_remove]; keep = np.ones(len(y), dtype=bool); keep[removed] = False
    primary, sensitivity, model_specific = {}, {}, {}
    for name, value in predictions.items():
        p = _vector(value, name); _same_length(y=y, p=p)
        primary[name] = algae_metrics(y, p)
        sensitivity[name] = algae_metrics(y[keep], p[keep])
        model_raw = _raw_from_log(np.maximum(p, 0))
        model_order = np.argsort(-np.abs(target_raw-model_raw), kind="stable")
        model_removed = model_order[:n_remove]
        model_keep = np.ones(len(y), dtype=bool); model_keep[model_removed] = False
        model_specific[name] = {"metrics": algae_metrics(y[model_keep], p[model_keep]),
                                "excluded_row_indices": model_removed.tolist(),
                                "not_comparable_on_identical_rows": True,
                                "not_for_pairwise_ranking": True}
    return {"primary_all_rows": primary, "shared_reference_error_topk_removed": sensitivity,
            "per_model_error_topk_removed_descriptive_only": model_specific,
            "excluded_row_indices": removed.tolist(), "n_removed": n_remove, "n_retained": int(keep.sum()),
            "selection_rule": "predeclared common reference raw absolute/squared error; stable row-order ties",
            "not_primary_score": True, "not_for_model_selection": True}


def g_hard(d_hours, tol=6.0):
    d = np.asarray(d_hours, dtype=float)
    if not np.isfinite(d).all() or np.any(d < 0) or not np.isfinite(tol) or tol <= 0:
        raise ValueError("Errors must be finite nonnegative hours and tol positive")
    return (d <= tol).astype(float)


def g_lin(d_hours, tol=6.0):
    d = np.asarray(d_hours, dtype=float)
    g_hard(d, tol)
    return np.maximum(0, 1-d/tol)


def testb_f1(true_time, pred_time, g=g_hard):
    """Time-credit F1; naive clocks must use the same timezone convention.

    Aware clocks are normalized to UTC. Empty predictions and non-accident
    truths are NaT. This assumed credit function is not the unpublished
    official within-six-hours penalty function.
    """
    truth = pd.to_datetime(pd.Series(true_time), errors="raise", utc=True)
    pred = pd.to_datetime(pd.Series(pred_time), errors="raise", utc=True)
    _same_length(truth=truth, pred=pred)
    both = truth.notna() & pred.notna()
    hours = (pred[both]-truth[both]).abs().dt.total_seconds().to_numpy()/3600
    credit = np.asarray(g(hours), dtype=float)
    if credit.shape != hours.shape or not np.isfinite(credit).all() or np.any((credit < 0) | (credit > 1)):
        raise ValueError("Time credits must be in [0,1]")
    denom = int(truth.notna().sum()+pred.notna().sum())
    return float(2*credit.sum()/denom) if denom else 0.0


def expected_f1_b(score_acc, credit_acc, score_norm, thr, pi):
    """Use CONDITIONAL mean credit among filled accident boats, per METRICS.

    Scores of weakly matched accident/nonmatched boats do not constitute
    official Test-B ground truth. The caller must retain that distinction.
    """
    acc, credit, norm = (_vector(x, name) for x, name in
                         [(score_acc, "score_acc"), (credit_acc, "credit_acc"), (score_norm, "score_norm")])
    _same_length(acc=acc, credit=credit)
    if np.any((credit < 0) | (credit > 1)) or not 0 <= pi <= 1 or not np.isfinite(thr):
        raise ValueError("Invalid credits, prevalence, or threshold")
    fill = acc >= thr
    p, q = float(fill.mean()), float(np.mean(norm >= thr))
    h = float(credit[fill].mean()) if fill.any() else 0.0
    denom = pi*p+(1-pi)*q+pi
    return float(2*pi*p*h/denom) if denom else 0.0


def binary_auc(y, score):
    """ROC AUC with average ranks for ties; None if either class is absent."""
    y, score = _labels(y, "y", 2), _vector(score, "score")
    _same_length(y=y, score=score)
    positive, negative = int(y.sum()), int((1-y).sum())
    if not positive or not negative:
        return None
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum()-positive*(positive+1)/2)/(positive*negative))


def testb_report(score_acc, true_time_acc, pred_time_acc, score_norm, threshold, priors=(0.1, 0.3, 0.5)):
    """Weak-label Test-B discrimination/localization, not an official score.

    threshold must be fixed from TRAIN non-accident scores (e.g. median), not
    chosen on evaluated accident boats. Calling separately for A and A+B
    grades gives the two requested weak-label sensitivity reports.
    """
    acc, norm = _vector(score_acc, "score_acc"), _vector(score_norm, "score_norm")
    true = pd.to_datetime(pd.Series(true_time_acc), errors="raise", utc=True)
    pred = pd.to_datetime(pd.Series(pred_time_acc), errors="raise", utc=True)
    _same_length(acc=acc, true=true, pred=pred)
    if true.isna().any():
        raise ValueError("Every accident boat needs a weakly matched actual time")
    hours = (pred-true).abs().dt.total_seconds().to_numpy()/3600
    hard, linear = np.zeros(len(acc)), np.zeros(len(acc))
    available = pred.notna().to_numpy()
    hard[available], linear[available] = g_hard(hours[available]), g_lin(hours[available])
    auc = binary_auc(np.r_[np.ones(len(acc)), np.zeros(len(norm))], np.r_[acc, norm])
    return {"n_accident": len(acc), "n_nonmatched": len(norm), "roc_auc": auc,
            "time_hit_hard_all_accident": float(hard.mean()),
            "time_hit_linear_all_accident": float(linear.mean()), "threshold": float(threshold),
            "accident_fill_rate": float(np.mean(acc >= threshold)),
            "nonmatched_fill_rate": float(np.mean(norm >= threshold)),
            "expected_f1_hard": {str(pi): expected_f1_b(acc, hard, norm, threshold, pi) for pi in priors},
            "expected_f1_linear": {str(pi): expected_f1_b(acc, linear, norm, threshold, pi) for pi in priors},
            "label_policy": "weak spatiotemporal matches; nonmatched does not prove accident-free",
            "official_score": False, "hard_credit_is_upper_bound": True,
            "linear_credit_is_assumption_not_lower_bound": True}
