"""Recompute published point scores from held-out predictions and anonymous keys on CPU."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
MODELS = ("catboost", "gru", "matched_gru", "connectome", "rewired")
SEEDS = (0, 1, 2)
YEARS = tuple(range(2019, 2027))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def match(values, expected, context):
    for name, value in values.items():
        if not np.isclose(value, expected[name], atol=1e-10, rtol=1e-9):
            raise ValueError(f"{context} {name}: computed {value}, recorded {expected[name]}")


def vessel_results(keys, idx, prob):
    # Each code identifies the same vessel across days but carries no original vessel ID.
    _, first, vessel = np.unique(keys["group"][idx], return_index=True, return_inverse=True)
    labels = keys["y"][idx][first]
    require(np.array_equal(labels[vessel], keys["y"][idx]), "Inconsistent vessel labels")
    require(np.array_equal(keys["fold"][idx][first][vessel], keys["fold"][idx]), "Vessel in two folds")
    require(prob.shape == (len(idx), 4) and np.isfinite(prob).all() and (prob >= 0).all()
            and np.allclose(prob.sum(axis=1), 1, atol=1e-5), "Invalid daily probabilities")
    logs = np.zeros((len(first), 4))
    np.add.at(logs, vessel, np.log(prob + 1e-9))
    return labels.astype(int), logs.argmax(axis=1), np.bincount(vessel, weights=keys["n_rec"][idx])


def fish_metrics(labels, predictions, records):
    cm = np.bincount(4 * labels + predictions, minlength=16).reshape(4, 4)
    tp = cm.diagonal().astype(float)
    denominator = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * tp, denominator, out=np.zeros(4), where=denominator > 0)
    recall = np.divide(tp, cm.sum(1), out=np.zeros(4), where=cm.sum(1) > 0)
    correct = labels == predictions
    bucket = np.digitize(records, [1, 2, 5, 10, 20, 40, 80, 160, 320, 640], right=True)
    n = np.bincount(bucket, minlength=11)
    hits = np.bincount(bucket, weights=correct, minlength=11)
    weights = np.array([17, 10, 9, 6, 4, 7, 15, 8, 5, 11, 8], dtype=float) / 100
    n, hits, weights = n[n > 0], hits[n > 0], weights[n > 0]
    acc = hits / n
    return dict(acc=correct.mean(), micro_f1=correct.mean(), macro_f1=f1.mean(),
                balanced_accuracy=recall.mean(), mock_score=np.average(acc, weights=weights),
                mock_se=np.sqrt(np.sum(weights ** 2 * acc * (1 - acc) / n)) / weights.sum())


def algae_metrics(truth, prediction):
    require(prediction.shape == truth.shape and np.isfinite(prediction).all()
            and (prediction >= 0).all(), "Invalid algae predictions")
    true_raw = np.power(10.0, truth) - 1
    pred_raw = np.power(10.0, prediction) - 1
    error = truth - prediction
    nse = 1 - np.sum((true_raw - pred_raw) ** 2) / np.sum((true_raw - true_raw.mean()) ** 2)
    corr = np.corrcoef(true_raw, pred_raw)[0, 1] if np.ptp(pred_raw) > 0 else 0.0
    positive = truth > np.log10(10001.)
    detected = prediction > np.log10(10001.)
    denom = positive.sum() + detected.sum()
    return dict(lRMSE=np.sqrt(np.mean(error ** 2)), lMAE=np.mean(np.abs(error)), NSE=nse,
                R2=max(0.0, corr) ** 2, F1=2 * (positive & detected).sum() / denom if denom else 0.0)


def means(rows):
    return {metric: np.mean([row[metric] for row in rows]) for metric in rows[0]}


def read_case(run, task, fold, model, seed, expected_idx, check_weights):
    location = run / task / fold / model / f"seed{seed}"
    prediction_file = location / "predictions.npz"
    saved = read_json(location / "metrics.json")
    require(sha256(prediction_file) == saved["prediction_sha256"], f"Digest mismatch: {prediction_file}")
    if check_weights:
        fit = read_json(location / "fit_complete.json")
        weights = location / fit["checkpoint"]
        require(sha256(weights) == fit["checkpoint_sha256"], f"Digest mismatch: {weights}")
    with np.load(prediction_file, allow_pickle=False) as arrays:
        case = (task, fold, model, seed)
        identity = tuple(arrays[name].item() for name in ("task", "fold", "model", "seed"))
        require(identity == case and arrays["identity_hash"].item() == saved["identity_hash"]
                and arrays["evaluation_identity_hash"].item() == saved["evaluation_identity_hash"],
                f"Identity mismatch: {case}")
        idx = arrays["idx"]
        require(np.array_equal(np.sort(idx), expected_idx), f"Unexpected test rows: {case}")
        return idx, arrays["pred"]


def verify(check_weights):
    run = ROOT / "runs/main"
    audit = read_json(run / "report/final_audit.json")
    audit_scores = {(r["task"], r["fold"], r["model"], r["seed"]): r["point_scores"] for r in audit["cases"]}
    summary = {(r["scope"], r["model"]): r for r in read_json(run / "report/summary.json")}
    with (run / "report/summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        csv_summary = {(r["scope"], r["model"]): r for r in csv.DictReader(stream)}
    require(audit["status"] == "pass" and len(audit_scores) == 195, "Historical audit is incomplete")
    scores = defaultdict(list)
    with np.load(ROOT / "evaluation_keys/fishing.npz") as arrays:
        fish = dict(arrays)
    with np.load(ROOT / "evaluation_keys/algae.npz") as arrays:
        algae = dict(arrays)
    checked = 0
    for model in MODELS:
        for seed in SEEDS:
            groups = []
            for i in range(5):
                fold = f"cv{i}"
                expected = np.flatnonzero(fish["fold"] == i)
                idx, prob = read_case(run, "fishing", fold, model, seed, expected, check_weights)
                group = vessel_results(fish, idx, prob)
                groups.append(group)
                values = fish_metrics(*group)
                case = ("fishing", fold, model, seed)
                point = audit_scores[case]
                match(dict(acc=values["acc"], macro_f1=values["macro_f1"], micro_f1=values["micro_f1"],
                           mock=values["mock_score"], mock_se=values["mock_se"], n_vessels=len(group[0])),
                      point, case)
                checked += 1
            scores["fishing_oof", model].append(fish_metrics(*(np.concatenate(col) for col in zip(*groups))))
            history = []
            for year in YEARS:
                fold = "official_2026" if year == 2026 else f"rolling_{year}"
                expected = algae["idx"][algae["fold_year"] == year]
                idx, pred = read_case(run, "algae", fold, model, seed, expected, check_weights)
                at = np.searchsorted(algae["idx"], idx)
                truth = algae["y_log"][at]
                values = algae_metrics(truth, pred)
                case = ("algae", fold, model, seed)
                match(values, audit_scores[case], case)
                checked += 1
                if year == 2026:
                    scores["algae_2026", model].append(values)
                else:
                    history.append((truth, pred, values))
            scores["algae_backtest_pooled", model].append(
                algae_metrics(np.concatenate([r[0] for r in history]), np.concatenate([r[1] for r in history])))
            scores["algae_backtest_yearly", model].append(means([r[2] for r in history]))

    for scope, selected in [("algae_2026", algae["fold_year"] == 2026),
                            ("algae_backtest_pooled", algae["fold_year"] < 2026)]:
        scores[scope, "persistence"].append(algae_metrics(algae["y_log"][selected], algae["persistence"][selected]))
    annual = []
    for year in YEARS[:-1]:
        selected = algae["fold_year"] == year
        annual.append(algae_metrics(algae["y_log"][selected], algae["persistence"][selected]))
    scores["algae_backtest_yearly", "persistence"].append(means(annual))
    require(set(scores) == set(summary) == set(csv_summary), "Summary scope or model missing")
    for key, values in scores.items():
        aggregate = {name + "_mean": value for name, value in means(values).items()}
        if len(values) > 1:
            for name in values[0]:
                aggregate[name + "_seed_sd"] = np.std([v[name] for v in values], ddof=1)
        match(aggregate, summary[key], key)
        match(aggregate, {name: float(csv_summary[key][name]) for name in aggregate}, key)
    return checked, len(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-weights", action="store_true", help="Also verify every selected checkpoint digest.")
    args = parser.parse_args()
    count, rows = verify(args.check_weights)
    print(f"PASS: {count} prediction files and audit cases, {rows} aggregate score rows.")
