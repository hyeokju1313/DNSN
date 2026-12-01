"""Verify all 13 splits against the frozen source data before starting the 24h run."""
from pathlib import Path

import numpy as np

from common import read_json
from dataio import budget_training_rows, make_fold
from runner import cases


def main():
    cfg = read_json("configs/main.json")
    reference = read_json(Path("configs/input_reference.json"))["folds"]
    plan = cases(cfg) + cases(cfg, True)
    assert len(plan) == len({tuple(case.values()) for case in plan}) == 195
    for task, fold in dict.fromkeys((case["task"], case["fold"]) for case in plan):
        bundle, full, selected, scaler, manifest = make_fold(
            task, fold, max_train_days=cfg["max_train_days"],
            max_valid_days=cfg["max_valid_days"], max_train_examples=cfg["max_train_examples"],
        )
        train = selected["train"]
        expected = reference[task][fold]
        assert manifest["selected_counts"] == expected["selected_counts"], (task, fold, "counts")
        assert manifest["selected_id_hashes"] == expected["selected_id_hashes"], (task, fold, "IDs and order")
        assert manifest["split_id_hashes"] == expected["split_id_hashes"], (task, fold, "full partition")
        assert len(train) == min(cfg["max_train_examples"], len(full["train"]))
        assert np.array_equal(full["test"], selected["test"])
        assert np.isin(train, full["train"]).all() and len(np.unique(train)) == len(train)
        assert scaler["fit_sample_id_sha256"] == manifest["selected_id_hashes"]["train"]
        if task == "fishing":
            assert len(np.unique(bundle["group"][train])) == len(train)
            assert len(np.unique(bundle["y"][train])) == 4
        else:
            repeat = budget_training_rows(bundle, full["train"], cfg["max_train_examples"], manifest["selection_seed"])
            assert np.array_equal(repeat, train)
        print(task, fold, manifest["selected_counts"], flush=True)


if __name__ == "__main__":
    main()
