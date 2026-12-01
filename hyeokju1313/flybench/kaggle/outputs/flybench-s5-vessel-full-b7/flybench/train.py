"""벤치마크 실행기.

같은 조건(최적화기, 학습률, 배치, 최대 epoch, 조기 종료, 기울기 자르기, 가중치 감쇠)을 모든 신경망 모델에 쓴다.
결과: results/{task}/{setting}/{model}/{size}/lr{lr}/fold{f}_seed{s}.json (+ _pred.npz). 이미 있는 결과는 건너뛴다.
큰 모델(파라미터 100만 개 초과)은 epoch마다 체크포인트를 남긴다. 환경 변수 FLYBENCH_DEADLINE(유닉스 시각)이 다가오면
epoch 중간이라도 체크포인트를 남기고 종료 코드 3으로 멈춘다. 다음 실행이 같은 경로의 체크포인트에서 이어 돈다.
체크포인트에는 학습 파라미터·최적화기 상태만 담는다(회로 인덱스 같은 버퍼는 같은 시드로 다시 만들면 같다).

예:
  python -u train.py --task vessel --model conn --sizes k1500 --folds 0 --seeds 0
  python -u train.py --task algae --model gru_free --sizes h32,h64,h128,h256 --folds all --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from fblib import HERE, build_model, env_info, n_params, pick_device
from tasks import TASKS

DEADLINE = float(os.environ.get("FLYBENCH_DEADLINE", "inf"))
MARGIN = 600  # 체크포인트 저장·결과 정리에 남겨 둘 초


class Deadline(Exception):
    pass


def params_only(model):
    names = {n for n, _ in model.named_parameters()}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in names}


DEFAULTS = {
    "vessel": {"max_epochs": 20, "patience": 3},
    "algae": {"max_epochs": 100, "patience": 10},
}


def fmt_t(s):
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def peak_mem(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 1e9
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    return None


def predict(model, task, idx, device, bs):
    model.eval()
    outs, loss_sum = [], 0.0
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            u, y = task.batch_xy(b, device)
            out = model(u)
            loss_sum += float(task.loss(out, y)) * len(b)
            outs.append(task.to_pred(out, b))
    return np.concatenate(outs), loss_sum / len(idx)


def setting_of(task_name, fold, max_days=None, max_days_test=None):
    """결과 폴더 이름. 어선은 표본 설정, 녹조는 백테스트(default)와 대회 2026 분할(y2026)을 나눈다."""
    if task_name == "vessel":
        return "_".join([f"days{max_days}" if max_days else "alldays"] + ([f"test{max_days_test}"] if max_days_test else []))
    return "y2026" if fold == 2026 else "default"


def run_one(task, args, model_name, size, fold, seed, lr, device, out_json):
    t0 = time.time()
    torch.manual_seed(seed)
    train, val, test = task.split(fold)
    task.prepare(fold, train)
    model, info = build_model(model_name, size, task.d_in, task.n_out, seed)
    model = model.to(device)
    P = n_params(model)
    print(f"[{task.name} {model_name} {size} lr{lr:g} fold{fold} seed{seed}] 파라미터 {P:,} {info} | 학습 {len(train):,} 검증 {len(val):,} "
          f"시험 {len(test):,} | {device} | 준비 {time.time() - t0:.0f}s", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.wd)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    ckpt = out_json.with_suffix(".ckpt.pt")
    state = {"epoch": 0, "batch": 0, "tl": 0.0, "best": float("inf"), "best_ep": -1, "wait": 0, "hist": [], "best_state": None,
             "seconds_before": 0.0}
    if ckpt.exists():
        c = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(c["model"], strict=False)
        opt.load_state_dict(c["opt"])
        state = c["state"]
        print(f"  체크포인트에서 이어서: epoch {state['epoch']} 배치 {state.get('batch', 0)}", flush=True)

    def save_ckpt():
        torch.save({"model": params_only(model), "opt": opt.state_dict(), "state": state}, ckpt)
    bs = args.batch or task.batch
    nb = (len(train) + bs - 1) // bs
    eval_bs = bs * 4 if args.accum == 1 else max(1, bs // args.accum) * 2
    mem = []
    while state["epoch"] < args.max_epochs and state["wait"] < args.patience:
        ep = state["epoch"]
        model.train()
        rng = np.random.default_rng(seed * 1000 + ep)
        order = rng.permutation(train)
        start, tl = state.get("batch", 0), state.get("tl", 0.0)
        te, every = time.time(), max(1, nb // 5)
        for i in range(start, nb):
            if time.time() > DEADLINE - MARGIN:
                state.update(batch=i, tl=tl, seconds_before=state["seconds_before"] + time.time() - t0)
                save_ckpt()
                print(f"  세션 마감 전 중단: epoch {ep} 배치 {i}/{nb}에서 체크포인트 저장 → {ckpt}", flush=True)
                raise Deadline()
            b = order[i * bs:(i + 1) * bs]
            opt.zero_grad(set_to_none=True)
            for mb in np.array_split(b, min(args.accum, len(b))):  # 큰 모델은 배치를 쪼개 기울기를 누적(결과는 같은 배치와 동일)
                u, y = task.batch_xy(mb, device)
                loss = task.loss(model(u), y)
                (loss * (len(mb) / len(b))).backward()
                if hasattr(model, "apply_value_grad"):
                    model.apply_value_grad()
                tl += float(loss) * len(mb)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if nb >= 50 and (i + 1) % every == 0 and i + 1 < nb:
                r = (i + 1 - start) / (time.time() - te)
                print(f"    ep{ep} 배치 {i + 1}/{nb} 손실 {tl / ((i + 1) * bs):.4f} {r:.2f}배치/s 이 epoch 남은 {fmt_t((nb - i - 1) / r)}",
                      flush=True)
                if P > 5_000_000:  # 한 epoch가 긴 모델은 epoch 중간에도 체크포인트
                    state.update(batch=i + 1, tl=tl)
                    save_ckpt()
        _, vl = predict(model, task, val, device, eval_bs)
        mem.append(peak_mem(device))
        improved = vl < state["best"] - 1e-6
        if improved:
            state.update(best=vl, best_ep=ep, wait=0, best_state=params_only(model))
        else:
            state["wait"] += 1
        state["hist"].append({"epoch": ep, "train_loss": tl / len(train), "val_loss": vl, "sec": time.time() - te})
        state.update(epoch=ep + 1, batch=0, tl=0.0)
        sec = time.time() - te
        left = min(args.max_epochs - ep - 1, args.patience - state["wait"])
        print(f"  ep{ep} 학습 {tl / len(train):.4f} 검증 {vl:.4f}{' *' if improved else ''} (최고 ep{state['best_ep']}) "
              f"{fmt_t(sec)}/epoch, 이 run 최대 남은 {fmt_t(left * sec)}", flush=True)
        if P > 1_000_000:
            save_ckpt()
    model.load_state_dict(state["best_state"], strict=False)
    pred, test_loss = predict(model, task, test, device, eval_bs)
    res = {
        "task": task.name, "model": model_name, "size": size, "fold": fold, "seed": seed, "params": P, "info": info,
        "config": {k: getattr(args, k) for k in ("wd", "max_epochs", "patience", "max_days", "max_days_test", "accum")}
                  | {"lr": lr, "batch": bs, "T": task.T},
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "best_epoch": state["best_ep"], "epochs_run": state["epoch"], "val_loss": state["best"], "test_loss": test_loss,
        "test": task.metrics(test, pred), "catboost_test": task.metrics(test, task.baseline(test)),
        "history": state["hist"], "seconds": state["seconds_before"] + time.time() - t0,
        "peak_mem_gb": max([m for m in mem if m is not None], default=None), "env": env_info(device),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_json.with_name(out_json.stem + "_pred.npz"), idx=test, pred=pred)
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    if ckpt.exists():
        ckpt.unlink()
    key = "macro_f1" if task.name == "vessel" else "lRMSE"
    print(f"  → 시험 {key} {res['test'][key]:.4f} (같은 시험셋 ① CatBoost {res['catboost_test'][key]:.4f}), "
          f"{fmt_t(res['seconds'])}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--model", required=True, choices=["gru_free", "gru_match", "conn", "rewire"])
    ap.add_argument("--sizes", required=True, help="gru_free: h32,h64,... / 그 외: k1500,k10000,full")
    ap.add_argument("--folds", default="all")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lrs", default="1e-3,3e-4,1e-4", help="학습률 후보. 모든 모델에 같은 후보를 주고 검증 손실로 고른다")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--accum", type=int, default=1, help="배치를 몇 조각으로 나눠 기울기를 누적할지(메모리 절약, 결과 동일)")
    ap.add_argument("--max_epochs", type=int, default=0)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--max_days", type=int, default=0, help="어선: 학습·검증 선박당 최대 선박-일 수(0이면 전부)")
    ap.add_argument("--max_days_test", type=int, default=0, help="어선: 시험 선박당 최대 선박-일 수(0이면 전부)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()
    d = DEFAULTS[args.task]
    args.max_epochs = args.max_epochs or d["max_epochs"]
    args.patience = args.patience or d["patience"]
    args.max_days = args.max_days or None
    args.max_days_test = args.max_days_test or None
    if args.threads:
        torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    task = TASKS[args.task](max_days=args.max_days, max_days_test=args.max_days_test)
    folds = task.folds if args.folds == "all" else [int(f) for f in args.folds.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    sizes = args.sizes.split(",")
    lrs = [float(x) for x in args.lrs.split(",")]
    jobs = [(z, f, s, lr) for f in folds for z in sizes for s in seeds for lr in lrs]
    t0, done = time.time(), 0
    for j, (size, fold, seed, lr) in enumerate(jobs):
        setting = setting_of(args.task, fold, args.max_days, args.max_days_test)
        out_json = Path(args.out) / args.task / setting / args.model / size / f"lr{lr:g}" / f"fold{fold}_seed{seed}.json"
        if out_json.exists():
            print(f"[{j + 1}/{len(jobs)}] 이미 있음: {out_json}", flush=True)
            continue
        print(f"[{j + 1}/{len(jobs)}] 시작 (경과 {fmt_t(time.time() - t0)}"
              + (f", 남은 예상 {fmt_t((time.time() - t0) / done * (len(jobs) - j))}" if done else "") + ")", flush=True)
        try:
            run_one(task, args, args.model, size, fold, seed, lr, device, out_json)
        except Deadline:
            sys.exit(3)
        done += 1
    print(f"끝 ({fmt_t(time.time() - t0)})", flush=True)


if __name__ == "__main__":
    main()
