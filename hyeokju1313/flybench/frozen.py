"""⑤ 고정 회로 + 출력층만 학습 (reservoir). "학습 없이 배선만으로 쓸 수 있다"는 주장을 시험한다.

- conn_frozen   : ③과 같은 시드의 초기 상태(커넥톰 배선·시냅스 수 가중치, 누설률 0.5, 바이어스 0, 입력층)를 그대로 고정
- rewire_frozen : ④(차수 보존 재배선)의 초기 상태를 고정. 같은 크기의 무작위 고정 순환망 대조군
시간 단계별 상태의 평균(③④와 같은 읽기 위치)을 뽑아 학습 구간 통계로 표준화한 뒤 선형 출력층만 학습한다.
학습 파라미터 = 출력층(뉴런 수 × 출력 + 출력). 표준화 통계는 입력 표준화처럼 세지 않는다.
최적화기·가중치 감쇠·기울기 자르기·배치·최대 epoch·조기 종료·학습률 후보(검증 손실로 선택)는 train.py와 같다.
결과 형식과 경로는 train.py와 같다: results/{task}/{setting}/{model}/{size}/lr{lr}/fold{f}_seed{s}.json (+ _pred.npz)

예:
  python -u frozen.py --task algae --model conn_frozen,rewire_frozen --sizes k1500,k10000 --folds all --seeds 0,1,2
  python -u frozen.py --task vessel --model conn_frozen --sizes k1500 --folds all --seeds 0,1,2 --max_days 5 --max_days_test 20
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from fblib import HERE, build_model, env_info, pick_device
from tasks import TASKS
from train import DEFAULTS, fmt_t, peak_mem, setting_of


@torch.no_grad()
def mean_states(net, task, idx, device, bs):
    """시간 평균 상태 (len(idx), n). 회로는 고정이므로 한 번만 계산해 학습률 후보가 함께 쓴다."""
    head = net.head
    net.head = torch.nn.Identity()
    out = np.empty((len(idx), net.n), np.float32)
    try:
        for s in range(0, len(idx), bs):
            u, _ = task.batch_xy(idx[s:s + bs], device)
            out[s:s + bs] = net(u).float().cpu().numpy()
    finally:
        net.head = head
    return out


def targets(task, idx):
    if task.name == "vessel":
        return torch.from_numpy(task.y[idx].astype(np.int64))
    return torch.from_numpy((task.y[idx] - task.ly_k0[idx]).astype(np.float32))


def fit_head(task, args, Htr, ytr, Hva, yva, lr, seed, device):
    torch.manual_seed(seed)
    head = torch.nn.Linear(Htr.shape[1], task.n_out).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=args.wd)
    bs = task.batch
    best, best_ep, wait, best_state, hist = float("inf"), -1, 0, None, []
    for ep in range(args.max_epochs):
        if wait >= args.patience:
            break
        order = torch.from_numpy(np.random.default_rng(seed * 1000 + ep).permutation(len(ytr)))
        tl = 0.0
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            opt.zero_grad(set_to_none=True)
            loss = task.loss(head(Htr[b.to(device)]), ytr[b].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            tl += float(loss.detach()) * len(b)
        with torch.no_grad():
            vl = float(task.loss(head(Hva), yva.to(device)))
        if vl < best - 1e-6:
            best, best_ep, wait = vl, ep, 0
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            wait += 1
        hist.append({"epoch": ep, "train_loss": tl / len(ytr), "val_loss": vl})
    head.load_state_dict(best_state)
    return head, best, best_ep, len(hist), hist


def run_cell(task, args, model_name, size, fold, seed, lrs, device):
    """(모델, 크기, fold, 시드) 하나: 상태를 한 번 계산하고 학습률 후보마다 출력층을 학습해 각각 저장한다."""
    setting = setting_of(task.name, fold, args.max_days, args.max_days_test)
    outs = {lr: Path(args.out) / task.name / setting / model_name / size / f"lr{lr:g}" / f"fold{fold}_seed{seed}.json" for lr in lrs}
    todo = [lr for lr in lrs if not outs[lr].exists()]
    if not todo:
        print(f"이미 있음: {model_name} {size} fold{fold} seed{seed}", flush=True)
        return
    t0 = time.time()
    torch.manual_seed(seed)  # train.py와 같은 순서로 만들어 ③④의 같은 시드 초기 상태와 일치시킨다
    base = model_name.replace("_frozen", "")
    net, info = build_model(base, size, task.d_in, task.n_out, seed)
    net = net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    train, val, test = task.split(fold)
    task.prepare(fold, train)
    bs = args.state_batch or task.batch * 4
    H = {name: mean_states(net, task, idx, device, bs) for name, idx in (("train", train), ("val", val), ("test", test))}
    t_state = time.time() - t0
    mu, sd = H["train"].mean(0), H["train"].std(0)
    sd[sd < 1e-6] = 1.0
    Ht = {k: torch.from_numpy((v - mu) / sd).to(device) for k, v in H.items()}
    del net, H
    n = Ht["train"].shape[1]
    P = n * task.n_out + task.n_out
    print(f"[{task.name} {model_name} {size} fold{fold} seed{seed}] 상태 {n}차원 계산 {fmt_t(t_state)} | 학습 파라미터 {P:,} | "
          f"학습 {len(train):,} 검증 {len(val):,} 시험 {len(test):,} | {device}", flush=True)
    ytr, yva, yte = targets(task, train), targets(task, val), targets(task, test)
    for lr in todo:
        t1 = time.time()
        head, vbest, best_ep, n_ep, hist = fit_head(task, args, Ht["train"], ytr, Ht["val"], yva, lr, seed, device)
        with torch.no_grad():
            out = head(Ht["test"])
            test_loss = float(task.loss(out, yte.to(device)))
            pred = task.to_pred(out, test)
        res = {
            "task": task.name, "model": model_name, "size": size, "fold": fold, "seed": seed, "params": P,
            "info": info | {"readout_only": True},
            "config": {"wd": args.wd, "max_epochs": args.max_epochs, "patience": args.patience, "max_days": args.max_days,
                       "max_days_test": args.max_days_test, "lr": lr, "batch": task.batch, "T": task.T},
            "n_train": len(train), "n_val": len(val), "n_test": len(test),
            "best_epoch": best_ep, "epochs_run": n_ep, "val_loss": vbest, "test_loss": test_loss,
            "test": task.metrics(test, pred), "catboost_test": task.metrics(test, task.baseline(test)),
            "history": hist, "seconds": t_state + time.time() - t1, "state_seconds": t_state,
            "peak_mem_gb": peak_mem(device), "env": env_info(device),
        }
        o = outs[lr]
        o.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(o.with_name(o.stem + "_pred.npz"), idx=test, pred=pred)
        o.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        key = "macro_f1" if task.name == "vessel" else "lRMSE"
        print(f"  lr{lr:g}: 검증 {vbest:.4f} (ep{best_ep}/{n_ep}) 시험 {key} {res['test'][key]:.4f} "
              f"(① CatBoost {res['catboost_test'][key]:.4f})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--model", required=True, help="conn_frozen,rewire_frozen")
    ap.add_argument("--sizes", required=True)
    ap.add_argument("--folds", default="all")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lrs", default="1e-3,3e-4,1e-4")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--max_epochs", type=int, default=0)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--max_days", type=int, default=0)
    ap.add_argument("--max_days_test", type=int, default=0)
    ap.add_argument("--state_batch", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()
    d = DEFAULTS[args.task]
    args.max_epochs = args.max_epochs or d["max_epochs"]
    args.patience = args.patience or d["patience"]
    args.max_days = args.max_days or None
    args.max_days_test = args.max_days_test or None
    device = pick_device(args.device)
    task = TASKS[args.task](max_days=args.max_days, max_days_test=args.max_days_test)
    folds = task.folds if args.folds == "all" else [int(f) for f in args.folds.split(",")]
    lrs = [float(x) for x in args.lrs.split(",")]
    t0 = time.time()
    for size in args.sizes.split(","):
        for fold in folds:
            for seed in [int(s) for s in args.seeds.split(",")]:
                for m in args.model.split(","):
                    assert m in ("conn_frozen", "rewire_frozen"), m
                    run_cell(task, args, m, size, fold, seed, lrs, device)
    print(f"끝 ({fmt_t(time.time() - t0)})", flush=True)


if __name__ == "__main__":
    main()
