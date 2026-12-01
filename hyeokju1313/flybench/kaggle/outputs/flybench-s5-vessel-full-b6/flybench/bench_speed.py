"""모델·크기·장치별 학습 배치 1개(순전파+역전파) 시간과 메모리를 잰다. 무작위 입력을 쓴다.

실행: python -u bench_speed.py --task vessel --device mps --cases conn:k1500,gru_match:k1500 [--batch 128] [--reps 5]
"""
import argparse
import time

import torch

from fblib import build_model, n_params, pick_device
from tasks import TASKS


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--profile", action="store_true", help="순전파·역전파·연결 기울기·최적화 단계별 시간")
    a = ap.parse_args()
    dev = pick_device(a.device)
    T_cls = TASKS[a.task]
    T, B, n_out = T_cls.T, a.batch or T_cls.batch, T_cls.n_out
    d_in = 42 if a.task == "vessel" else 80
    for case in a.cases.split(","):
        model_name, size = case.split(":")
        t0 = time.time()
        model, info = build_model(model_name, size, d_in, n_out, seed=0)
        model = model.to(dev)
        build = time.time() - t0
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        u = torch.randn(B, T, d_in, device=dev)
        times, parts = [], []
        for r in range(a.reps + 1):
            sync(dev)
            t = time.time()
            out = model(u)
            loss = out.square().mean()
            opt.zero_grad()
            sync(dev)
            t1 = time.time()
            loss.backward()
            sync(dev)
            t2 = time.time()
            if hasattr(model, "apply_value_grad"):
                model.apply_value_grad()
            sync(dev)
            t3 = time.time()
            opt.step()
            sync(dev)
            if r:
                times.append(time.time() - t)
                parts.append((t1 - t, t2 - t1, t3 - t2, time.time() - t3))
        mem = (torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda"
               else torch.mps.driver_allocated_memory() / 1e9 if dev.type == "mps" else float("nan"))
        print(f"{a.task} {case} 파라미터 {n_params(model):,} {info} | {dev} 배치 {B}×{T} | "
              f"{sum(times) / len(times):.3f}s/배치 | 메모리 {mem:.2f}GB | 생성 {build:.0f}s", flush=True)
        if a.profile:
            m = [sum(p[i] for p in parts) / len(parts) for i in range(4)]
            print(f"    순전파 {m[0]:.3f}s · 역전파 {m[1]:.3f}s · 연결 기울기 {m[2]:.3f}s · 최적화 {m[3]:.3f}s", flush=True)
        del model, opt, out, loss
        if dev.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
