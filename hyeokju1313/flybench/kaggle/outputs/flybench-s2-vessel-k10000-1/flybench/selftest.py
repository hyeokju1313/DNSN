"""자체 점검: 희소 순환망 기울기를 밀집 계산과 비교하고, 재배선이 연결 수를 유지하는지 본다.

실행: python selftest.py [--device auto|cpu|mps|cuda]
"""
import argparse

import numpy as np
import torch

from fblib import ConnectomeRNN, conn_param_count, gru_param_count, load_circuit, match_gru_hidden, pick_device, rewire


def dense_reference(net, u):
    """같은 동역학을 밀집 행렬로 계산."""
    W = torch.zeros(net.n, net.n, device=u.device)
    W[net.rows, net.cols] = net.sign * net.theta.abs()
    a = torch.sigmoid(net.leak_logit).unsqueeze(1)
    b = net.bias.unsqueeze(1)
    inp = net.w_in(u)
    x = u.new_zeros(net.n, u.shape[0])
    acc = torch.zeros_like(x)
    for t in range(u.shape[1]):
        drive = (W @ x + b).index_add(0, net.in_idx, inp[:, t].T)
        x = (1 - a) * x + a * torch.tanh(drive)
        acc = acc + x
    return net.head((acc / u.shape[1]).T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    dev = pick_device(ap.parse_args().device)
    rng = np.random.default_rng(0)
    n, m = 60, 400
    key = np.unique(rng.integers(0, n * n, m))
    post, pre = key // n, key % n
    w = rng.normal(0, 0.2, len(key)).astype(np.float32)
    in_idx = np.sort(rng.choice(n, 12, replace=False))
    torch.manual_seed(0)
    net = ConnectomeRNN(n, post, pre, w, in_idx, d_in=5, n_out=3, chunk=97).to(dev)
    u = torch.randn(4, 6, 5, device=dev)
    params = [net.theta, net.leak_logit, net.w_in.weight]
    out_d = dense_reference(net, u)
    gd = [g.detach().clone() for g in torch.autograd.grad(out_d.square().sum(), params)]
    for path, dense_max in (("밀집 행렬곱", 10 ** 9), ("연결 묶음", 0)):
        net.DENSE_MAX = dense_max
        net.zero_grad()
        out_s = net(u)
        out_s.square().sum().backward()
        net.apply_value_grad()
        err = max([float((out_s - out_d).abs().max())] + [float((p.grad - g).abs().max()) for p, g in zip(params, gd)])
        print(f"[{dev}] θ 기울기 {path} 경로: 밀집 계산과 최대 차이 {err:.2e}", "통과" if err < 1e-4 else "실패")

    c = load_circuit("k1500")
    q = rewire(c["pre"].astype(np.int64), c["post"].astype(np.int64), int(c["n"]), seed=0)
    same_in = np.array_equal(np.bincount(c["post"], minlength=int(c["n"])), np.bincount(q, minlength=int(c["n"])))
    uniq = len(np.unique(c["pre"].astype(np.int64) * int(c["n"]) + q)) == len(q)
    print(f"재배선: 들어오는 연결 수 유지 {same_in}, 중복 연결 없음 {uniq}, 원래와 같은 연결 비율 "
          f"{np.mean(q == c['post']):.3f}")
    for d_in, n_out in [(42, 4), (80, 1)]:
        t = conn_param_count(c, d_in, n_out)
        h = match_gru_hidden(t, d_in, n_out)
        print(f"k1500 입력 {d_in} 출력 {n_out}: 커넥톰 {t:,} ↔ GRU 은닉 {h} = {gru_param_count(d_in, h, n_out):,}")


if __name__ == "__main__":
    main()
