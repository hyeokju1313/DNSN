"""벤치마크 공통 부품: 장치 선택, 커넥톰 회로(정규화·재배선), 모델 4종, 파라미터 수 맞춤.

모델
- gru_free  (①′) 크기 제한 없는 GRU. 은닉 크기 후보를 모두 돌리고 검증 손실로 고른다.
- gru_match (②)  커넥톰 모델과 학습 파라미터 수(입력층·출력층 포함)를 맞춘 GRU
- conn      (③)  커넥톰 부분 회로의 연결에만 가중치가 있는 순환망. 연결 가중치 크기를 학습하고 부호는 고정
- rewire    (④)  ③과 같은 회로에서 연결 상대만 섞은 순환망(뉴런별 들어오고 나가는 연결 수·부호·시냅스 수 유지)
순환망 셋(②③④)과 ①′은 모두 시간 단계별 상태의 평균을 같은 선형 출력층으로 읽는다.
"""
from __future__ import annotations

import math
import os
import platform
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import ArpackNoConvergence, eigs

HERE = Path(__file__).resolve().parent
BUNDLE = Path(os.environ.get("FLYBENCH_BUNDLE", HERE / "bundle"))
RHO = 0.9      # 초기 순환 가중치의 spectral radius
LEAK0 = 0.5    # 초기 누설률
GRU_FREE_SIZES = (32, 64, 128, 256)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def env_info(device: torch.device) -> dict:
    info = {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
            "device": str(device)}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    return info


# ───────────────────────────── 회로 ─────────────────────────────

def load_circuit(size: str) -> dict:
    z = np.load(BUNDLE / "circuits" / f"{size}.npz")
    return {k: z[k] for k in z.files}


def rewire(pre: np.ndarray, post: np.ndarray, n: int, seed: int) -> np.ndarray:
    """시냅스 후 뉴런만 섞는다. 섞은 뒤 같은 (pre, post) 쌍이 생기면 다른 연결과 맞바꿔 없앤다.
    맞바꾸기만 하므로 뉴런별 들어오는 연결 수와 나가는 연결 수가 그대로 유지된다."""
    rng = np.random.default_rng(10_000 + seed)
    q = rng.permutation(post)
    for _ in range(200):
        key = pre.astype(np.int64) * n + q
        _, first = np.unique(key, return_index=True)
        dup = np.ones(len(q), dtype=bool)
        dup[first] = False
        if not dup.any():
            return q
        idx = np.where(dup)[0]
        pool = rng.permutation(len(q))
        other = pool[~np.isin(pool, idx)][:len(idx)]  # 서로 겹치지 않는 자리끼리만 맞바꿔야 개수가 보존된다
        q[idx], q[other] = q[other].copy(), q[idx].copy()
    raise RuntimeError("재배선에서 중복 연결을 없애지 못했다")


def spectral_radius(rows, cols, vals, n) -> float:
    W = sp.csr_matrix((vals.astype(np.float64), (rows, cols)), shape=(n, n))
    try:
        lam = eigs(W, k=1, which="LM", return_eigenvectors=False, maxiter=20000, tol=1e-5)
    except ArpackNoConvergence as e:
        lam = e.eigenvalues
    return float(np.abs(lam[0]))


def circuit_weights(c: dict, variant: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(post, pre, w): 시냅스 수 × 부호 → 뉴런마다 들어오는 절댓값 합을 1로(입력 비율) → spectral radius RHO."""
    n, pre, post = int(c["n"]), c["pre"].astype(np.int64), c["post"].astype(np.int64)
    if variant == "rewire":
        post = rewire(pre, post, n, seed)
    w = c["syn"].astype(np.float64) * c["sign"]
    s = np.bincount(post, weights=np.abs(w), minlength=n)
    s[s == 0] = 1.0
    w = w / s[post]
    w = w * (RHO / spectral_radius(post, pre, w, n))
    return post, pre, w.astype(np.float32)


# ───────────────────────────── 모델 ─────────────────────────────

class _SpMM(torch.autograd.Function):
    """y = A x (A는 희소). 역전파에서는 x 쪽 기울기만 돌려주고, 연결 가중치 기울기에 필요한 (g, x)는
    store에 모아 두었다가 ConnectomeRNN.apply_value_grad()가 모든 시간 단계를 한 번에 계산한다.
    (단계마다 연결 수 × 배치만큼 값을 모으는 것보다 훨씬 빠르다. 값은 같다.)"""

    @staticmethod
    def forward(ctx, x, A, At, store):
        ctx.save_for_backward(x)
        ctx.At, ctx.store = At, store
        return torch.sparse.mm(A, x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        if ctx.store is not None:
            # 그래프에서 뗀 값만 담는다. x를 그대로 담으면 x → 계산 그래프 → ctx → 이 목록으로 순환 참조가 생겨
            # 그래프와 중간값이 해제되지 않는다(Mac GPU에서 배치마다 수백 MB씩 누수로 확인).
            ctx.store.append((g.detach(), x.detach()))
        return torch.sparse.mm(ctx.At, g), None, None, None


def _edge_dot(g, x, rows, cols):
    """연결마다 g[post]·x[pre] (배치 방향 내적)."""
    return (g[rows] * x[cols]).sum(1)


_edge_dot_fused = None


def edge_dot_fused(g, x, rows, cols):
    """torch.compile로 모으기·곱하기·합을 한 커널로 합친 버전(연결 수 × 배치 중간 배열을 만들지 않는다)."""
    global _edge_dot_fused
    if _edge_dot_fused is None:
        _edge_dot_fused = torch.compile(_edge_dot, dynamic=False)
    return _edge_dot_fused(g, x, rows, cols)


class ConnectomeRNN(torch.nn.Module):
    """x(t+1) = (1 − a) ⊙ x(t) + a ⊙ tanh(W x(t) + W_in u(t) + b),  W = 부호 ⊙ |θ| (연결이 있는 곳만).
    학습 때는 loss.backward() 뒤에 apply_value_grad()를 불러야 θ의 기울기가 채워진다."""

    DENSE_MAX = 12_000  # 뉴런 수가 이 이하면 n×n 밀집 행렬곱으로 기울기를 구한다

    def __init__(self, n, post, pre, w, in_idx, d_in, n_out, chunk=200_000):
        super().__init__()
        order = np.lexsort((pre, post))            # (post, pre) 순 정렬 = 행 우선 coalesced
        post, pre, w = post[order], pre[order], w[order]
        perm_t = np.lexsort((post, pre))           # 전치 행렬의 coalesced 순서
        self.n, self.chunk = int(n), int(chunk)
        self._store = []
        self.register_buffer("rows", torch.from_numpy(post.astype(np.int64)))
        self.register_buffer("cols", torch.from_numpy(pre.astype(np.int64)))
        self.register_buffer("crow", torch.from_numpy(np.concatenate([[0], np.cumsum(np.bincount(post, minlength=n))]).astype(np.int64)))
        self.register_buffer("perm_t", torch.from_numpy(perm_t.astype(np.int64)))
        # 전치 행렬(CSR): 행 = 시냅스 전 뉴런
        self.register_buffer("crow_t", torch.from_numpy(np.concatenate([[0], np.cumsum(np.bincount(pre, minlength=n))]).astype(np.int64)))
        self.register_buffer("cols_t", torch.from_numpy(post[perm_t].astype(np.int64)))
        self.register_buffer("sign", torch.from_numpy(np.sign(w).astype(np.float32)))
        self.theta = torch.nn.Parameter(torch.from_numpy(np.abs(w).astype(np.float32)))
        self.leak_logit = torch.nn.Parameter(torch.full((self.n,), math.log(LEAK0 / (1 - LEAK0))))
        self.bias = torch.nn.Parameter(torch.zeros(self.n))
        self.register_buffer("in_idx", torch.from_numpy(in_idx.astype(np.int64)))
        self.w_in = torch.nn.Linear(d_in, len(in_idx), bias=False)
        self.head = torch.nn.Linear(self.n, n_out)

    def forward(self, u):  # u: (B, T, d) -> (B, n_out)
        B, T, _ = u.shape
        vd = (self.sign * self.theta.abs()).detach()
        store = self._store if (torch.is_grad_enabled() and self.theta.requires_grad) else None
        if store is not None:
            store.clear()
        shape = (self.n, self.n)
        if vd.device.type == "mps":  # MPS는 COO만 지원
            idx = torch.stack([self.rows, self.cols])
            A = torch.sparse_coo_tensor(idx, vd, shape, is_coalesced=True, check_invariants=False)
            At = torch.sparse_coo_tensor(torch.stack([self.cols[self.perm_t], self.cols_t]), vd[self.perm_t], shape,
                                         is_coalesced=True, check_invariants=False)
        else:  # CUDA·CPU는 CSR을 바로 쓴다(COO를 넘기면 호출마다 CSR로 바꾸느라 느리다)
            A = torch.sparse_csr_tensor(self.crow, self.cols, vd, shape, check_invariants=False)
            At = torch.sparse_csr_tensor(self.crow_t, self.cols_t, vd[self.perm_t], shape, check_invariants=False)
        a = torch.sigmoid(self.leak_logit).unsqueeze(1)
        b = self.bias.unsqueeze(1)
        inp = self.w_in(u)
        x = u.new_zeros(self.n, B)
        acc = u.new_zeros(self.n, B)
        for t in range(T):
            rec = _SpMM.apply(x, A, At, store)
            drive = (rec + b).index_add(0, self.in_idx, inp[:, t].T)
            x = (1 - a) * x + a * torch.tanh(drive)
            acc = acc + x
        return self.head((acc / T).T)

    def apply_value_grad(self):
        """θ 기울기 = Σ_t Σ_b g_t[post]·x_t[pre] × 부호 × sign(θ). 모든 시간 단계를 한 번에 계산해 θ.grad에 더한다."""
        store = self._store
        if not store:
            return
        if self.n <= self.DENSE_MAX:
            G = torch.cat([g for g, _ in store], 1)
            X = torch.cat([x for _, x in store], 1)
            gv = (G @ X.T)[self.rows, self.cols]
        elif self.theta.is_cuda and os.environ.get("FLYBENCH_SDDMM", "fused") == "fused":
            gv = torch.zeros_like(self.theta)
            for g, x in store:
                gv += edge_dot_fused(g.contiguous(), x.contiguous(), self.rows, self.cols)
        elif self.theta.is_cuda and os.environ.get("FLYBENCH_SDDMM") == "cusparse":
            # 시간 단계마다 cuSPARSE SDDMM으로 연결 위치의 g·xᵀ만 계산해 누적 (메모리를 단계 하나 분량만 쓴다)
            S = torch.sparse_csr_tensor(self.crow, self.cols, torch.zeros_like(self.theta), (self.n, self.n))
            gv = torch.zeros_like(self.theta)
            for g, x in store:
                gv += torch.sparse.sampled_addmm(S, g.contiguous(), x.T.contiguous(), beta=0.0).values()
        else:
            gv = torch.zeros_like(self.theta)
            mps = self.theta.device.type == "mps"
            chunk = self.chunk if mps else max(self.chunk, 100_000_000 // store[0][0].shape[1])  # CUDA는 큰 묶음(약 400MB)
            for g, x in store:
                for i, s in enumerate(range(0, gv.shape[0], chunk)):
                    e = slice(s, s + chunk)
                    gv[e] += _edge_dot(g, x, self.rows[e], self.cols[e])
                    if mps and i % 8 == 7:
                        torch.mps.synchronize()  # 비동기로 쌓인 임시 버퍼를 풀어 메모리 폭증을 막는다
        store.clear()
        g_theta = gv * self.sign * torch.sign(self.theta.detach())
        if self.theta.grad is None:
            self.theta.grad = g_theta
        else:
            self.theta.grad += g_theta


class GRUNet(torch.nn.Module):
    def __init__(self, d_in, hidden, n_out):
        super().__init__()
        self.gru = torch.nn.GRU(d_in, hidden, batch_first=True)
        self.head = torch.nn.Linear(hidden, n_out)

    def forward(self, u):
        h, _ = self.gru(u)
        return self.head(h.mean(1))


def n_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def conn_param_count(c: dict, d_in: int, n_out: int) -> int:
    n = int(c["n"])
    return len(c["pre"]) + 2 * n + d_in * len(c["in_idx"]) + n * n_out + n_out


def gru_param_count(d_in: int, h: int, n_out: int) -> int:
    return 3 * (h * d_in + h * h + 2 * h) + h * n_out + n_out


def match_gru_hidden(target: int, d_in: int, n_out: int) -> int:
    a, b, c0 = 3, 3 * d_in + 6 + n_out, n_out - target
    h = int(round((-b + math.sqrt(b * b - 4 * a * c0)) / (2 * a)))
    return min((h - 1, h, h + 1), key=lambda k: abs(gru_param_count(d_in, k, n_out) - target))


def build_model(model: str, size: str, d_in: int, n_out: int, seed: int):
    """반환: (모델, 설명 dict)."""
    if model == "gru_free":
        h = int(size[1:])
        return GRUNet(d_in, h, n_out), {"hidden": h}
    c = load_circuit(size)
    if model == "gru_match":
        target = conn_param_count(c, d_in, n_out)
        h = match_gru_hidden(target, d_in, n_out)
        return GRUNet(d_in, h, n_out), {"hidden": h, "target_params": target}
    if model in ("conn", "rewire"):
        post, pre, w = circuit_weights(c, "rewire" if model == "rewire" else "connectome", seed)
        net = ConnectomeRNN(int(c["n"]), post, pre, w, c["in_idx"], d_in, n_out)
        return net, {"neurons": int(c["n"]), "edges": len(w), "input_neurons": len(c["in_idx"])}
    raise ValueError(model)
