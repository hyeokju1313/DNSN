#!/usr/bin/env python3
"""진단: 커넥톰에서 감각 입력이 '읽는 뉴런'까지 몇 단계 만에, 얼마나 닿는가

학습로그(4.3절)에서 ③ 커넥톰은 출력(하행·운동) 뉴런 상태가 재배선 망의 1/16 수준으로 거의 변하지 않았다.
가설: 실제 배선에서는 감각 뉴런 → 하행·운동 뉴런 경로가 길어서, 입력 8스텝 유지 동안 신호가 거의 도착하지 않는다.

측정 (실제 배선 vs 차수 보존 재배선: 연결마다 보내는 뉴런을 무작위로 섞어 각 뉴런의 입출력 연결 수 유지)
  1. 최단 단계 수: 감각 뉴런에서 각 목표 뉴런까지 BFS 단계 수 분포
  2. 신호 전달량: 입력 비율 정규화 행렬(뉴런별 입력 합 = 1)로 감각 뉴런에 1을 넣고
     t단계 후 목표 뉴런 활동 평균 (부호 무시, 선형)
목표: 하행 뉴런(DN), 운동 뉴런, 케년 세포(KC)
실행: DNSN .venv python (scipy)
출력: reports/propagation.json
"""
import os
import json
import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CNS = os.environ.get("CONNECTOME_DIR", os.path.join(ROOT, "data", "connectome"))   # neurons.parquet, edges_traced.npz
REP = os.path.join(ROOT, "reports")
STEPS = 12


def load():
    n = pd.read_parquet(os.path.join(CNS, "neurons.parquet"))
    z = np.load(os.path.join(CNS, "edges_traced.npz"))
    return n, z["pre"].astype(np.int64), z["post"].astype(np.int64), z["w"].astype(np.float32)


def matrix(pre, post, w, N):
    A = sp.csr_matrix((w, (post, pre)), shape=(N, N))      # 행 = 받는 뉴런
    A.sum_duplicates()
    s = np.asarray(A.sum(1)).ravel()
    s[s == 0] = 1
    return sp.diags(1 / s) @ A                               # 입력 비율 정규화


def bfs_hops(A, src, N):
    """A[post, pre] 이진 구조로 src에서의 최단 단계 수"""
    B = (A > 0).astype(np.float32).tocsr()
    hop = np.full(N, -1, int)
    hop[src] = 0
    front = np.zeros(N, np.float32)
    front[src] = 1
    for h in range(1, 30):
        nxt = (B @ front) > 0
        new = nxt & (hop < 0)
        if not new.any():
            break
        hop[new] = h
        front = new.astype(np.float32)
    return hop


def propagate(W, src, N, steps):
    x = np.zeros(N, np.float32)
    x[src] = 1
    out = []
    for _ in range(steps):
        x = W @ x
        out.append(x.copy())
    return out


def main():
    n, pre, post, w = load()
    N = len(n)
    sc = n.superclass.fillna("").values
    t = n.type.fillna("").values
    sensory = np.flatnonzero(pd.Series(sc).str.contains("sensory").values)
    targets = {"하행 뉴런(DN)": sc == "descending_neuron",
               "운동 뉴런": np.isin(sc, ["cb_motor", "vnc_motor"]),
               "케년 세포(KC)": pd.Series(t).str.match(r"^KC").values}
    rng = np.random.default_rng(0)
    res = {"n_sensory": int(len(sensory))}
    for name, p in [("실제 배선", pre), ("차수 보존 재배선", rng.permutation(pre))]:
        W = matrix(p, post, w, N)
        hop = bfs_hops(W, sensory, N)
        xs = propagate(W, sensory, N, STEPS)
        r = {}
        for tn, m in targets.items():
            h = hop[m]
            r[tn] = {"n": int(m.sum()),
                     "단계수_중앙값": float(np.median(h[h >= 0])) if (h >= 0).any() else None,
                     "8단계_안에_닿는_비율": round(float(((h >= 0) & (h <= 8)).mean()), 4),
                     "도달불가_비율": round(float((h < 0).mean()), 4),
                     "단계별_평균활동": [round(float(x[m].mean()), 6) for x in xs]}
        r["전체_평균활동"] = [round(float(x.mean()), 6) for x in xs]
        res[name] = r
        print(name, json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "단계별_평균활동"} if isinstance(v, dict) else v
                                 for k, v in r.items() if k != "전체_평균활동"}, ensure_ascii=False), flush=True)
    os.makedirs(REP, exist_ok=True)
    with open(os.path.join(REP, "propagation.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()


def discriminability():
    """입력 '차이'가 전달되는가: 감각 뉴런에 평균 0인 무작위 패턴 32개를 넣고
    t단계 후 목표 뉴런 활동의 RMS(패턴 차이 신호의 크기)를 입력 RMS(=1) 대비로 측정"""
    n, pre, post, w = load()
    N = len(n)
    sc = n.superclass.fillna("").values
    t = n.type.fillna("").values
    sensory = np.flatnonzero(pd.Series(sc).str.contains("sensory").values)
    targets = {"하행 뉴런(DN)": sc == "descending_neuron", "운동 뉴런": np.isin(sc, ["cb_motor", "vnc_motor"]),
               "케년 세포(KC)": pd.Series(t).str.match(r"^KC").values}
    rng = np.random.default_rng(0)
    X0 = np.zeros((N, 32), np.float32)
    X0[sensory] = rng.standard_normal((len(sensory), 32)).astype(np.float32)
    out = {}
    for name, p in [("실제 배선", pre), ("차수 보존 재배선", np.random.default_rng(0).permutation(pre))]:
        W = matrix(p, post, w, N)
        X = X0.copy()
        r = {k: [] for k in targets}
        for _ in range(STEPS):
            X = W @ X
            for k, m in targets.items():
                r[k].append(round(float(np.sqrt((X[m] ** 2).mean())), 5))
        out[name] = r
        print(name, {k: v[:8] for k, v in r.items()}, flush=True)
    path = os.path.join(REP, "propagation.json")
    res = json.load(open(path, encoding="utf-8"))
    res["패턴차이_RMS(입력=1)"] = out
    json.dump(res, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__" and os.environ.get("DISC"):
    discriminability()
