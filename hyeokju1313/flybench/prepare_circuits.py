"""커넥톰 회로 묶음 → bundle/circuits/{k1500,k10000,full}.npz

수컷 초파리 CNS(male CNS v1.0) 추적 뉴런 165,122개 중
- k1500, k10000: 연결 수(들어오고 나가는 연결 수 합)가 많은 뉴런 k개만 남긴 부분 회로 (Costi 등 2025 기준)
- full: 전체
에서 신경전달물질 부호를 아는 연결만 담는다. 저장 값은 원자료 그대로(시냅스 수, 시냅스 전 뉴런 부호)이고
정규화·재배선은 학습 때 같은 코드로 한다. 입력 뉴런(회로 뉴런의 20%, 시드 0)도 여기서 정해 둔다.

실행 (DNSN 가상환경, 커넥톰 원자료 필요):
  ../../.venv/bin/python prepare_circuits.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # DNSN/hyeokju1313 (flycns 공통 라이브러리)
from flycns.connectome import load_edges, load_neurons, neuron_signs, top_connected  # noqa: E402

SIZES = {"k1500": 1500, "k10000": 10000, "full": None}
INPUT_FRAC = 0.2


def main():
    neurons = load_neurons()
    n_all = len(neurons)
    pre, post, w = load_edges(neurons)
    sign = neuron_signs(neurons)
    for name, k in SIZES.items():
        keep = np.arange(n_all) if k is None else np.sort(top_connected(k))
        local = np.full(n_all, -1, dtype=np.int64)
        local[keep] = np.arange(len(keep))
        m = (local[pre] >= 0) & (local[post] >= 0) & (sign[pre] != 0)
        n = len(keep)
        rng = np.random.default_rng(0)
        in_idx = np.sort(rng.choice(n, int(round(INPUT_FRAC * n)), replace=False))
        out = HERE / "bundle" / "circuits" / f"{name}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, n=n, pre=local[pre[m]].astype(np.int32), post=local[post[m]].astype(np.int32),
                            syn=w[m].astype(np.float32), sign=sign[pre[m]].astype(np.int8),
                            in_idx=in_idx.astype(np.int32), body_id=neurons.bodyId.values[keep].astype(np.int64))
        print(f"{name}: 뉴런 {n:,}, 연결 {int(m.sum()):,}, 입력 뉴런 {len(in_idx):,} → {out} ({out.stat().st_size / 1e6:.1f} MB)",
              flush=True)


if __name__ == "__main__":
    main()
