"""시연용 모델 학습 → demo/models/{model}_k1500_fold0_seed0.pt

fold 0 선박을 시연 입력(학습에 쓰지 않은 선박)으로 두고, 나머지 fold로 ② GRU와 ③ 커넥톰(k1500)을 학습해 가중치를 저장한다.
설정은 본 실험의 같은 run(fold 0, 시드 0, 검증 손실로 고른 학습률 1e-3, 최대 20 epoch, patience 3)과 같다.
train.run_one을 그대로 쓰고, 마지막 시험 예측에 쓰인 모델(최고 검증 epoch의 가중치)을 저장한다.
끝나면 이번 run의 시험 지표를 본 실험의 같은 run과 나란히 출력한다(재현 확인. 장치가 다르면 소수점 아래가 조금 다를 수 있다).

실행(flybench 폴더에서): ../../.venv/bin/python demo/train_demo.py [--device auto|cpu|mps|cuda]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
FB = HERE.parent
sys.path.insert(0, str(FB))
import train as T  # noqa: E402
from fblib import pick_device  # noqa: E402
from tasks import VesselTask  # noqa: E402

FOLD, SEED, LR, SIZE = 0, 0, 1e-3, "k1500"


def reference_run(model):
    pat = f"vessel/days5_test20/{model}/{SIZE}/lr{LR:g}/fold{FOLD}_seed{SEED}.json"
    hits = sorted(glob.glob(str(FB / "results" / pat)) + glob.glob(str(FB / "kaggle" / "outputs" / "*" / "out" / "results" / pat)))
    return json.loads(Path(hits[0]).read_text()) if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--models", default="gru_match,conn")
    a = ap.parse_args()
    device = pick_device(a.device)
    d = T.DEFAULTS["vessel"]
    args = argparse.Namespace(wd=1e-4, batch=0, accum=1, max_epochs=d["max_epochs"], patience=d["patience"], max_days=5, max_days_test=20)
    task = VesselTask(max_days=5, max_days_test=20)
    (HERE / "models").mkdir(exist_ok=True)
    orig = T.predict
    for m in a.models.split(","):
        holder = {}

        def spy(model, task_, idx, device_, bs):
            holder["model"] = model
            return orig(model, task_, idx, device_, bs)

        out_json = HERE / "runs" / f"{m}_{SIZE}_fold{FOLD}_seed{SEED}.json"
        if out_json.exists():
            out_json.unlink()
        T.predict = spy
        try:
            T.run_one(task, args, m, SIZE, FOLD, SEED, LR, device, out_json)
        finally:
            T.predict = orig
        torch.save({"model": m, "size": SIZE, "fold": FOLD, "seed": SEED, "lr": LR, "device": str(device),
                    "state": T.params_only(holder["model"])}, HERE / "models" / f"{m}_{SIZE}_fold{FOLD}_seed{SEED}.pt")
        new, ref = json.loads(out_json.read_text()), reference_run(m)
        print(f"[{m}] 저장 demo/models/{m}_{SIZE}_fold{FOLD}_seed{SEED}.pt")
        for k in ("acc", "macro_f1"):
            print(f"  시험 {k}: 이번 {new['test'][k]:.4f} / 본 실험 {ref['test'][k]:.4f}" if ref else f"  시험 {k}: 이번 {new['test'][k]:.4f}")
        if ref:
            print(f"  최고 epoch: 이번 {new['best_epoch']} / 본 실험 {ref['best_epoch']}, 검증 손실 {new['val_loss']:.4f} / {ref['val_loss']:.4f}"
                  f" (본 실험 장치 {ref['env'].get('gpu', ref['env'].get('device'))}, 이번 {device})")


if __name__ == "__main__":
    main()
