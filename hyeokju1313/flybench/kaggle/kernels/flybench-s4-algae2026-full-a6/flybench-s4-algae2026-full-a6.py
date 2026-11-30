STAGE = 'run'
JOBS = '# 2026-11-16 녹조 대회 2026 분할(fold 2026) 전체 회로 ②③④, 시드 3 × 학습률 3\n--task algae --model conn --sizes full --folds 2026 --seeds 0 --lrs 1e-3\n--task algae --model rewire --sizes full --folds 2026 --seeds 0 --lrs 1e-3\n--task algae --model gru_match --sizes full --folds 2026 --seeds 0 --lrs 1e-3\n--task algae --model conn --sizes full --folds 2026 --seeds 0 --lrs 3e-4\n--task algae --model rewire --sizes full --folds 2026 --seeds 0 --lrs 3e-4\n--task algae --model gru_match --sizes full --folds 2026 --seeds 0 --lrs 3e-4\n--task algae --model conn --sizes full --folds 2026 --seeds 0 --lrs 1e-4\n--task algae --model rewire --sizes full --folds 2026 --seeds 0 --lrs 1e-4\n--task algae --model gru_match --sizes full --folds 2026 --seeds 0 --lrs 1e-4\n--task algae --model conn --sizes full --folds 2026 --seeds 1 --lrs 1e-3\n--task algae --model rewire --sizes full --folds 2026 --seeds 1 --lrs 1e-3\n--task algae --model gru_match --sizes full --folds 2026 --seeds 1 --lrs 1e-3\n--task algae --model conn --sizes full --folds 2026 --seeds 1 --lrs 3e-4\n--task algae --model rewire --sizes full --folds 2026 --seeds 1 --lrs 3e-4\n--task algae --model gru_match --sizes full --folds 2026 --seeds 1 --lrs 3e-4\n--task algae --model conn --sizes full --folds 2026 --seeds 1 --lrs 1e-4\n--task algae --model rewire --sizes full --folds 2026 --seeds 1 --lrs 1e-4\n--task algae --model gru_match --sizes full --folds 2026 --seeds 1 --lrs 1e-4\n--task algae --model conn --sizes full --folds 2026 --seeds 2 --lrs 1e-3\n--task algae --model rewire --sizes full --folds 2026 --seeds 2 --lrs 1e-3\n--task algae --model gru_match --sizes full --folds 2026 --seeds 2 --lrs 1e-3\n--task algae --model conn --sizes full --folds 2026 --seeds 2 --lrs 3e-4\n--task algae --model rewire --sizes full --folds 2026 --seeds 2 --lrs 3e-4\n--task algae --model gru_match --sizes full --folds 2026 --seeds 2 --lrs 3e-4\n--task algae --model conn --sizes full --folds 2026 --seeds 2 --lrs 1e-4\n--task algae --model rewire --sizes full --folds 2026 --seeds 2 --lrs 1e-4\n--task algae --model gru_match --sizes full --folds 2026 --seeds 2 --lrs 1e-4\n'
import os
os.environ["FLYBENCH_SESSION_H"] = "10.8"
os.environ["FLYBENCH_HARD_H"] = "11.5"

# ↑ STAGE, JOBS는 make_kaggle.py가 채운다. 아래는 모든 커널에 공통인 시작 부분.
import glob
import os
import shutil
import sys

W = os.environ.get("KAGGLE_WORKING", "/kaggle/working")
INPUT = os.environ.get("KAGGLE_INPUT", "/kaggle/input")


def find(name):
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    if not hits:
        raise SystemExit(f"입력 파일을 찾지 못함: {name}")
    return hits[0]


fb = os.path.join(W, "flybench")
shutil.copytree(os.path.dirname(find("kernel_main.py")), fb, dirs_exist_ok=True)
bundle = os.path.join(W, "bundle")
os.makedirs(os.path.join(bundle, "circuits"), exist_ok=True)
for n in ("vessel.npz", "algae.npz"):
    dst = os.path.join(bundle, n)
    if not os.path.exists(dst):
        os.symlink(find(n), dst)
for k in ("k1500", "k10000", "full"):
    dst = os.path.join(bundle, "circuits", f"{k}.npz")
    if not os.path.exists(dst):
        os.symlink(find(f"{k}.npz"), dst)
os.environ["FLYBENCH_BUNDLE"] = bundle
sys.path.insert(0, fb)
os.chdir(fb)
import kernel_main  # noqa: E402

kernel_main.main(STAGE, JOBS, out=os.path.join(W, "out"))  # noqa: F821
