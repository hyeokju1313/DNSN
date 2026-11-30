STAGE = 'run'
JOBS = '--task algae --model conn --sizes k10000 --folds 2019 --seeds 0,1,2\n--task algae --model rewire --sizes k10000 --folds 2019 --seeds 0,1,2\n--task algae --model conn --sizes k10000 --folds 2020 --seeds 0,1,2\n--task algae --model rewire --sizes k10000 --folds 2020 --seeds 0,1,2\n--task algae --model conn --sizes k10000 --folds 2021 --seeds 0,1,2\n--task algae --model rewire --sizes k10000 --folds 2021 --seeds 0,1,2\n--task algae --model conn --sizes k10000 --folds 2022 --seeds 0,1,2\n--task algae --model rewire --sizes k10000 --folds 2022 --seeds 0,1,2\n--task algae --model conn --sizes k10000 --folds 2023 --seeds 0,1,2\n--task algae --model rewire --sizes k10000 --folds 2023 --seeds 0,1,2\n--task algae --model conn --sizes k10000 --folds 2024 --seeds 0,1,2\n--task algae --model rewire --sizes k10000 --folds 2024 --seeds 0,1,2\n--task algae --model conn --sizes k10000 --folds 2025 --seeds 0,1,2\n--task algae --model rewire --sizes k10000 --folds 2025 --seeds 0,1,2\n--task vessel --model conn --sizes k1500 --folds 0 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task vessel --model rewire --sizes k1500 --folds 0 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task vessel --model conn --sizes k1500 --folds 1 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task vessel --model rewire --sizes k1500 --folds 1 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task vessel --model conn --sizes k1500 --folds 2 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task vessel --model rewire --sizes k1500 --folds 2 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task vessel --model conn --sizes k1500 --folds 3 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task vessel --model rewire --sizes k1500 --folds 3 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task vessel --model conn --sizes k1500 --folds 4 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task vessel --model rewire --sizes k1500 --folds 4 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task algae --model gru_match --sizes k1500,k10000 --folds 2019 --seeds 0,1,2\n--task algae --model conn --sizes k1500 --folds 2019 --seeds 0,1,2\n--task algae --model rewire --sizes k1500 --folds 2019 --seeds 0,1,2\n--task algae --model gru_free --sizes h32,h64,h128,h256 --folds 2019 --seeds 0,1,2\n--task algae --model gru_match --sizes k1500,k10000 --folds 2020 --seeds 0,1,2\n--task algae --model conn --sizes k1500 --folds 2020 --seeds 0,1,2\n--task algae --model rewire --sizes k1500 --folds 2020 --seeds 0,1,2\n--task algae --model gru_free --sizes h32,h64,h128,h256 --folds 2020 --seeds 0,1,2\n--task algae --model gru_match --sizes k1500,k10000 --folds 2021 --seeds 0,1,2\n--task algae --model conn --sizes k1500 --folds 2021 --seeds 0,1,2\n--task algae --model rewire --sizes k1500 --folds 2021 --seeds 0,1,2\n--task algae --model gru_free --sizes h32,h64,h128,h256 --folds 2021 --seeds 0,1,2\n--task algae --model gru_match --sizes k1500,k10000 --folds 2022 --seeds 0,1,2\n--task algae --model conn --sizes k1500 --folds 2022 --seeds 0,1,2\n--task algae --model rewire --sizes k1500 --folds 2022 --seeds 0,1,2\n--task algae --model gru_free --sizes h32,h64,h128,h256 --folds 2022 --seeds 0,1,2\n--task algae --model gru_match --sizes k1500,k10000 --folds 2023 --seeds 0,1,2\n--task algae --model conn --sizes k1500 --folds 2023 --seeds 0,1,2\n--task algae --model rewire --sizes k1500 --folds 2023 --seeds 0,1,2\n--task algae --model gru_free --sizes h32,h64,h128,h256 --folds 2023 --seeds 0,1,2\n--task algae --model gru_match --sizes k1500,k10000 --folds 2024 --seeds 0,1,2\n--task algae --model conn --sizes k1500 --folds 2024 --seeds 0,1,2\n--task algae --model rewire --sizes k1500 --folds 2024 --seeds 0,1,2\n--task algae --model gru_free --sizes h32,h64,h128,h256 --folds 2024 --seeds 0,1,2\n--task algae --model gru_match --sizes k1500,k10000 --folds 2025 --seeds 0,1,2\n--task algae --model conn --sizes k1500 --folds 2025 --seeds 0,1,2\n--task algae --model rewire --sizes k1500 --folds 2025 --seeds 0,1,2\n--task algae --model gru_free --sizes h32,h64,h128,h256 --folds 2025 --seeds 0,1,2\n--task vessel --model gru_match --sizes k1500,k10000 --folds 0 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task vessel --model gru_free --sizes h32,h64,h128,h256 --folds 0 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task vessel --model gru_match --sizes k1500,k10000 --folds 1 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task vessel --model gru_free --sizes h32,h64,h128,h256 --folds 1 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task vessel --model gru_match --sizes k1500,k10000 --folds 2 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task vessel --model gru_free --sizes h32,h64,h128,h256 --folds 2 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task vessel --model gru_match --sizes k1500,k10000 --folds 3 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task vessel --model gru_free --sizes h32,h64,h128,h256 --folds 3 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task vessel --model gru_match --sizes k1500,k10000 --folds 4 --seeds 0,1,2 --max_days 5 --max_days_test 20\n--task vessel --model gru_free --sizes h32,h64,h128,h256 --folds 4 --seeds 0,1,2 --max_days 5 --max_days_test 20\n'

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
