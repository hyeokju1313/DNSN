"""Kaggle 커널 본체 (flybench-code 데이터셋에 같이 올라간다).

smoke: 환경 기록 → 자체 점검(CUDA 희소 경로 포함) → 모델·크기별 속도·메모리 → 기준 run(Mac 결과와 대조용)
run:   JOBS의 train.py 인자 줄들을 GPU 2개(T4×2)에 나눠 순서대로 실행. 세션 상한 전에 새 작업을 멈춘다.
모든 출력은 /kaggle/working/out 아래에 남는다(로그, 결과 JSON, nvidia-smi 기록).
"""
import os
import signal
import subprocess
import sys
import threading
import time

PY = sys.executable
SESSION_LIMIT_H = float(os.environ.get("FLYBENCH_SESSION_H", "11.3"))  # 이 시간이 지나면 새 run을 시작하지 않는다
HARD_H = float(os.environ.get("FLYBENCH_HARD_H", "11.5"))  # 이 시각 10분 전에 도는 run도 체크포인트를 남기고 멈춘다
T_KERNEL = time.time()
DEV = os.environ.get("FLYBENCH_DEVICE", "cuda")  # Mac 리허설용
QUICK = os.environ.get("FLYBENCH_QUICK") == "1"


def sh(cmd, log, env=None, kill_at=None):
    """kill_at(유닉스 시각)까지 끝나지 않으면 프로세스 묶음을 통째로 죽인다. train.py는 마감 10분 전에 스스로 멈추므로
    이것은 학습 루프 밖에서 멈춘 run(컴파일·평가 중 멈춤 등)이 커널을 12시간까지 붙잡는 것을 막는 안전장치다."""
    print(f"$ {cmd}", flush=True)
    with open(log, "a") as f:
        f.write(f"\n$ {cmd}\n")
        f.flush()
        p = subprocess.Popen(["bash", "-lc", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True,
                             start_new_session=True)
        timer = None
        if kill_at is not None:
            def kill():
                print(f"마감이 지나도 끝나지 않아 강제 종료: {cmd}", flush=True)
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            timer = threading.Timer(max(0.0, kill_at - time.time()), kill)
            timer.daemon = True
            timer.start()
        for line in p.stdout:
            f.write(line)
            f.flush()
            if "배치 " not in line:  # 배치 진행 줄은 파일에만
                print(line, end="", flush=True)
        rc = p.wait()
        if timer is not None:
            timer.cancel()
        return rc


def capture_env(out):
    sh("date -u; nvidia-smi 2>/dev/null; nproc; free -g; df -h /kaggle/working; "
       f"{PY} -c \"import sys,torch,numpy,scipy,sklearn;print(sys.version);print('torch',torch.__version__,'cuda',torch.version.cuda,"
       "torch.cuda.device_count(),[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]);"
       "print('numpy',numpy.__version__,'scipy',scipy.__version__,'sklearn',sklearn.__version__)\"; "
       "cat /etc/os-release | head -2", os.path.join(out, "env.txt"))


def smi_trace(out):
    if DEV != "cuda":
        return subprocess.Popen(["sleep", "0"])
    f = open(os.path.join(out, "nvidia_smi_trace.csv"), "w")
    return subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu",
                             "--format=csv,noheader", "-lms", "5000"], stdout=f, stderr=subprocess.DEVNULL)


def smoke(out):
    log = os.path.join(out, "smoke.log")
    sh(f"{PY} -W ignore selftest.py --device {DEV}", log)
    if QUICK:
        sh(f"{PY} -W ignore -u train.py --task algae --model conn --sizes k1500 --folds 2025 --seeds 0 --lrs 1e-3 --device {DEV} "
           f"--out {os.path.join(out, 'results_smoke')}", log)
        return
    sh(f"{PY} -W ignore -u bench_speed.py --task vessel --device cuda --reps 3 "
       "--cases gru_free:h256,gru_match:k1500,conn:k1500,gru_match:k10000,conn:k10000,rewire:k10000,gru_match:full", log)
    for b in (32, 64, 128):
        sh(f"{PY} -W ignore -u bench_speed.py --task vessel --device cuda --reps 2 --batch {b} --cases conn:full", log)
    sh(f"{PY} -W ignore -u bench_speed.py --task algae --device cuda --reps 3 --cases conn:k1500,conn:k10000,gru_match:full,conn:full", log)
    res = os.path.join(out, "results_smoke")
    for m, z in (("gru_free", "h32"), ("gru_match", "k1500"), ("conn", "k1500"), ("rewire", "k1500")):
        sh(f"{PY} -W ignore -u train.py --task algae --model {m} --sizes {z} --folds 2025 --seeds 0 --lrs 1e-3 --out {res}", log)
    for m in ("gru_match", "conn", "rewire"):
        sh(f"{PY} -W ignore -u train.py --task vessel --model {m} --sizes k10000 --folds 0 --seeds 0 --lrs 1e-3 "
           f"--max_days 5 --max_days_test 20 --max_epochs 2 --out {res}", log)


def bench(out):
    log = os.path.join(out, "bench.log")
    sh(f"{PY} -W ignore selftest.py --device {DEV}", log)
    sh(f"{PY} -W ignore -u bench_speed.py --task vessel --device {DEV} --reps 3 --cases conn:k1500,conn:k10000,rewire:k10000", log)
    sh(f"{PY} -W ignore -u bench_speed.py --task vessel --device {DEV} --reps 2 --batch 128 --cases conn:full", log)
    sh(f"{PY} -W ignore -u bench_speed.py --task algae --device {DEV} --reps 3 --cases conn:k10000,conn:full", log)


def profile(out):
    log = os.path.join(out, "profile.log")
    sh(f"{PY} -W ignore selftest.py --device {DEV}", log)  # CUDA 기본 경로(fused) 기울기 검사 포함
    for mode in ("fused", "gather"):
        sh(f"FLYBENCH_SDDMM={mode} {PY} -W ignore -u bench_speed.py --task vessel --device {DEV} --reps 3 --batch 128 --profile "
           "--cases conn:full", log)
        sh(f"FLYBENCH_SDDMM={mode} {PY} -W ignore -u bench_speed.py --task algae --device {DEV} --reps 3 --profile "
           "--cases conn:full", log)


def restore_ckpts(res):
    """이전 커널 출력(kernel_sources)에 남은 체크포인트를 같은 상대 경로로 복사한다."""
    import glob
    import shutil
    n = 0
    if os.path.isdir("/kaggle/input"):  # a2에서 a1 체크포인트를 못 찾은 일이 있어 붙은 입력을 남긴다
        for d in sorted(os.listdir("/kaggle/input")):
            p = os.path.join("/kaggle/input", d)
            print(f"입력: {p} → {sorted(os.listdir(p))[:8] if os.path.isdir(p) else '파일'}", flush=True)
    found = glob.glob("/kaggle/input/**/*.ckpt.pt", recursive=True)
    print(f"찾은 체크포인트 {len(found)}개: {found}", flush=True)
    for f in found:
        if "/results/" not in f:
            continue
        rel = f.split("/results/", 1)[1]
        dst = os.path.join(res, rel)
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(f, dst)
            n += 1
    print(f"이어 돌릴 체크포인트 {n}개 복원", flush=True)


def run_jobs(jobs, out):
    lines = [j.strip() for j in jobs.splitlines() if j.strip() and not j.startswith("#")]
    t0 = time.time()
    res = os.path.join(out, "results")
    restore_ckpts(res)
    deadline = T_KERNEL + HARD_H * 3600
    queue = list(enumerate(lines))
    lock = threading.Lock()

    def worker(gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), FLYBENCH_DEADLINE=str(deadline))
        while True:
            with lock:
                if not queue:
                    return
                if (time.time() - t0) / 3600 > SESSION_LIMIT_H:
                    print(f"[GPU{gpu}] 세션 상한 근접, 남은 작업 {len(queue)}개는 다음 커널로", flush=True)
                    return
                i, line = queue.pop(0)
            print(f"[GPU{gpu}] 작업 {i + 1}/{len(lines)} 시작 (경과 {(time.time() - t0) / 3600:.2f}h): {line}", flush=True)
            rc = sh(f"{PY} -W ignore -u train.py {line} --out {res}", os.path.join(out, f"gpu{gpu}.log"), env=env,
                    kill_at=deadline)
            if rc == -signal.SIGKILL:
                print(f"[GPU{gpu}] 마감을 넘겨 강제 종료, 이 GPU는 여기서 멈춘다", flush=True)
                return
            if rc == 3:
                print(f"[GPU{gpu}] 세션 마감으로 중단(체크포인트 저장), 이 GPU는 여기서 멈춘다", flush=True)
                return

    import torch
    n = max(1, torch.cuda.device_count())
    ts = [threading.Thread(target=worker, args=(g,)) for g in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    print(f"끝: {(time.time() - t0) / 3600:.2f}h", flush=True)


def main(stage, jobs, out):
    os.makedirs(out, exist_ok=True)
    capture_env(out)
    tr = smi_trace(out)
    try:
        if stage == "smoke":
            smoke(out)
        elif stage == "bench":
            bench(out)
        elif stage == "profile":
            profile(out)
        elif stage == "run":
            run_jobs(jobs, out)
        else:
            raise SystemExit(f"알 수 없는 단계: {stage}")
    finally:
        tr.terminate()
