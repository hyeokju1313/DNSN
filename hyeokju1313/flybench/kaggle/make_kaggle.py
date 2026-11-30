"""Kaggle 업로드 폴더와 커널 폴더를 만든다(Mac에서 실행).

- upload/data: 입력 묶음(평평하게): vessel.npz, algae.npz, k1500.npz, k10000.npz, full.npz → 데이터셋 flybench-data (비공개)
- upload/code: 벤치마크 코드 *.py → 데이터셋 flybench-code (비공개)
- kernels/<이름>: 커널 스크립트 + kernel-metadata.json (T4, 인터넷 끔)

실행: python kaggle/make_kaggle.py <커널이름> <단계> [--docker sha256:...]
  단계: smoke (자체 점검·속도·기준 run) | run:<작업목록 파일> (작업목록의 train.py 명령들을 GPU 2개에 나눠 실행)
"""
import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
FB = HERE.parent
OWNER = "hyeokju1313"  # --owner로 바꾼다
CODE = ["fblib.py", "tasks.py", "train.py", "bench_speed.py", "selftest.py", "report.py"]


def write_meta(d: Path, slug: str, title: str, owner: str):
    (d / "dataset-metadata.json").write_text(json.dumps(
        {"title": title, "id": f"{owner}/{slug}", "licenses": [{"name": "other"}]}, ensure_ascii=False, indent=1))


def make_uploads(owner: str):
    data = HERE / "upload" / "data"
    data.mkdir(parents=True, exist_ok=True)
    for src, name in [(FB / "bundle" / "vessel.npz", "vessel.npz"), (FB / "bundle" / "algae.npz", "algae.npz")] + \
            [(FB / "bundle" / "circuits" / f"{k}.npz", f"{k}.npz") for k in ("k1500", "k10000", "full")]:
        dst = data / name
        if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
            shutil.copy2(src, dst)
    write_meta(data, "flybench-data", "flybench-data", owner)
    code = HERE / "upload" / "code"
    code.mkdir(parents=True, exist_ok=True)
    for f in CODE:
        if (FB / f).exists():
            shutil.copy2(FB / f, code / f)
    shutil.copy2(HERE / "kernel_main.py", code / "kernel_main.py")
    write_meta(code, "flybench-code", "flybench-code", owner)


def make_kernel(name: str, stage: str, docker: str | None, jobs_file: str | None, owner: str, session_h: float,
                resume_from: list[str], hard_h: float):
    d = HERE / "kernels" / name
    d.mkdir(parents=True, exist_ok=True)
    stub = (f'STAGE = {stage!r}\nJOBS = {(Path(jobs_file).read_text() if jobs_file else "")!r}\n'
            f'import os\nos.environ["FLYBENCH_SESSION_H"] = "{session_h}"\nos.environ["FLYBENCH_HARD_H"] = "{hard_h}"\n'
            + (HERE / "kernel_stub.py").read_text())
    (d / f"{name}.py").write_text(stub)
    meta = {"id": f"{owner}/{name}", "title": name, "code_file": f"{name}.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": [f"{owner}/flybench-data", f"{owner}/flybench-code"],
            "kernel_sources": [f"{owner}/{k}" for k in resume_from], "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
    if docker:
        meta["docker_image"] = docker
    (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"커널 폴더: {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("stage")
    ap.add_argument("--docker", default=None)
    ap.add_argument("--owner", default=OWNER)
    ap.add_argument("--resume_from", default="", help="체크포인트를 이어받을 이전 커널 이름들(쉼표)")
    ap.add_argument("--hard_h", type=float, default=11.5, help="이 시간 10분 전에 도는 run도 체크포인트를 남기고 멈춘다(남은 할당량보다 짧게)")
    ap.add_argument("--session_h", type=float, default=10.8, help="이 시간이 지나면 새 run을 시작하지 않는다(가장 긴 run 시간만큼 12시간보다 짧게)")
    a = ap.parse_args()
    make_uploads(a.owner)
    jobs = a.stage.split(":", 1)[1] if a.stage.startswith("run:") else None
    make_kernel(a.name, a.stage.split(":")[0], a.docker, jobs, a.owner, a.session_h, [k for k in a.resume_from.split(",") if k], a.hard_h)


if __name__ == "__main__":
    main()
