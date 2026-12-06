"""Modal에서 llm_taste.py를 돌린다 (Colab에서 A100을 못 잡을 때). 접기마다 컨테이너 하나씩 병렬로 띄운다.

02_implementation/에서 실행한다. 프로필은 환경 변수로 고른다(기본 프로필은 바꾸지 않는다).
  MODAL_PROFILE=<프로필 이름> modal run colab/modal_taste.py --modes zs,fs --no-per-fold
  MODAL_PROFILE=<프로필 이름> modal run colab/modal_taste.py --modes ft
  MODAL_PROFILE=<프로필 이름> modal run colab/modal_taste.py --model Qwen/Qwen3.8-27B --tag q38_27b \
      --modes zs,fs --no-per-fold --gpu A100-80GB
결과: results/e1/modal/{tag}/job{번호}/ 아래에 preds_*.csv, raw_*.jsonl
"""
from __future__ import annotations

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
APP_NAME = "five-taste-llm"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.14.1", "transformers==5.24.0", "peft==0.22.0", "accelerate==1.16.0",
                    "pandas", "numpy", "huggingface_hub")
    .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_XET_HIGH_PERFORMANCE": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file(HERE / "llm_taste.py", "/root/llm_taste.py")
    .add_local_file(ROOT / "data/processed/foods.csv", "/root/foods.csv")
)
hf_cache = modal.Volume.from_name("five-taste-hf-cache", create_if_missing=True)
app = modal.App(APP_NAME, image=image)


@app.function(volumes={"/root/.cache/huggingface": hf_cache}, timeout=3600, cpu=4, memory=16384)
def download(model: str) -> str:
    """가중치를 볼륨에 한 번만 받아 둔다(병렬 컨테이너가 같은 파일을 동시에 쓰지 않게)."""
    from huggingface_hub import snapshot_download
    path = snapshot_download(model)
    hf_cache.commit()
    return path


def _run(model: str, tag: str, modes: str, folds: str, extra: list[str]) -> dict[str, str]:
    import subprocess
    out = Path("/tmp/out")
    out.mkdir(parents=True, exist_ok=True)
    cmd = ["python", "/root/llm_taste.py", "--model", model, "--tag", tag, "--modes", modes, "--folds", folds,
           "--data", "/root/foods.csv", "--out", str(out), *extra]
    print("run:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return {p.name: p.read_text() for p in sorted(out.iterdir()) if p.is_file()}


@app.function(gpu="A100", volumes={"/root/.cache/huggingface": hf_cache}, timeout=3 * 3600, cpu=4, memory=32768)
def run_a100(model: str, tag: str, modes: str, folds: str, extra: list[str]) -> dict[str, str]:
    return _run(model, tag, modes, folds, extra)


@app.function(gpu="A100-80GB", volumes={"/root/.cache/huggingface": hf_cache}, timeout=3 * 3600, cpu=4, memory=65536)
def run_a100_80(model: str, tag: str, modes: str, folds: str, extra: list[str]) -> dict[str, str]:
    return _run(model, tag, modes, folds, extra)


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3.5-4B", tag: str = "q35_4b", modes: str = "ft", folds: str = "0,1,2,3,4",
         per_fold: bool = True, gpu: str = "A100", extra: str = "--micro_bs 8 --grad_ckpt 1 --bs 64"):
    print("download:", download.remote(model))
    fn = run_a100_80 if gpu == "A100-80GB" else run_a100
    extra_list = extra.split()
    jobs = [(model, tag, modes, k, extra_list) for k in folds.split(",")] if per_fold else [(model, tag, modes, folds, extra_list)]
    base = ROOT / "results/e1/modal" / tag
    for i, files in enumerate(fn.starmap(jobs, return_exceptions=True)):  # 한 컨테이너가 실패해도 나머지는 계속
        if isinstance(files, BaseException):
            print(f"job {i} failed: {files!r}"[:500])
            continue
        d = base / f"job{i}_{modes.replace(',', '-')}"
        d.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (d / name).write_text(text)
        print(f"saved {len(files)} files to {d}")
