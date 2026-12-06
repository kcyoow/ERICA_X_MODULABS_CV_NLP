"""Recipe1MSubs 평가를 Modal에서 돌린다(llm_subs.py). 모델 가중치는 modal_taste.py와 같은 볼륨을 쓴다.

02_implementation/에서 실행한다.
  MODAL_PROFILE=<프로필 이름> modal run colab/modal_subs.py --model Qwen/Qwen3.5-4B --tag q35_4b
  MODAL_PROFILE=<프로필 이름> modal run colab/modal_subs.py --model Qwen/Qwen3.8-27B --tag q38_27b --gpu A100-80GB
결과: results/subs/raw/subs_{tag}.jsonl (로컬 전용)
"""
from __future__ import annotations

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.14.1", "transformers==5.24.0", "peft==0.22.0", "accelerate==1.16.0",
                    "pandas", "numpy", "huggingface_hub")
    .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(HERE / "llm_taste.py", "/root/llm_taste.py")
    .add_local_file(HERE / "llm_subs.py", "/root/llm_subs.py")
    .add_local_file(ROOT / "data/processed/subs_test1000.jsonl", "/root/subs_test1000.jsonl")
)
hf_cache = modal.Volume.from_name("five-taste-hf-cache", create_if_missing=True)
app = modal.App("five-taste-subs", image=image)


def _run(model: str, tag: str, bs: int) -> str:
    import subprocess
    subprocess.run(["python", "/root/llm_subs.py", "--model", model, "--tag", tag, "--bs", str(bs),
                    "--data", "/root/subs_test1000.jsonl", "--out", "/tmp/out"], check=True)
    return Path(f"/tmp/out/subs_{tag}.jsonl").read_text()


@app.function(gpu="A100", volumes={"/root/.cache/huggingface": hf_cache}, timeout=3600, cpu=4, memory=32768)
def run_a100(model: str, tag: str, bs: int) -> str:
    return _run(model, tag, bs)


@app.function(gpu="A100-80GB", volumes={"/root/.cache/huggingface": hf_cache}, timeout=3600, cpu=4, memory=65536)
def run_a100_80(model: str, tag: str, bs: int) -> str:
    return _run(model, tag, bs)


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3.5-4B", tag: str = "q35_4b", gpu: str = "A100", bs: int = 64):
    fn = run_a100_80 if gpu == "A100-80GB" else run_a100
    text = fn.remote(model, tag, bs)
    out = ROOT / "results/subs/raw"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"subs_{tag}.jsonl").write_text(text)
    print(f"saved {out / f'subs_{tag}.jsonl'}")
