"""llm_f2.py를 Modal에서 돌린다. 4B는 B 답 → F2 학습 → C 답, 27B는 A 답만.

02_implementation/에서 실행한다.
  MODAL_PROFILE=<프로필 이름> modal run colab/modal_f2.py --mode ft
  MODAL_PROFILE=<프로필 이름> modal run colab/modal_f2.py --model Qwen/Qwen3.8-27B --tag q38_27b --mode answer --gpu A100-80GB
결과: results/f2/raw/ (로컬 전용)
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
    .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file(HERE / "llm_taste.py", "/root/llm_taste.py")
    .add_local_file(HERE / "llm_f2.py", "/root/llm_f2.py")
    .add_local_file(HERE / "llm_subs.py", "/root/llm_subs.py")
    .add_local_file(ROOT / "data/processed/subs_test1000.jsonl", "/root/subs_test1000.jsonl")
    .add_local_file(ROOT / "data/processed/f2_train.jsonl", "/root/f2_train.jsonl")
    .add_local_file(ROOT / "data/processed/f2_test.jsonl", "/root/f2_test.jsonl")
)
hf_cache = modal.Volume.from_name("five-taste-hf-cache", create_if_missing=True)
app = modal.App("five-taste-f2", image=image)


def _run(model: str, tag: str, mode: str, bs: int, extra: list[str]) -> dict[str, str]:
    import subprocess
    subprocess.run(["python", "/root/llm_f2.py", "--model", model, "--tag", tag, "--mode", mode, "--bs", str(bs),
                    "--out", "/tmp/out", *extra], check=True)
    return {p.name: p.read_text() for p in Path("/tmp/out").iterdir()}


@app.function(gpu="A100", volumes={"/root/.cache/huggingface": hf_cache}, timeout=3 * 3600, cpu=4, memory=32768)
def run_a100(model: str, tag: str, mode: str, bs: int, extra: list[str]) -> dict[str, str]:
    return _run(model, tag, mode, bs, extra)


@app.function(gpu="A100-80GB", volumes={"/root/.cache/huggingface": hf_cache}, timeout=3 * 3600, cpu=4, memory=65536)
def run_a100_80(model: str, tag: str, mode: str, bs: int, extra: list[str]) -> dict[str, str]:
    return _run(model, tag, mode, bs, extra)


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3.5-4B", tag: str = "q35_4b", mode: str = "ft", gpu: str = "A100", bs: int = 32,
         extra: str = ""):
    fn = run_a100_80 if gpu == "A100-80GB" else run_a100
    files = fn.remote(model, tag, mode, bs, extra.split())
    out = ROOT / "results/f2/raw"
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out / name).write_text(text)
        print("saved", out / name)
