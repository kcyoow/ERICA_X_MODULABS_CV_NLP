"""kernel_check.py를 기존 이미지와 fla 이미지에서 동시에 돌려 비교한다.

02_implementation/에서 실행한다.
  MODAL_PROFILE=<프로필 이름> modal run colab/modal_kernel_check.py
"""
from __future__ import annotations

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
P = ROOT / "data/processed"
PKGS = ["torch==2.14.1", "transformers==5.24.0", "peft==0.22.0", "accelerate==1.16.0", "pandas", "numpy", "huggingface_hub"]


def files(img):
    return (img.env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
            .add_local_file(HERE / "llm_taste.py", "/root/llm_taste.py")
            .add_local_file(HERE / "llm_subs_sft.py", "/root/llm_subs_sft.py")
            .add_local_file(HERE / "kernel_check.py", "/root/kernel_check.py")
            .add_local_file(P / "subs_train.jsonl", "/root/subs_train.jsonl")
            .add_local_file(P / "subs_testfull.jsonl", "/root/subs_testfull.jsonl"))


base_image = files(modal.Image.debian_slim(python_version="3.12").uv_pip_install(*PKGS))
fla_image = files(modal.Image.debian_slim(python_version="3.12").uv_pip_install(*PKGS, "flash-linear-attention"))
hf_cache = modal.Volume.from_name("five-taste-hf-cache", create_if_missing=True)
app = modal.App("five-taste-kernel-check")


def _run() -> str:
    import subprocess
    r = subprocess.run(["python", "/root/kernel_check.py"], capture_output=True, text=True)
    return "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "falling back" not in l or "chunk" in l or "recurrent" in l)[-5000:]


@app.function(image=base_image, gpu="A100", volumes={"/root/.cache/huggingface": hf_cache}, timeout=1800)
def run_base() -> str:
    return _run()


@app.function(image=fla_image, gpu="A100", volumes={"/root/.cache/huggingface": hf_cache}, timeout=1800)
def run_fla() -> str:
    return _run()


@app.local_entrypoint()
def main():
    a, b = run_base.spawn(), run_fla.spawn()
    print("=== base image (no fla)\n" + a.get())
    print("=== fla image\n" + b.get())
