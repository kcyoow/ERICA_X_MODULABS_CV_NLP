"""taste_probe_feats.py를 Modal A100에서 돌려 오미 선형 프로브용 벡터를 받는다(원래 4B, 학습 없음).

02_implementation/에서 실행한다.
  MODAL_PROFILE=<프로필 이름> modal run colab/modal_probe.py
결과: results/e1/raw/probe_feats_q35_4b.npz (로컬 전용, git 제외)
"""
from __future__ import annotations

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.14.1", "transformers==5.24.0", "peft==0.22.0", "accelerate==1.16.0",
                    "pandas", "numpy", "huggingface_hub", "flash-linear-attention==0.6.1")
    .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file(HERE / "llm_taste.py", "/root/llm_taste.py")
    .add_local_file(HERE / "taste_probe_feats.py", "/root/taste_probe_feats.py")
    .add_local_file(ROOT / "data/processed/foods.csv", "/root/foods.csv")
)
hf_cache = modal.Volume.from_name("five-taste-hf-cache", create_if_missing=True)
app = modal.App("five-taste-probe", image=image)


@app.function(gpu="A100", volumes={"/root/.cache/huggingface": hf_cache}, timeout=1800)
def run() -> bytes:
    import subprocess
    subprocess.run(["python", "/root/taste_probe_feats.py", "--data", "/root/foods.csv", "--out", "/tmp/feats.npz"],
                   check=True)
    return Path("/tmp/feats.npz").read_bytes()


@app.local_entrypoint()
def main():
    data = run.remote()
    out = ROOT / "results/e1/raw/probe_feats_q35_4b.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    print("saved", out, f"{len(data) / 1e6:.1f} MB")
