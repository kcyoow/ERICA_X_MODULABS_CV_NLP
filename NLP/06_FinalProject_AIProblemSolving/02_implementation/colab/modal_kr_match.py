"""kr_match.py를 Modal A100 80 GB에서 돌린다(Qwen3.8-27B, 같은 HF 볼륨).

02_implementation/에서 실행한다.
  MODAL_PROFILE=<프로필 이름> modal run colab/modal_kr_match.py
결과: data/processed/kr_match.json (로컬 전용)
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
    .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1"})
    .add_local_file(HERE / "llm_taste.py", "/root/llm_taste.py")
    .add_local_file(HERE / "kr_match.py", "/root/kr_match.py")
    .add_local_file(ROOT / "data/processed/kr_names.json", "/root/kr_names.json")
    .add_local_file(ROOT / "data/processed/kfct_names.json", "/root/kfct_names.json")
)
hf_cache = modal.Volume.from_name("five-taste-hf-cache", create_if_missing=True)
app = modal.App("five-taste-kr-match", image=image)


@app.function(gpu="A100-80GB", volumes={"/root/.cache/huggingface": hf_cache}, timeout=3600, cpu=4, memory=65536)
def run() -> str:
    import subprocess
    subprocess.run(["python", "/root/kr_match.py", "--out", "/tmp/out"], check=True)
    return Path("/tmp/out/kr_match.json").read_text()


@app.local_entrypoint()
def main():
    text = run.remote()
    (ROOT / "data/processed/kr_match.json").write_text(text)
    print("saved data/processed/kr_match.json")
