"""taste_names.py를 Modal A100에서 돌린다(재정렬 실험용 재료 오미 점수). 가중치는 같은 HF 볼륨을 쓴다.

02_implementation/에서 실행한다.
  MODAL_PROFILE=<프로필 이름> modal run colab/modal_names.py
결과: results/subs/raw/name_tastes.json (로컬 전용)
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
    .add_local_file(HERE / "taste_names.py", "/root/taste_names.py")
    .add_local_file(ROOT / "data/processed/subs_names.json", "/root/subs_names.json")
    .add_local_file(ROOT / "data/processed/foods.csv", "/root/foods.csv")
)
hf_cache = modal.Volume.from_name("five-taste-hf-cache", create_if_missing=True)
app = modal.App("five-taste-names", image=image)


@app.function(gpu="A100", volumes={"/root/.cache/huggingface": hf_cache}, timeout=3600, cpu=4, memory=32768)
def run() -> str:
    import subprocess
    subprocess.run(["python", "/root/taste_names.py", "--out", "/tmp/out"], check=True)
    return Path("/tmp/out/name_tastes.json").read_text()


@app.local_entrypoint()
def main():
    text = run.remote()
    out = ROOT / "results/subs/raw"
    out.mkdir(parents=True, exist_ok=True)
    (out / "name_tastes.json").write_text(text)
    print(f"saved {out / 'name_tastes.json'}")
