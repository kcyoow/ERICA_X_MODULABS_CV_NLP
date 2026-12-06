"""llm_subs_sft.py를 Modal A100에서 돌린다(Recipe1MSubs 원래 모델 평가 / 학습 + 평가).

02_implementation/에서 실행한다.
  MODAL_PROFILE=<프로필 이름> modal run colab/modal_subs_sft.py --mode eval
  MODAL_PROFILE=<프로필 이름> modal run colab/modal_subs_sft.py --mode sft_eval
  (빠른 점검: --extra "--limit 20")
결과: results/subs/raw/beam_*.jsonl (로컬 전용)
sft_eval은 학습 직후 어댑터를 볼륨(five-taste-hf-cache)의 adapters/q35_4b_subsft에 저장한다.
저장한 어댑터로 다시 평가: --mode eval --extra "--adapter /root/.cache/huggingface/adapters/q35_4b_subsft --tag q35_4b_subsft"
Qwen3.5의 Gated DeltaNet을 빠른 커널로 돌리려고 flash-linear-attention(fla)을 넣는다(없으면 느린 PyTorch 경로).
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
    .add_local_file(HERE / "llm_subs_sft.py", "/root/llm_subs_sft.py")
    .add_local_file(ROOT / "data/processed/subs_train.jsonl", "/root/subs_train.jsonl")
    .add_local_file(ROOT / "data/processed/subs_val1000.jsonl", "/root/subs_val1000.jsonl")
    .add_local_file(ROOT / "data/processed/subs_testfull.jsonl", "/root/subs_testfull.jsonl")
)
hf_cache = modal.Volume.from_name("five-taste-hf-cache", create_if_missing=True)
app = modal.App("five-taste-subs-sft", image=image)


@app.function(gpu="A100", volumes={"/root/.cache/huggingface": hf_cache}, timeout=4 * 3600, cpu=4, memory=32768)
def run(mode: str, extra: list[str]) -> dict[str, str]:
    import subprocess
    save = ["--save", "/root/.cache/huggingface/adapters/q35_4b_subsft"] if mode == "sft_eval" else []
    try:
        r = subprocess.run(["python", "/root/llm_subs_sft.py", "--mode", mode, "--out", "/tmp/out", *save, *extra])
    finally:
        hf_cache.commit()  # 중간에 실패해도 저장한 어댑터는 남긴다
    out = Path("/tmp/out")
    files = {p.name: p.read_text() for p in out.iterdir() if p.is_file()} if out.exists() else {}
    files["_returncode"] = str(r.returncode)  # 실패해도 그때까지 만든 파일은 돌려받는다
    return files


@app.local_entrypoint()
def main(mode: str = "eval", extra: str = ""):
    files = run.remote(mode, extra.split())
    rc = files.pop("_returncode", "?")
    out = ROOT / "results/subs/raw"
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out / name).write_text(text)
        print("saved", out / name)
    if rc != "0":
        raise SystemExit(f"remote script failed (return code {rc})")
