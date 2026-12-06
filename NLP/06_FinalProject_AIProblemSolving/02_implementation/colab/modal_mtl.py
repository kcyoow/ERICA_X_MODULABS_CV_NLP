"""llm_mtl.py를 Modal A100에서 돌린다. 어댑터는 볼륨(five-taste-hf-cache)의 adapters/q35_4b_mtl에 저장한다.

02_implementation/에서 실행한다.
  MODAL_PROFILE=<프로필 이름> modal run colab/modal_mtl.py
결과: results/subs/raw/beam_q35_4b_mtl.jsonl, results/f2/raw/f2_q35_4b_mtl.jsonl, results/e1/preds_llm_q35_4b_mtl.csv
저장한 어댑터로 평가만 다시: --extra "--adapter /root/.cache/huggingface/adapters/q35_4b_mtl"
Qwen3.5의 Gated DeltaNet을 빠른 커널로 돌리려고 flash-linear-attention(fla)을 넣는다(없으면 느린 PyTorch 경로).
"""
from __future__ import annotations

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
P = ROOT / "data/processed"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.14.1", "transformers==5.24.0", "peft==0.22.0", "accelerate==1.16.0",
                    "pandas", "numpy", "huggingface_hub", "flash-linear-attention==0.6.1")
    .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file(HERE / "llm_taste.py", "/root/llm_taste.py")
    .add_local_file(HERE / "llm_f2.py", "/root/llm_f2.py")
    .add_local_file(HERE / "llm_subs_sft.py", "/root/llm_subs_sft.py")
    .add_local_file(HERE / "llm_mtl.py", "/root/llm_mtl.py")
    .add_local_file(P / "subs_train.jsonl", "/root/subs_train.jsonl")
    .add_local_file(P / "subs_testfull.jsonl", "/root/subs_testfull.jsonl")
    .add_local_file(P / "f2_train.jsonl", "/root/f2_train.jsonl")
    .add_local_file(P / "f2_test.jsonl", "/root/f2_test.jsonl")
    .add_local_file(P / "foods.csv", "/root/foods.csv")
)
hf_cache = modal.Volume.from_name("five-taste-hf-cache", create_if_missing=True)
app = modal.App("five-taste-mtl", image=image)


@app.function(gpu="A100", volumes={"/root/.cache/huggingface": hf_cache}, timeout=5 * 3600, cpu=4, memory=32768)
def run(extra: list[str]) -> dict[str, str]:
    import subprocess
    try:
        r = subprocess.run(["python", "/root/llm_mtl.py", "--out", "/tmp/out",
                            "--save", "/root/.cache/huggingface/adapters/q35_4b_mtl", *extra])
    finally:
        hf_cache.commit()  # 중간에 실패해도 저장한 어댑터는 남긴다
    out = Path("/tmp/out")
    files = {p.name: p.read_text() for p in out.iterdir() if p.is_file()} if out.exists() else {}
    files["_returncode"] = str(r.returncode)  # 실패해도 그때까지 만든 파일은 돌려받는다
    return files


@app.local_entrypoint()
def main(extra: str = ""):
    files = run.remote(extra.split())
    rc = files.pop("_returncode", "?")
    dest = {"beam_": ROOT / "results/subs/raw", "f2_": ROOT / "results/f2/raw", "preds_": ROOT / "results/e1"}
    for name, text in files.items():
        d = next(v for k, v in dest.items() if name.startswith(k))
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(text)
        print("saved", d / name)
    if rc != "0":
        raise SystemExit(f"remote script failed (return code {rc})")
