"""재료 이름의 오미 점수를 B(원래 Qwen3.5-4B, 프롬프트)와 C(학습 식품 전체로 LoRA 학습한 같은 모델)로 매긴다.

재정렬 실험(src/subs_rerank.py)에 쓴다. 입력은 'Food: 이름' 한 줄뿐이다(식품군 등은 모른다).
C의 학습 설정은 E2-F1과 같다(foods 학습 세트 전체, r=16, lr 2e-4, 3 에폭, 실효 배치 16).
usage: python taste_names.py --model Qwen/Qwen3.5-4B --names /root/subs_names.json --foods /root/foods.csv --out /tmp/out
출력: {out}/name_tastes.json  {이름: {"B": [단, 신, 쓴, 감칠, 짠], "C": [...]}}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_taste import SYSTEM, finetune, generate, load, log, parse, render  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--names", default="/root/subs_names.json")
    ap.add_argument("--foods", default="/root/foods.csv")
    ap.add_argument("--out", default="/tmp/out")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--train_bs", type=int, default=16)
    ap.add_argument("--micro_bs", type=int, default=8)
    ap.add_argument("--grad_ckpt", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    names = json.load(open(args.names))
    foods = pd.read_csv(args.foods)
    train = foods[foods["split"] == "train"]
    tok, model = load(args.model)
    prompts = [render(tok, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Food: {n}"}]) for n in names]
    tb = generate(tok, model, prompts, args.bs)
    log("B scored", len(tb), "example:", repr(tb[0])[:100])
    pm = finetune(tok, model, train, args, seed=0)
    tc = generate(tok, pm, prompts, args.bs)
    log("C scored", len(tc), "example:", repr(tc[0])[:100])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {n: {"B": parse(a), "C": parse(c)} for n, a, c in zip(names, tb, tc)}
    (out / "name_tastes.json").write_text(json.dumps(res, ensure_ascii=False))
    log("saved", len(res))


if __name__ == "__main__":
    main()
