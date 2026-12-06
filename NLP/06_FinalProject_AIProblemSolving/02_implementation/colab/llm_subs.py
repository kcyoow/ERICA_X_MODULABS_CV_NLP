"""Recipe1MSubs 재료 대체 평가(zero-shot): LLM이 대체 후보 10개를 순서대로 쓰게 한다.

모델 불러오기·채팅 틀·생성은 llm_taste.py의 함수를 그대로 쓴다(생각 모드 끔, 탐욕 생성).
레시피 제목은 Recipe1M 등록이 필요해 넣지 않고, 재료 목록과 바꿀 재료만 준다.
usage: python llm_subs.py --model Qwen/Qwen3.5-4B --tag q35_4b --data /root/subs_test1000.jsonl --out /tmp/out
출력: {out}/subs_{tag}.jsonl (row, id, source, text)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_taste import generate, load, log, render  # noqa: E402

SYSTEM = ("You are a culinary expert who suggests ingredient substitutions that fit a given recipe. "
          "Answer with a JSON array of ingredient names only.")


def user_text(s: dict) -> str:
    ings = ", ".join(x.replace("_", " ") for x in s["ingredients"])
    return (f"Recipe ingredients: {ings}\n"
            f"Ingredient to replace: {s['source'].replace('_', ' ')}\n"
            "List the 10 best substitutes for this ingredient in this recipe, best first. "
            "Use short common ingredient names. Answer with a JSON array of 10 strings.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", default="/root/subs_test1000.jsonl")
    ap.add_argument("--out", default="/tmp/out")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.data)]
    if args.limit:
        rows = rows[:args.limit]
    tok, model = load(args.model)
    prompts = [render(tok, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text(s)}]) for s in rows]
    texts = generate(tok, model, prompts, args.bs, max_new=160)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"subs_{args.tag}.jsonl", "w") as f:
        for s, t in zip(rows, texts):
            f.write(json.dumps({"row": s["row"], "id": s["id"], "source": s["source"], "text": t}, ensure_ascii=False) + "\n")
    log(f"saved {len(rows)} answers; example:", repr(texts[0])[:200])


if __name__ == "__main__":
    main()
