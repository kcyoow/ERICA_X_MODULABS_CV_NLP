"""여러 과제를 함께 LoRA 학습한 Qwen3.5-4B(MTL)를 만들고 세 벤치마크에서 잰다.

학습 데이터(1 에폭, 섞어서)
  재료 대체   Recipe1MSubs 공식 학습 분할 49,044개(llm_subs_sft.py와 같은 질문·답)
  레시피 바꾸기 F2 정답 1,401개 × 3 (llm_f2.py와 같은 질문·답)
  오미 점수   foods 학습 세트(점수 빈 식품 제외) × 4 (llm_taste.py와 같은 질문·답)
평가
  Recipe1MSubs 평가 세트 전체(빔 서치 후보 10개) → beam_q35_4b_mtl.jsonl
  질문 ③ 평가 사례 249개 → f2_q35_4b_mtl.jsonl
  오미: 레시피 70개(학습에 안 씀) → preds_llm_q35_4b_mtl.csv (방법 이름 V5_q35_4b_mtl)
어댑터는 --save 경로(Modal 볼륨)에 저장한다.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_f2 import msgs as f2_msgs  # noqa: E402
from llm_subs_sft import beam_candidates, prompt as subs_prompt  # noqa: E402
from llm_taste import (amp_dtype, answer_text, completion_loss, generate, load, log, lora_targets,  # noqa: E402
                       messages_for, micro_batches, render, to_rows, TASTES)


def build_pairs(tok, args) -> list[tuple[str, str, str]]:
    pairs = []
    for l in open(args.subs_train):
        s = json.loads(l)
        pairs.append(("subs", subs_prompt(tok, s), s["target"].replace("_", " ")))
    f2 = [json.loads(l) for l in open(args.f2_train)]
    for _ in range(3):
        pairs += [("f2", render(tok, f2_msgs(c["user"])), c["answer"]) for c in f2]
    foods = pd.read_csv(args.foods)
    tr = foods[foods["split"] == "train"].dropna(subset=TASTES)
    for _ in range(4):
        pairs += [("taste", render(tok, messages_for(r)), answer_text(r)) for _, r in tr.iterrows()]
    random.Random(0).shuffle(pairs)
    log("pairs:", {k: sum(1 for p in pairs if p[0] == k) for k in ["subs", "f2", "taste"]})
    return pairs


def train(tok, model, pairs, args):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    end = "<|im_end|>" if "<|im_end|>" in tok.get_vocab() else tok.eos_token
    data = []
    for _, p, a in pairs:
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ai = tok(a + end, add_special_tokens=False)["input_ids"]
        data.append((pi + ai, [-100] * len(pi) + ai))
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=lora_targets(model),
                                          task_type="CAUSAL_LM"))
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    B = 64
    steps = math.ceil(len(data) / B)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / steps))
    dt = amp_dtype()
    pm.train()
    t0 = time.time()
    log(f"MTL SFT: {len(data)} examples, {steps} steps, micro {args.micro_bs}, ckpt {args.grad_ckpt}")
    for step, i in enumerate(range(0, len(data), B)):
        b = sorted(data[i:i + B], key=lambda x: len(x[0]))  # 길이가 비슷한 것끼리 작은 묶음
        for mb in micro_batches(b, args.micro_bs, args.max_tokens):
            L = max(len(x[0]) for x in mb)
            ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in mb], device="cuda")
            lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in mb], device="cuda")
            att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in mb], device="cuda")
            with torch.autocast("cuda", dtype=dt):
                loss = completion_loss(pm, ids, att, lab)
            (loss * len(mb) / len(b)).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0:
            log(f"  step {step}/{steps} loss {loss.item():.3f} ({time.time() - t0:.0f}s, "
                f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)")
    pm.eval()
    return pm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--subs_train", default="/root/subs_train.jsonl")
    ap.add_argument("--subs_test", default="/root/subs_testfull.jsonl")
    ap.add_argument("--f2_train", default="/root/f2_train.jsonl")
    ap.add_argument("--f2_test", default="/root/f2_test.jsonl")
    ap.add_argument("--foods", default="/root/foods.csv")
    ap.add_argument("--out", default="/tmp/out")
    ap.add_argument("--save", default="")
    ap.add_argument("--micro_bs", type=int, default=8)
    ap.add_argument("--grad_ckpt", type=int, default=1)
    ap.add_argument("--max_tokens", type=int, default=16384, help="작은 묶음 하나의 (개수 × 가장 긴 길이) 상한")
    ap.add_argument("--adapter", default="", help="학습을 건너뛰고 저장한 어댑터로 평가만")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok, model = load(args.model)
    if args.adapter:
        from peft import PeftModel
        pm = PeftModel.from_pretrained(model, args.adapter)
        pm.eval()
        log("adapter loaded from", args.adapter)
    else:
        pairs = build_pairs(tok, args)
        if args.limit:
            pairs = pairs[:args.limit]
        pm = train(tok, model, pairs, args)
        if args.save:
            pm.save_pretrained(args.save)
            log("adapter saved to", args.save)
    # 오미(레시피 70개)
    foods = pd.read_csv(args.foods)
    rec = foods[foods["split"] == "recipe"]
    texts = generate(tok, pm, [render(tok, messages_for(r)) for _, r in rec.iterrows()], args.bs)
    rows, _ = to_rows("V5_q35_4b_mtl", rec, -1, texts)
    pd.DataFrame(rows).to_csv(out / "preds_llm_q35_4b_mtl.csv", index=False)
    log("taste saved")
    # 질문 ③
    f2 = [json.loads(l) for l in open(args.f2_test)]
    t2 = generate(tok, pm, [render(tok, f2_msgs(c["user"])) for c in f2], args.bs, max_new=512)
    with open(out / "f2_q35_4b_mtl.jsonl", "w") as f:
        for k, t in enumerate(t2):
            f.write(json.dumps({"case": k, "text": t}, ensure_ascii=False) + "\n")
    log("f2 saved")
    # Recipe1MSubs
    test = [json.loads(l) for l in open(args.subs_test)]
    if args.limit:
        test = test[:50]
    cands = beam_candidates(tok, pm, test, args.bs)
    with open(out / "beam_q35_4b_mtl.jsonl", "w") as f:
        for s, c in zip(test, cands):
            f.write(json.dumps({"row": s["row"], "cands": c}, ensure_ascii=False) + "\n")
    log("subs saved; all done")


if __name__ == "__main__":
    main()
