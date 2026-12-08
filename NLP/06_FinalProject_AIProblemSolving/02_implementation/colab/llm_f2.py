"""질문 ②의 F2(레시피 바꾸기)와 질문 ③의 조건 A·B·C 답 만들기.

모드
  answer  모델에 평가 사례(f2_test.jsonl)의 요청을 그대로 주고 답을 받는다(조건 A·B: 프롬프트만).
  ft      같은 모델을 f2_train.jsonl(파이프라인 D가 만든 정답)로 LoRA 학습한 뒤 평가 사례에 답한다(조건 C).
          학습 전에 같은 모델의 답(조건 B)도 함께 받는다.
LoRA 설정은 F1과 같다(r=16, lr 2e-4, 실효 배치 16, 체크포인팅). 에폭은 2.
usage: python llm_f2.py --model Qwen/Qwen3.5-4B --tag q35_4b --mode ft --train /root/f2_train.jsonl --test /root/f2_test.jsonl --out /tmp/out
출력: {out}/f2_{tag}_{base|ft|answer}.jsonl (case 번호, 답 글)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_taste import amp_dtype, completion_loss, generate, load, log, lora_targets, render  # noqa: E402

SYSTEM = ("너는 요리 레시피를 사용자의 입맛에 맞게 고치는 도우미다. 기존 재료의 양을 바꾸거나, 꼭 필요하면 "
          "소금·설탕·식초·표고버섯가루 중 하나를 더할 수 있다. 다른 재료로 바꾸지는 않는다. 답은 JSON만 쓴다.")


def msgs(user: str, shots=()) -> list[dict]:
    """shots: 비슷한 학습 사례 [{"user", "answer"}](RAG 실험). 없으면 원래와 같은 질문."""
    out = [{"role": "system", "content": SYSTEM}]
    for s in shots:
        out += [{"role": "user", "content": s["user"]}, {"role": "assistant", "content": s["answer"]}]
    return out + [{"role": "user", "content": user}]


def sft(tok, model, cases: list[dict], args):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    end = "<|im_end|>" if "<|im_end|>" in tok.get_vocab() else tok.eos_token
    data = []
    for c in cases:
        p = tok(render(tok, msgs(c["user"])), add_special_tokens=False)["input_ids"]
        a = tok(c["answer"] + end, add_special_tokens=False)["input_ids"]
        data.append((p + a, [-100] * len(p) + a))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=lora_targets(model),
                                          task_type="CAUSAL_LM"))
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    steps = args.epochs * math.ceil(len(data) / 16)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / steps))
    dt = amp_dtype()
    pm.train()
    step, t0 = 0, time.time()
    log(f"F2 SFT: {len(data)} examples, {steps} steps")
    for ep in range(args.epochs):
        random.Random(ep).shuffle(data)
        for i in range(0, len(data), 16):
            b = data[i:i + 16]
            for j in range(0, len(b), args.micro_bs):
                mb = b[j:j + args.micro_bs]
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
            if step % 20 == 0:
                log(f"  step {step}/{steps} loss {loss.item():.3f} ({time.time() - t0:.0f}s)")
            step += 1
    pm.eval()
    return pm


def answer(tok, model, cases, bs, path: Path):
    texts = generate(tok, model, [render(tok, msgs(c["user"], c.get("shots", ()))) for c in cases], bs, max_new=512)
    with open(path, "w") as f:
        for k, t in enumerate(texts):
            f.write(json.dumps({"case": k, "text": t}, ensure_ascii=False) + "\n")
    log("saved", path.name, "example:", repr(texts[0])[:160])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--tag", default="q35_4b")
    ap.add_argument("--mode", default="ft", choices=["ft", "answer"])
    ap.add_argument("--train", default="/root/f2_train.jsonl")
    ap.add_argument("--test", default="/root/f2_test.jsonl")
    ap.add_argument("--out", default="/tmp/out")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--micro_bs", type=int, default=4)
    ap.add_argument("--skip_base", type=int, default=0, help="1이면 학습 전 답(B)을 다시 만들지 않는다")
    ap.add_argument("--subs", default="", help="Recipe1MSubs 표본 경로. 주면 학습 뒤 대체 후보도 만든다")
    ap.add_argument("--load_4bit", type=int, default=0, help="1이면 가중치를 4비트로(40 GB GPU의 27B용)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    test = [json.loads(l) for l in open(args.test)]
    tok, model = load(args.model, quant4=bool(args.load_4bit))
    if args.mode == "answer":
        answer(tok, model, test, args.bs, out / f"f2_{args.tag}_answer.jsonl")
        return
    if not args.skip_base:
        answer(tok, model, test, args.bs, out / f"f2_{args.tag}_base.jsonl")
    train = [json.loads(l) for l in open(args.train)]
    pm = sft(tok, model, train, args)
    answer(tok, pm, test, args.bs, out / f"f2_{args.tag}_ft.jsonl")
    if args.subs:  # 파인튜닝 뒤에도 일반적인 재료 대체 능력이 남는지(Recipe1MSubs)
        from llm_subs import SYSTEM as SUBS_SYS, user_text as subs_user
        rows = [json.loads(l) for l in open(args.subs)]
        texts = generate(tok, pm, [render(tok, [{"role": "system", "content": SUBS_SYS},
                                                {"role": "user", "content": subs_user(r)}]) for r in rows], 64, max_new=160)
        with open(out / f"subs_{args.tag}_f2ft.jsonl", "w") as f:
            for r, t in zip(rows, texts):
                f.write(json.dumps({"row": r["row"], "id": r["id"], "source": r["source"], "text": t}, ensure_ascii=False) + "\n")
        log("saved subs answers", len(rows))


if __name__ == "__main__":
    main()
