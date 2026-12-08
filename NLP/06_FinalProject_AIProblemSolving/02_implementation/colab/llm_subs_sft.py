"""Recipe1MSubs 공식 학습 분할로 파인튜닝하고, 원래 모델과 같은 방식으로 평가한다.

질문: 재료 목록 + 바꿀 재료 → "가장 좋은 대체 재료 하나"(생각 모드 끔).
후보 10개: 빔 서치(빔 10개, 10개 반환)로 모델이 매긴 순서대로 받는다. 원래 모델(B)과 파인튜닝 모델이 똑같이 디코딩한다.
학습: 정답 대체 재료 이름(밑줄은 띄어쓰기로)을 답으로 LoRA SFT. r=16, lr 2e-4, 1 에폭, 실효 배치 64, 체크포인팅.
모드
  eval      --model로 평가 세트에 후보를 만든다(조건 B)
  sft_eval  학습 뒤 평가 세트에 후보를 만든다(조건 C_subs)
  eval --adapter 경로 --tag 이름   저장한 어댑터를 얹어 평가(학습 없이 다시 평가할 때)
빔 서치 중 GPU 메모리가 모자라면 묶음 크기를 줄여 이어서 한다. sft_eval은 --save 경로에 어댑터를 저장한다.
usage: python llm_subs_sft.py --mode eval --test /root/subs_testfull.jsonl --out /tmp/out [--limit 20]
출력: {out}/beam_{tag}.jsonl  {"row", "cands": [...10개]}
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_taste import amp_dtype, completion_loss, load, log, lora_targets, micro_batches, render  # noqa: E402

SYSTEM = "You are a culinary expert who suggests ingredient substitutions that fit a given recipe."


def user_text(s: dict) -> str:
    ings = ", ".join(x.replace("_", " ") for x in s["ingredients"])
    hint = f"{s['hint']}\n" if s.get("hint") else ""  # RAG 실험: 학습 데이터의 대체 통계(+오미 점수)
    return (f"Recipe ingredients: {ings}\nIngredient to replace: {s['source'].replace('_', ' ')}\n{hint}"
            "Answer with the single best substitute ingredient name only.")


def prompt(tok, s):
    return render(tok, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text(s)}])


def _beam_batch(tok, model, prompts: list[str], beams: int) -> list[str]:
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    out = model.generate(**enc, max_new_tokens=12, num_beams=beams, num_return_sequences=beams, do_sample=False,
                         early_stopping=True, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


@torch.no_grad()
def beam_candidates(tok, model, rows: list[dict], bs: int, beams: int = 10) -> list[list[str]]:
    """짧은 질문부터 묶어 빔 서치. GPU 메모리가 모자라면 묶음 크기를 반으로 줄여 그 묶음부터 다시 한다
    (뒤의 질문은 더 길므로 줄인 크기를 끝까지 쓴다). 후보는 질문마다 따로 정해지므로 묶음 크기와 무관하다."""
    model.eval()
    ps = [prompt(tok, s) for s in rows]
    order = np.argsort([len(p) for p in ps], kind="stable")
    res = [None] * len(ps)
    t0, i, n, cur = time.time(), 0, 0, bs
    while i < len(ps):
        idx = order[i:i + cur]
        texts = None
        try:
            texts = _beam_batch(tok, model, [ps[j] for j in idx], beams)
        except torch.OutOfMemoryError:
            if cur == 1:
                raise
        if texts is None:  # except 블록 밖에서 정리해야 실패한 묶음의 텐서가 풀린다
            torch.cuda.empty_cache()
            cur = max(1, cur // 2)
            log(f"  out of GPU memory at prompt {i}; batch size -> {cur}")
            continue
        for k, j in enumerate(idx):
            cands = []
            for t in texts[k * beams:(k + 1) * beams]:
                t = t.strip().split("\n")[0].strip(" .\"'")
                if t and t.lower() not in [c.lower() for c in cands]:
                    cands.append(t)
            res[j] = cands
        if n % 50 == 0:
            log(f"  beam batch {n}: {i + len(idx)}/{len(ps)} prompts ({time.time() - t0:.0f}s)")
        i += len(idx)
        n += 1
    return res


def sft(tok, model, rows: list[dict], args):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    end = "<|im_end|>" if "<|im_end|>" in tok.get_vocab() else tok.eos_token
    data = []
    for s in rows:
        p = tok(prompt(tok, s), add_special_tokens=False)["input_ids"]
        a = tok(s["target"].replace("_", " ") + end, add_special_tokens=False)["input_ids"]
        data.append((p + a, [-100] * len(p) + a))
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=lora_targets(model),
                                          task_type="CAUSAL_LM"))
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    B = args.train_bs
    steps = math.ceil(len(data) / B)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / steps))
    dt = amp_dtype()
    random.Random(0).shuffle(data)
    start, ck = 0, (Path(args.ckpt_dir) if args.ckpt_dir else None)
    if ck and (ck / "state.pt").exists():  # 끊긴 학습 잇기: 데이터 순서는 시드로 같으니 저장된 스텝부터
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(pm, load_file(str(ck / "adapter" / "adapter_model.safetensors")))
        st = torch.load(ck / "state.pt", map_location="cuda", weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start = st["step"]
        log(f"resumed from {ck} at step {start}")
    pm.train()
    t0 = time.time()
    log(f"subs SFT: {len(data)} examples, {steps} steps, batch {B}, micro {args.micro_bs}, ckpt {args.grad_ckpt}")
    for step, i in enumerate(range(0, len(data), B)):
        if step < start:
            continue
        b = sorted(data[i:i + B], key=lambda x: len(x[0]))  # 한 스텝 안에서 길이가 비슷한 것끼리 작은 묶음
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
        if ck and ((step + 1) % args.ckpt_every == 0 or step + 1 == steps):
            pm.save_pretrained(str(ck / "adapter"))
            torch.save({"step": step + 1, "opt": opt.state_dict(), "sched": sched.state_dict()}, ck / "state.pt")
    pm.eval()
    return pm


def save(path: Path, rows, cands):
    with open(path, "w") as f:
        for s, c in zip(rows, cands):
            f.write(json.dumps({"row": s["row"], "cands": c}, ensure_ascii=False) + "\n")
    log("saved", path.name, len(rows), "example:", rows[0]["source"], "->", cands[0][:5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--tag", default="q35_4b")
    ap.add_argument("--mode", default="eval", choices=["eval", "sft_eval"])
    ap.add_argument("--train", default="/root/subs_train.jsonl")
    ap.add_argument("--test", default="/root/subs_testfull.jsonl")
    ap.add_argument("--val", default="/root/subs_val1000.jsonl")
    ap.add_argument("--out", default="/tmp/out")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--train_bs", type=int, default=64)
    ap.add_argument("--micro_bs", type=int, default=16)
    ap.add_argument("--grad_ckpt", type=int, default=1)
    ap.add_argument("--max_tokens", type=int, default=16384, help="작은 묶음 하나의 (개수 × 가장 긴 길이) 상한")
    ap.add_argument("--save", default="", help="sft_eval: 학습 직후 어댑터를 저장할 경로")
    ap.add_argument("--adapter", default="", help="eval: 저장한 어댑터를 얹어 평가(출력 이름은 --tag)")
    ap.add_argument("--load_4bit", type=int, default=0, help="1이면 가중치를 4비트로(40 GB GPU의 27B용)")
    ap.add_argument("--ckpt_dir", default="", help="학습 중간 저장·이어 하기 폴더(예: Google Drive)")
    ap.add_argument("--ckpt_every", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    test = [json.loads(l) for l in open(args.test)]
    if args.limit:
        test = test[:args.limit]
    tok, model = load(args.model, quant4=bool(args.load_4bit))
    if args.mode == "eval":
        if args.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, args.adapter)
            log("adapter loaded from", args.adapter)
        save(out / f"beam_{args.tag}.jsonl", test, beam_candidates(tok, model, test, args.bs))
        return
    train = [json.loads(l) for l in open(args.train)]
    if args.limit:
        train = train[:256]
    pm = sft(tok, model, train, args)
    if args.save:
        pm.save_pretrained(args.save)
        log("adapter saved to", args.save)
    val = [json.loads(l) for l in open(args.val)][: (args.limit or 1000)]
    save(out / f"beam_{args.tag}_subsft_val.jsonl", val, beam_candidates(tok, pm, val, args.bs))
    save(out / f"beam_{args.tag}_subsft.jsonl", test, beam_candidates(tok, pm, test, args.bs))


if __name__ == "__main__":
    main()
