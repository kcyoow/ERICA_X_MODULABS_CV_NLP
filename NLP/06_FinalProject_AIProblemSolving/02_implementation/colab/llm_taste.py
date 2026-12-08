"""Colab GPU에서 돌리는 LLM 오미 점수 실험 (질문 ① V4·V5, 질문 ② F1).

모드
  zs  프롬프트만 (V4): 식품 627개 전부
  fs  예시 10개를 준 프롬프트 (V4): 접기 k마다 학습 식품에서 예시를 골라 접기 k 식품과 레시피 70개를 예측
  ft  LoRA 파인튜닝 (V5): 접기 k를 뺀 학습 식품으로 학습하고 접기 k 식품과 레시피 70개를 예측
  rag 예시 10개를 가장 비슷한 학습 식품으로(파인튜닝 없음). 이웃 목록은 --rag(src/rag_build.py)에서 읽는다
  ing 레시피만: 재료마다 패널 오미 점수와 질량 비율을 입력에 더한 프롬프트(파인튜닝 없음)
출력: {out}/preds_llm_{tag}_{mode}.csv (긴 표), {out}/raw_{tag}_{mode}.jsonl (모델이 쓴 글)

usage: python llm_taste.py --model Qwen/Qwen3.5-4B --tag q35_4b --modes zs,fs,ft \
         --data /content/taste/foods.csv --out /content/taste/out [--limit 6]
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

TASTES = ["sweet", "sour", "bitter", "umami", "salty"]
SYSTEM = ("You estimate the basic taste intensities of foods as rated by a trained sensory panel in the "
          "Netherlands. Each of the five basic tastes (sweet, sour, bitter, umami, salty) is scored on a "
          "0-100 line scale, where 0 means not perceptible and 100 means extremely strong. Answer with JSON "
          'only: {"sweet": n, "sour": n, "bitter": n, "umami": n, "salty": n}')
ALIAS = {"salt": "salty", "saltiness": "salty", "sweetness": "sweet", "sourness": "sour",
         "bitterness": "bitter", "savory": "umami", "savoury": "umami"}


def amp_dtype():
    """bf16은 Ampere(8.x) 이상에서만 쓴다. T4(7.5)는 fp16."""
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def food_text(r) -> str:
    lines = [f"Food: {r['name']}", f"Food group: {r['group']}"]
    for key, label in [("serving", "Serving"), ("preparation", "Preparation"), ("ingredients", "Ingredients (by mass)")]:
        v = r.get(key)
        if isinstance(v, str) and v.strip():
            lines.append(f"{label}: {v.strip()}")
    return "\n".join(lines)


def answer_text(r) -> str:
    return json.dumps({t: int(round(float(r[t]))) for t in TASTES})


def parse(text: str) -> list[float]:
    m = re.search(r"\{[^{}]*\}", text or "")
    if not m:
        return [math.nan] * 5
    d = {k.lower(): float(v) for k, v in re.findall(r'"?([A-Za-z]+)"?\s*:\s*(-?\d+(?:\.\d+)?)', m.group(0))}
    d = {ALIAS.get(k, k): v for k, v in d.items()}
    return [float(np.clip(d[t], 0, 100)) if t in d else math.nan for t in TASTES]


def load(mid: str, quant4: bool = False):
    """quant4: 가중치를 4비트(NF4)로 올린다(QLoRA). 40 GB GPU에 27B를 올릴 때만 쓴다."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(mid)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(dtype=amp_dtype(), device_map="cuda")
    if quant4:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=amp_dtype(), bnb_4bit_use_double_quant=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(mid, **kw)
    except Exception as e:  # 시각 인코더가 붙은 모델
        log("AutoModelForCausalLM failed, trying ImageTextToText:", repr(e)[:200])
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(mid, **kw)
    model.eval()
    log("loaded", mid, type(model).__name__, amp_dtype(), f"{torch.cuda.memory_allocated() / 1e9:.1f} GB")
    return tok, model


def render(tok, messages) -> str:
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def messages_for(r, shots=()) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}]
    for e in shots:
        msgs += [{"role": "user", "content": food_text(e)}, {"role": "assistant", "content": answer_text(e)}]
    msgs.append({"role": "user", "content": food_text(r)})
    return msgs


@torch.no_grad()
def generate(tok, model, prompts: list[str], bs: int, max_new: int = 48) -> list[str]:
    model.eval()
    order = np.argsort([len(p) for p in prompts], kind="stable")  # 길이가 비슷한 것끼리 묶어 채움(padding)을 줄인다
    res = [None] * len(prompts)
    i, cur = 0, bs
    while i < len(prompts):
        idx = order[i:i + cur]
        texts = None
        try:
            enc = tok([prompts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                                 top_k=None, pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        except torch.OutOfMemoryError:
            if cur == 1:
                raise
        if texts is None:  # GPU 메모리가 모자라면 묶음 크기를 반으로(뒤의 글은 더 기니 끝까지 유지)
            enc = out = None
            torch.cuda.empty_cache()
            cur = max(1, cur // 2)
            log(f"  out of GPU memory at prompt {i}; batch size -> {cur}")
            continue
        for j, t in zip(idx, texts):
            res[j] = t
        i += len(idx)
    return res


def pick_shots(train: pd.DataFrame, seed: int, k_random: int = 5) -> list:
    """맛마다 가장 센 식품 1개(척도 기준점) + 무작위 5개."""
    rng = np.random.default_rng(100 + seed)
    train = train.dropna(subset=TASTES)  # 패널 점수가 빈 식품은 예시로 쓰지 않는다
    idx = []
    for t in TASTES:
        for i in train.sort_values(t, ascending=False).index:
            if i not in idx:
                idx.append(i)
                break
    rest = [i for i in train.index if i not in idx]
    idx += list(rng.choice(rest, k_random, replace=False))
    rng.shuffle(idx)
    return [train.loc[i] for i in idx]


def lora_targets(model) -> list[str]:
    skip = ("visual", "vision", "lm_head", "mtp", "merger", "audio")
    return [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not any(s in n for s in skip)]


def micro_batches(b: list, micro_bs: int, max_tokens: int) -> list[list]:
    """길이 오름차순 예제들을 작은 묶음으로 나눈다: 묶음 하나는 micro_bs개 이하, (개수 × 가장 긴 길이) ≤ max_tokens,
    가장 긴 것이 가장 짧은 것의 2배 이하. 긴 예제(레시피 바꾸기)는 적게, 짧은 예제(재료 대체)는 많이 묶어
    메모리와 채움(padding)을 함께 줄인다."""
    out, cur = [], []
    for x in b:
        if cur and (len(cur) + 1 > micro_bs or (len(cur) + 1) * len(x[0]) > max_tokens
                    or len(x[0]) > 2 * len(cur[0][0])):
            out.append(cur)
            cur = []
        cur.append(x)
    if cur:
        out.append(cur)
    return out


def completion_loss(pm, ids, att, lab):
    """답(JSON) 위치에서만 어휘 로짓을 만든다. 어휘가 24.8만 개라 전체 로짓은 메모리를 많이 쓴다."""
    base = pm.get_base_model()  # LoRA가 끼워진 원래 모델
    if not (hasattr(base, "model") and hasattr(base, "lm_head")):
        return pm(input_ids=ids, attention_mask=att, labels=lab).loss
    h = base.model(input_ids=ids, attention_mask=att).last_hidden_state
    tgt = lab[:, 1:]
    keep = tgt != -100
    logits = base.lm_head(h[:, :-1][keep]).float()
    return torch.nn.functional.cross_entropy(logits, tgt[keep])


def finetune(tok, model, train: pd.DataFrame, args, seed: int):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    random.seed(seed)
    end = "<|im_end|>" if "<|im_end|>" in tok.get_vocab() else tok.eos_token
    train = train.dropna(subset=TASTES)  # 패널 점수가 빈 식품은 학습에서 뺀다
    data = []
    for _, r in train.iterrows():
        p = tok(render(tok, messages_for(r)), add_special_tokens=False)["input_ids"]
        c = tok(answer_text(r) + end, add_special_tokens=False)["input_ids"]
        data.append((p + c, [-100] * len(p) + c))
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, target_modules=lora_targets(model),
                     task_type="CAUSAL_LM")
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    pm = get_peft_model(model, cfg)
    params = [p for p in pm.parameters() if p.requires_grad]
    log(f"LoRA params {sum(p.numel() for p in params) / 1e6:.1f}M, examples {len(data)}")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = args.epochs * math.ceil(len(data) / args.train_bs)
    if args.limit:
        steps = min(steps, 3)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / steps))
    pm.train()
    dt = amp_dtype()
    scaler = torch.amp.GradScaler("cuda", enabled=dt == torch.float16)
    step, t0 = 0, time.time()
    for ep in range(args.epochs):
        random.Random(seed * 100 + ep).shuffle(data)
        for i in range(0, len(data), args.train_bs):
            if step >= steps:
                break
            b = data[i:i + args.train_bs]
            mbs = args.micro_bs or len(b)  # 메모리가 작은 GPU는 작은 묶음으로 나눠 기울기를 모은다
            for j in range(0, len(b), mbs):
                mb = b[j:j + mbs]
                L = max(len(x[0]) for x in mb)
                ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in mb], device="cuda")
                lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in mb], device="cuda")
                att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in mb], device="cuda")
                with torch.autocast("cuda", dtype=dt):
                    loss = completion_loss(pm, ids, att, lab)
                scaler.scale(loss * len(mb) / len(b)).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if step % 10 == 0:
                log(f"  step {step}/{steps} ep {ep} loss {loss.item():.3f} ({time.time() - t0:.0f}s)")
            step += 1
    pm.eval()
    return pm


def to_rows(method, items: pd.DataFrame, fold_model: int, texts: list[str]) -> tuple[list[dict], list[dict]]:
    rows, raw = [], []
    for (_, r), txt in zip(items.iterrows(), texts):
        vals = parse(txt)
        raw.append({"code": int(r["code"]), "split": r["split"], "fold_model": fold_model, "text": txt})
        for t, v in zip(TASTES, vals):
            rows.append({"method": method, "code": int(r["code"]), "split": r["split"], "fold_model": fold_model,
                         "taste": t, "pred": v})
    return rows, raw


def save(out: Path, tag: str, mode: str, rows, raw):
    df = pd.DataFrame(rows)
    df.to_csv(out / f"preds_llm_{tag}_{mode}.csv", index=False)
    with open(out / f"raw_{tag}_{mode}.jsonl", "w") as f:
        for x in raw:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    fail = df.groupby("code")["pred"].apply(lambda s: s.isna().any()).mean()
    log(f"saved {mode}: {len(raw)} answers, parse-fail share {fail:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--modes", default="zs,fs,ft")
    ap.add_argument("--data", default="/content/taste/foods.csv")
    ap.add_argument("--out", default="/content/taste/out")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--train_bs", type=int, default=16)
    ap.add_argument("--micro_bs", type=int, default=0, help="0이면 train_bs 한 번에")
    ap.add_argument("--grad_ckpt", type=int, default=1, help="1이면 그래디언트 체크포인팅")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--limit", type=int, default=0, help="빠른 점검: 묶음마다 앞의 N개만")
    ap.add_argument("--rag", default="/content/taste/e1_rag.json", help="rag·ing 모드의 이웃 목록과 재료 점수")
    ap.add_argument("--load_4bit", type=int, default=0, help="1이면 가중치를 4비트로(40 GB GPU의 27B용)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    foods = pd.read_csv(args.data)
    train_all = foods[foods["split"] == "train"]
    recipes = foods[foods["split"] == "recipe"]
    if args.limit:
        recipes = recipes.head(args.limit)
    folds = [int(k) for k in args.folds.split(",")]
    modes = args.modes.split(",")
    tok, model = load(args.model, quant4=bool(args.load_4bit))

    if "rag" in modes or "ing" in modes:
        R = json.load(open(args.rag))
        by_code = {int(r["code"]): r for _, r in foods.iterrows()}

    if "rag" in modes:
        rows, raw = [], []
        for k in folds:
            ev = train_all[train_all["fold"] == k]
            if args.limit:
                ev = ev.head(args.limit)
            nb = lambda split, r: [by_code[c] for c in R["shots"][split][str(k)][str(int(r["code"]))]]
            t_ev = generate(tok, model, [render(tok, messages_for(r, nb("food", r))) for _, r in ev.iterrows()], args.bs // 2)
            t_rc = generate(tok, model, [render(tok, messages_for(r, nb("recipe", r))) for _, r in recipes.iterrows()], args.bs // 2)
            for items, texts, fm in [(ev, t_ev, -1), (recipes, t_rc, k)]:
                a, b = to_rows(f"V4_{args.tag}_rag", items, fm, texts)
                rows += a
                raw += b
            log(f"rag fold {k} done")
        save(out, args.tag, "rag", rows, raw)

    if "ing" in modes:
        prompts = []
        for _, r in recipes.iterrows():
            m = messages_for(r)
            extra = R["extra"].get(str(int(r["code"])))
            if extra:
                m[-1]["content"] += "\n" + extra
            prompts.append(render(tok, m))
        texts = generate(tok, model, prompts, args.bs)
        save(out, args.tag, "ing", *to_rows(f"V4_{args.tag}_ing", recipes, -1, texts))
        log("example ing:", repr(texts[0])[:200])

    if "zs" in modes:
        items = pd.concat([train_all.head(args.limit) if args.limit else train_all, recipes])
        texts = generate(tok, model, [render(tok, messages_for(r)) for _, r in items.iterrows()], args.bs)
        save(out, args.tag, "zs", *to_rows(f"V4_{args.tag}_zs", items, -1, texts))
        log("example zs:", repr(texts[0])[:200])

    if "fs" in modes:
        rows, raw = [], []
        for k in folds:
            tr, ev = train_all[train_all["fold"] != k], train_all[train_all["fold"] == k]
            if args.limit:
                ev = ev.head(args.limit)
            shots = pick_shots(tr, k)
            t_ev = generate(tok, model, [render(tok, messages_for(r, shots)) for _, r in ev.iterrows()], args.bs // 2)
            t_rc = generate(tok, model, [render(tok, messages_for(r, shots)) for _, r in recipes.iterrows()], args.bs // 2)
            fold_rows, fold_raw = [], []
            for items, texts, fm in [(ev, t_ev, -1), (recipes, t_rc, k)]:
                a, b = to_rows(f"V4_{args.tag}_fs", items, fm, texts)
                fold_rows += a
                fold_raw += b
            save(out, args.tag, f"fs_f{k}", fold_rows, fold_raw)  # 접기마다 바로 저장(중간에 멈춰도 남는다)
            rows += fold_rows
            raw += fold_raw
            log(f"fs fold {k} done")
        save(out, args.tag, "fs", rows, raw)

    if "ft" in modes:
        rows, raw = [], []
        for k in folds:
            tr, ev = train_all[train_all["fold"] != k], train_all[train_all["fold"] == k]
            if args.limit:
                tr, ev = tr.head(32), ev.head(args.limit)
            pm = finetune(tok, model, tr, args, seed=k)
            t_ev = generate(tok, pm, [render(tok, messages_for(r)) for _, r in ev.iterrows()], args.bs)
            t_rc = generate(tok, pm, [render(tok, messages_for(r)) for _, r in recipes.iterrows()], args.bs)
            fold_rows, fold_raw = [], []
            for items, texts, fm in [(ev, t_ev, -1), (recipes, t_rc, k)]:
                a, b = to_rows(f"V5_{args.tag}_ft", items, fm, texts)
                fold_rows += a
                fold_raw += b
            save(out, args.tag, f"ft_f{k}", fold_rows, fold_raw)  # 접기마다 바로 저장(중간에 멈춰도 남는다)
            rows += fold_rows
            raw += fold_raw
            log(f"ft fold {k} done; example:", repr(t_rc[0])[:120])
            model = pm.unload()  # LoRA를 떼어 원래 모델로 되돌린다
            del pm
            gc.collect()
            torch.cuda.empty_cache()
        save(out, args.tag, "ft", rows, raw)
    log("all done")


if __name__ == "__main__":
    main()
