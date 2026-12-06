"""Qwen3.5 빠른 커널(fla) 점검: 같은 묶음에서 손실 값, 학습 한 스텝 시간, 빔 생성 시간을 잰다.

기존 이미지(커널 없음)와 fla를 넣은 이미지에서 똑같이 돌려 비교한다.
usage: python kernel_check.py --train /root/subs_train.jsonl --test /root/subs_testfull.jsonl
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_subs_sft import beam_candidates, prompt  # noqa: E402
from llm_taste import completion_loss, load, log, lora_targets  # noqa: E402


def batch(tok, rows):
    end = "<|im_end|>"
    data = []
    for s in rows:
        p = tok(prompt(tok, s), add_special_tokens=False)["input_ids"]
        a = tok(s["target"].replace("_", " ") + end, add_special_tokens=False)["input_ids"]
        data.append((p + a, [-100] * len(p) + a))
    L = max(len(x[0]) for x in data)
    ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in data], device="cuda")
    lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in data], device="cuda")
    att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in data], device="cuda")
    return ids, att, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="/root/subs_train.jsonl")
    ap.add_argument("--test", default="/root/subs_testfull.jsonl")
    args = ap.parse_args()
    log("fla installed:", importlib.util.find_spec("fla") is not None,
        "| causal_conv1d installed:", importlib.util.find_spec("causal_conv1d") is not None)
    tok, model = load("Qwen/Qwen3.5-4B")
    import transformers.models.qwen3_5.modeling_qwen3_5 as m
    for name in ["torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn",
                 "causal_conv1d_update"]:
        f = getattr(m, name)
        cells = dict(zip(f.__code__.co_freevars, [c.cell_contents for c in (f.__closure__ or [])]))
        impl = cells.get("implementation")
        log(f"{name} runs: {getattr(impl, '__module__', '?')}.{getattr(impl, '__name__', '?')}")
    rows = [json.loads(l) for _, l in zip(range(64), open(args.train))]
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=lora_targets(model),
                                          task_type="CAUSAL_LM"))
    pm.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ids, att, lab = batch(tok, rows[:16])
        log(f"loss on fixed batch (eval, no dropout): {completion_loss(pm, ids, att, lab).item():.5f}")
    pm.train()
    for ckpt in [True, False]:
        if ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        else:
            model.gradient_checkpointing_disable()
        for mbs in [8, 16, 32]:
            try:
                torch.cuda.reset_peak_memory_stats()
                ids, att, lab = batch(tok, rows[:mbs])
                times = []
                for _ in range(3):
                    torch.cuda.synchronize()
                    t = time.time()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = completion_loss(pm, ids, att, lab)
                    loss.backward()
                    torch.cuda.synchronize()
                    times.append(time.time() - t)
                pm.zero_grad(set_to_none=True)
                log(f"ckpt={ckpt} micro_bs={mbs}: {min(times[1:]):.2f}s per fwd+bwd, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
            except torch.OutOfMemoryError:
                log(f"ckpt={ckpt} micro_bs={mbs}: OOM")
                pm.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
    pm.eval()
    test = [json.loads(l) for _, l in zip(range(64), open(args.test))]
    t = time.time()
    cands = beam_candidates(tok, pm, test, 32)
    log(f"beam 64 prompts (bs 32): {time.time() - t:.1f}s; first: {cands[0][:3]}")


if __name__ == "__main__":
    main()
