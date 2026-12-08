"""오미 선형 프로브(V6)용 모델 내부 벡터를 뽑는다. 파인튜닝 없이 원래 Qwen3.5-4B를 그대로 쓴다.

식품 627개(학습 식품 557 + 레시피 70)마다 층별 숨은 상태를 저장한다.
  prompt: B 조건과 같은 질문(채팅 형식, 답 직전)의 마지막 토큰 벡터
  desc  : 식품 설명 글만 넣었을 때 토큰 평균 벡터
릿지 회귀는 로컬에서 한다(src/e1_probe.py). 이 스크립트는 정답 점수를 쓰지 않는다.
usage: python taste_probe_feats.py --data /root/foods.csv --out /tmp/probe_feats.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_taste import food_text, load, log, messages_for, render  # noqa: E402


@torch.no_grad()
def hidden(tok, model, texts: list[str], pool: str, layers: list[int], bs: int = 16) -> np.ndarray:
    """texts마다 고른 층의 벡터. pool='last'는 마지막 토큰(왼쪽 채움이라 -1), 'mean'은 실제 토큰 평균."""
    out = None
    body = getattr(model, "model", model)  # 어휘 로짓(24.8만 개)은 필요 없으니 본체만 돌린다
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        hs = body(**enc, output_hidden_states=True).hidden_states
        if out is None:
            out = np.zeros((len(texts), len(layers), hs[0].shape[-1]), np.float32)
            log(f"hidden states: {len(hs)} (embeddings + {len(hs) - 1} layers), size {hs[0].shape[-1]}")
        m = enc["attention_mask"].unsqueeze(-1).float()
        for j, l in enumerate(layers):
            h = hs[l].float()
            v = h[:, -1] if pool == "last" else (h * m).sum(1) / m.sum(1)
            out[i:i + len(v), j] = v.cpu().numpy()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--data", default="/root/foods.csv")
    ap.add_argument("--out", default="/tmp/probe_feats.npz")
    args = ap.parse_args()
    foods = pd.read_csv(args.data)
    tok, model = load(args.model)
    n_layers = model.config.get_text_config().num_hidden_layers
    layers = sorted(set(list(range(0, n_layers + 1, 4)) + [n_layers]))
    log("layers kept:", layers)
    prompts = [render(tok, messages_for(r)) for _, r in foods.iterrows()]
    descs = [food_text(r) for _, r in foods.iterrows()]
    a = hidden(tok, model, prompts, "last", layers)
    b = hidden(tok, model, descs, "mean", layers)
    np.savez(args.out, codes=foods["code"].values, layers=np.array(layers),
             prompt=a.astype(np.float16), desc=b.astype(np.float16))
    log("saved", args.out, a.shape, b.shape)


if __name__ == "__main__":
    main()
