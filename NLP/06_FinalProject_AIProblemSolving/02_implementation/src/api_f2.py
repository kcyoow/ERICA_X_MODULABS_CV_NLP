"""③ 레시피 바꾸기를 API 대형 모델(Claude Opus 5.5)로 돌린다. 우리 4B와 같은 질문을 그대로 보낸다.

조건  P = 프롬프트만(data/processed/f2_test.jsonl), T = 계산기 정보를 더한 질문(data/processed/rag/f2_test_T.jsonl)
시스템 지시문은 colab/llm_f2.py의 SYSTEM과 같다(파일에서 읽는다). 생각은 이 모델에서 끌 수 없어 effort로 줄인다.
키: 02_implementation/.env의 ANTHROPIC_API_KEY를 이 프로세스 안에서만 읽는다(출력하지 않는다).
대체 모델(fallbacks)은 쓰지 않는다: 다른 모델이 대신 답하면 벤치마크가 섞이기 때문이다. 거절은 거절로 기록한다.

실행
  .venv/bin/python src/api_f2.py pilot --n 20      앞 20개씩(P·T) 일반 API로 바로 돌려 토큰과 비용을 잰다
  .venv/bin/python src/api_f2.py batch             249개 × P·T를 Message Batches API(50% 할인)로 돌린다
출력: results/rag/raw/f2_claude_opus55_{P|T}_answer.jsonl ({"case", "text"}), results/rag/raw/api_usage_claude_opus55_{mode}.jsonl
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
RR = ROOT / "results/rag/raw"
MODEL, TAG = "claude-opus-5-5", "claude_opus55"
PRICE = {"input": 4.00, "output": 20.00}  # 1M 토큰당 달러(일반). 배치는 절반
CONDS = {"P": PROC / "f2_test.jsonl", "T": PROC / "rag/f2_test_T.jsonl"}


def system_prompt() -> str:
    tree = ast.parse((ROOT / "colab/llm_f2.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "SYSTEM" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("SYSTEM not found in colab/llm_f2.py")


def load_key() -> None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*(?:export\s+)?ANTHROPIC_API_KEY\s*=\s*(.+)", line)
        if m:
            os.environ["ANTHROPIC_API_KEY"] = m.group(1).strip().strip('"').strip("'")
            return
    sys.exit("ANTHROPIC_API_KEY not found in .env")


def params(user: str, system: str, effort: str) -> dict:
    return {"model": MODEL, "max_tokens": 16000, "system": system, "output_config": {"effort": effort},
            "messages": [{"role": "user", "content": user}]}


def text_of(msg) -> str:
    return "".join(b.text for b in msg.content if b.type == "text")


def cost(rows: list[dict], batch: bool) -> float:
    k = 0.5 if batch else 1.0
    return k * sum(r["input_tokens"] * PRICE["input"] + r["output_tokens"] * PRICE["output"] for r in rows) / 1e6


def save(cond: str, texts: dict[int, str], n: int, suffix: str = "") -> Path:
    path = RR / f"f2_{TAG}_{cond}{suffix}_answer.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for k in range(n):
            f.write(json.dumps({"case": k, "text": texts.get(k, "")}, ensure_ascii=False) + "\n")
    return path


def run_pilot(client, system: str, n: int, effort: str) -> None:
    usage = []
    for cond, path in CONDS.items():
        cases = [json.loads(l) for l in open(path, encoding="utf-8")][:n]

        def one(k):
            msg = client.messages.create(**params(cases[k]["user"], system, effort))
            return k, msg

        texts = {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            for k, msg in ex.map(one, range(len(cases))):
                texts[k] = text_of(msg) if msg.stop_reason != "refusal" else ""
                usage.append({"cond": cond, "case": k, "stop_reason": msg.stop_reason, "input_tokens": msg.usage.input_tokens,
                              "output_tokens": msg.usage.output_tokens, "visible_chars": len(texts[k])})
        save(cond, texts, len(cases), suffix="_pilot")
    with open(RR / f"api_usage_{TAG}_pilot.jsonl", "w") as f:
        for r in usage:
            f.write(json.dumps(r) + "\n")
    per = len(usage)
    avg_in = sum(r["input_tokens"] for r in usage) / per
    avg_out = sum(r["output_tokens"] for r in usage) / per
    stops = {s: sum(r["stop_reason"] == s for r in usage) for s in {r["stop_reason"] for r in usage}}
    full = 2 * 249 * (avg_in * PRICE["input"] + avg_out * PRICE["output"]) / 1e6
    print(f"pilot: {per} requests, avg input {avg_in:.0f} tok, avg output (incl. thinking) {avg_out:.0f} tok, stops {stops}")
    print(f"pilot cost (standard): ${cost(usage, batch=False):.3f}")
    print(f"projected full run 249 x 2: standard ${full:.2f}, batch ${full / 2:.2f}")


def run_batch(client, system: str, effort: str) -> None:
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    cases = {c: [json.loads(l) for l in open(p, encoding="utf-8")] for c, p in CONDS.items()}
    reqs = [Request(custom_id=f"{c}-{k}", params=MessageCreateParamsNonStreaming(**params(x["user"], system, effort)))
            for c, xs in cases.items() for k, x in enumerate(xs)]
    batch = client.messages.batches.create(requests=reqs)
    print(f"batch {batch.id} created with {len(reqs)} requests", flush=True)
    (RR / f"api_batch_{TAG}.txt").write_text(batch.id + "\n")
    while True:
        b = client.messages.batches.retrieve(batch.id)
        if b.processing_status == "ended":
            break
        rc = b.request_counts
        print(f"{time.strftime('%H:%M:%S')} {b.processing_status}: processing {rc.processing}, succeeded {rc.succeeded}, errored {rc.errored}", flush=True)
        time.sleep(30)
    texts = {c: {} for c in cases}
    usage = []
    for r in client.messages.batches.results(batch.id):
        c, k = r.custom_id.split("-")
        k = int(k)
        if r.result.type == "succeeded":
            msg = r.result.message
            texts[c][k] = text_of(msg) if msg.stop_reason != "refusal" else ""
            usage.append({"cond": c, "case": k, "stop_reason": msg.stop_reason, "input_tokens": msg.usage.input_tokens,
                          "output_tokens": msg.usage.output_tokens})
        else:
            usage.append({"cond": c, "case": k, "stop_reason": r.result.type, "input_tokens": 0, "output_tokens": 0})
    for c, xs in cases.items():
        print("saved", save(c, texts[c], len(xs)))
    with open(RR / f"api_usage_{TAG}_batch.jsonl", "w") as f:
        for r in usage:
            f.write(json.dumps(r) + "\n")
    stops = {s: sum(r["stop_reason"] == s for r in usage) for s in {r["stop_reason"] for r in usage}}
    print(f"batch done: {len(usage)} results, stops {stops}, cost (batch price) ${cost(usage, batch=True):.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pilot", "batch"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    args = ap.parse_args()
    load_key()
    import anthropic
    client = anthropic.Anthropic()
    RR.mkdir(parents=True, exist_ok=True)
    system = system_prompt()
    if args.mode == "pilot":
        run_pilot(client, system, args.n, args.effort)
    else:
        run_batch(client, system, args.effort)


if __name__ == "__main__":
    main()
