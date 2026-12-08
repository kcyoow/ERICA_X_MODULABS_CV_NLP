"""③ 레시피 바꾸기: 4B가 계산기를 도구처럼 쓰게 한다(파인튜닝 없음).

조건(같은 기계·같은 묶음 크기로 함께 돌려 짝지어 비교). 이름의 글자가 넣는 정보다.
  T    계산기 정보만 넣은 질문(data/processed/rag/f2_test_T.jsonl). 이전 실행의 기준 조건과 같은 질문
  S    + 재료별 영향 표(조절할 재료를 10% 바꾸면 각 맛이 몇 % 바뀌나, colab/calc_loop.sensitivity_block)
  R    + 비슷한 학습 사례 3개를 앞선 대화로(f2_test_TR.jsonl의 shots, llm_f2.msgs와 같은 방식)
  O    + 계산기 후보 표(재료 하나만 바꿔 목표에 맞춘 양을 계산기가 미리 계산, colab/calc_loop.options_block). LLM은 고르기만 한다.
       결과를 보고 추가한 조건이다(S 표를 4B가 10% 그대로 따라 해 목표에 못 미치는 것을 본 뒤).
  H    LLM은 바꿀 재료(와 더할 보정 재료)만 고르고, 계산기 양 조절기(colab/calc_loop.solve)가 그 재료로 양을 정한다.
       검사를 통과하지 못하면 계산기가 그 재료로 해 본 양·맛 변화·실패 이유를 알려 주고 재료를 다시 고르게 한다(calc_loop.hybrid).
       r0은 H 없는 조건의 첫 답을 다시 쓴다. 채점 파일에는 계산기가 정한 답, _llm 파일에는 LLM이 쓴 답을 저장한다.
       결과를 보고 추가한 조건이다(4B는 양을 못 맞추지만 고르는 재료는 쓸 만함, src/hybrid_eval).
  B    고칠 점 대신 '통과하지 못했다, 다시'만 준다(고칠 점 내용이 중요한지 보는 대조, Stechly 외 ICLR 2025). r0은 B 없는 조건과 같다.
  예: T, TS, TR, TRS, TSB, TO, TH, TRH. --loop_conds에 든 조건만 고치기를 한다.
  r0 = 첫 답. 계산기 검사(colab/calc_loop.feedback)를 통과하지 못한 사례만 고칠 점을 받아 다시 답한다(r1, r2).
  대화는 이어서 쌓는다(질문 → 답 → 고칠 점 → 답 …). 통과한 사례는 그 답을 그대로 둔다.
출력: {out}/f2_{tag}_{cond}_r{k}_answer.jsonl ({"case", "text"}). r{k}는 k번째 고친 뒤의 전체 답이다.
  --resume 1이면 이미 있는 r0 파일을 다시 쓰고 고치기만 한다(예: 앞 실행의 T 답에 고치기만 더할 때).
usage: python llm_f2_loop.py --model Qwen/Qwen3.5-4B --tag q35_4b --test /root/f2_test_TR.jsonl --out /tmp/out --conds T,TS --loop_conds TS --rounds 2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calc_loop  # noqa: E402
from llm_f2 import msgs  # noqa: E402
from llm_taste import generate, load, log, render  # noqa: E402


BINARY = "[계산기 검사 결과] 검사를 통과하지 못했다. 재료 전체를 같은 JSON 형식으로 다시 답하세요."


def with_block(user: str, block: str) -> str:
    head, sep, tail = user.partition("\n바뀐 레시피의")
    return f"{head}\n{block}{sep}{tail}" if sep else f"{user}\n{block}"


def load_r0(out: Path, tag: str, cond: str) -> list[str] | None:
    path = out / f"f2_{tag}_{cond}_r0_answer.jsonl"
    if not path.exists():
        return None
    got = {json.loads(l)["case"]: json.loads(l)["text"] for l in open(path, encoding="utf-8")}
    if len(got) != len(CASES):
        return None
    log(f"reuse {path.name}")
    return [got[k] for k in range(len(CASES))]


def save_llm(out: Path, tag: str, cond: str, r: int, texts: list[str]) -> None:
    with open(out / f"f2_{tag}_{cond}_r{r}_llm.jsonl", "w", encoding="utf-8") as f:
        for k, t in enumerate(texts):
            f.write(json.dumps({"case": k, "text": t}, ensure_ascii=False) + "\n")


def save(out: Path, tag: str, cond: str, r: int, texts: list[str]) -> None:
    path = out / f"f2_{tag}_{cond}_r{r}_answer.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for k, t in enumerate(texts):
            f.write(json.dumps({"case": k, "text": t}, ensure_ascii=False) + "\n")
    passed = sum(calc_loop.score(c, calc_loop.parse(t))["pass"] for c, t in zip(CASES, texts))
    log(f"saved {path.name}: calculator pass {passed}/{len(texts)}")


CASES: list[dict] = []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--tag", default="q35_4b")
    ap.add_argument("--test", default="/root/f2_test_T.jsonl")
    ap.add_argument("--out", default="/tmp/out")
    ap.add_argument("--conds", default="T,TS")
    ap.add_argument("--loop_conds", default="TS,TRS")
    ap.add_argument("--resume", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--load_4bit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    CASES.extend(json.loads(l) for l in open(args.test, encoding="utf-8"))
    if args.limit:
        del CASES[args.limit:]
    tok, model = load(args.model, quant4=bool(args.load_4bit))
    loop = set(args.loop_conds.split(","))
    for cond in args.conds.split(","):
        shots, sens, binary, opts, hyb = "R" in cond, "S" in cond, "B" in cond, "O" in cond, "H" in cond
        if shots and "shots" not in CASES[0]:
            raise SystemExit(f"{cond} needs shots: use f2_test_TR.jsonl")
        users = [with_block(c["user"], "\n".join(([calc_loop.sensitivity_block(c)] if sens else []) + ([calc_loop.options_block(c)] if opts else [])))
                 if sens or opts else c["user"] for c in CASES]
        hist = [msgs(u, c["shots"] if shots else ()) for u, c in zip(users, CASES)]
        base = cond.replace("B", "").replace("H", "")
        texts = None
        if args.resume:  # H는 채점 파일이 계산기 답이라 LLM 첫 답은 H 없는 조건에서 읽는다
            texts = load_r0(out, args.tag, base) if hyb else (load_r0(out, args.tag, cond) or load_r0(out, args.tag, base))
        if texts is None:
            texts = generate(tok, model, [render(tok, h) for h in hist], args.bs, max_new=512)
        if hyb:  # texts = LLM이 쓴 답(대화에 넣음), res = (계산기가 그 재료로 정한 답, 통과, 고칠 점)
            res = [calc_loop.hybrid(c, t) for c, t in zip(CASES, texts)]
            save_llm(out, args.tag, cond, 0, texts)
        save(out, args.tag, cond, 0, [x[0] for x in res] if hyb else texts)
        if cond not in loop:
            continue
        for r in range(1, args.rounds + 1):
            todo = []
            for k, c in enumerate(CASES):
                ok, fb = res[k][1:] if hyb else calc_loop.feedback(c, texts[k])
                if not ok:
                    hist[k] += [{"role": "assistant", "content": texts[k]}, {"role": "user", "content": BINARY if binary else fb}]
                    todo.append(k)
            log(f"{cond} round {r}: {len(todo)} cases get calculator feedback")
            if not todo:
                break
            new = generate(tok, model, [render(tok, hist[k]) for k in todo], args.bs, max_new=512)
            for k, t in zip(todo, new):
                texts[k] = t
                if hyb:
                    res[k] = calc_loop.hybrid(CASES[k], t)
            if hyb:
                save_llm(out, args.tag, cond, r, texts)
            save(out, args.tag, cond, r, [x[0] for x in res] if hyb else texts)
    log("LOOP ALL DONE")


if __name__ == "__main__":
    main()
