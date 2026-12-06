"""질문 ③ 사람 평가용 블라인드 비교지(4.3절)를 만든다.

- 평가 사례 중 두 조건 모두 형식이 맞는 것에서 C vs B 15쌍, C vs A 15쌍을 맛별로 고르게 뽑는다(시드 0).
- 각 버전은 '바뀐 재료'만 보여 준다(모델이 쓴 설명 문장은 문체로 조건이 드러날 수 있어 숨김). 좌우는 무작위.
- 비교지: results/f2/human_eval_sheet.md (평가자에게 보냄)
- 정답표: data/processed/human_eval_key.json (로컬 전용, 평가가 끝난 뒤 맞춰 본다)
실행: .venv/bin/python src/kr_human_eval.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kr_calc import KO  # noqa: E402
from kr_eval import parse  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
RAW = ROOT / "results/f2/raw/run1"
FILES = {"A": "f2_q38_27b_answer.jsonl", "B": "f2_q35_4b_base.jsonl", "C": "f2_q35_4b_ft.jsonl"}


def diff(items0: list[dict], items1: list[dict]) -> str:
    g0 = {i["name"]: i["grams"] for i in items0}
    g1 = {}
    for i in items1:
        g1[i["name"]] = g1.get(i["name"], 0) + i["grams"]
    out = []
    for n, b in g1.items():
        a = g0.get(n)
        if a is None:
            out.append(f"{n} {b:g}g 추가")
        elif abs(a - b) > max(0.1, 0.02 * a):
            out.append(f"{n} {a:g}g → {b:g}g")
    out += [f"{n} 뺌" for n in g0 if n not in g1]
    return "; ".join(out) if out else "(바뀐 재료 없음)"


def main() -> None:
    cases = [json.loads(l) for l in open(PROC / "f2_test.jsonl")]
    outs = {k: {json.loads(l)["case"]: parse(json.loads(l)["text"]) for l in open(RAW / f)} for k, f in FILES.items()}
    rng = random.Random(0)
    picked, key = [], []
    for other in ["B", "A"]:
        pool = [k for k in range(len(cases)) if outs["C"].get(k) and outs[other].get(k)]
        by_taste = {}
        for k in pool:
            by_taste.setdefault(cases[k]["taste"], []).append(k)
        chosen = []
        while len(chosen) < 15 and any(by_taste.values()):
            for t in sorted(by_taste):
                if by_taste[t] and len(chosen) < 15:
                    chosen.append(by_taste[t].pop(rng.randrange(len(by_taste[t]))))
        picked += [(k, other) for k in chosen]
    rng.shuffle(picked)
    lines = ["# 레시피 바꾸기 블라인드 비교지",
             "",
             "각 문항에서 원래 레시피와 요청을 읽고, 두 버전의 '바뀐 재료'를 비교해 주세요. 어느 모델이 만들었는지는 가렸습니다.",
             "",
             "- 요청 반영: 요청한 맛 쪽으로, 요청한 정도만큼 바뀌었을 것 같은가 (1 전혀 아님 – 5 매우 그렇다)",
             "- 자연스러움: 실제로 이렇게 요리해도 괜찮아 보이는가 (1 전혀 아님 – 5 매우 그렇다)",
             "- 더 나은 쪽: 1 / 2 / 비슷함",
             ""]
    for q, (k, other) in enumerate(picked, 1):
        c = cases[k]
        pair = [("C", outs["C"][k]), (other, outs[other][k])]
        rng.shuffle(pair)
        key.append({"q": q, "case": k, "version1": pair[0][0], "version2": pair[1][0], "taste": c["taste"], "goal": c["goal"]})
        ings = ", ".join(f"{i['name']} {i['grams']:g}g" for i in c["items"])
        lines += [f"## 문항 {q}. {c['title']}", "", f"- 원래 재료: {ings}", f"- 요청: **{c['request']}**",
                  f"- 버전 1: {diff(c['items'], pair[0][1])}", f"- 버전 2: {diff(c['items'], pair[1][1])}", "",
                  "| | 요청 반영(1–5) | 자연스러움(1–5) |", "|---|---|---|", "| 버전 1 | | |", "| 버전 2 | | |", "",
                  "더 나은 쪽(1 / 2 / 비슷함): ", ""]
    out = ROOT / "results/f2/human_eval_sheet.md"
    out.write_text("\n".join(lines) + "\n")
    (PROC / "human_eval_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    print(f"saved {len(picked)} questions to {out}; key in data/processed/human_eval_key.json")
    print("tastes:", {t: sum(1 for x in key if x['taste'] == t) for t in KO})


if __name__ == "__main__":
    main()
