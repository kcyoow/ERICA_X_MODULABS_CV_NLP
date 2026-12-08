"""계산기 양 조절기 보강(D2): 줄이는 요청에도 보정 재료 1개를 더할 수 있게 하고, 계산기 검사로 답을 고른다.

LLM 조건과 같은 규칙 안이다(SYSTEM: 기존 재료의 양 바꾸기 + 꼭 필요하면 소금·설탕·식초·표고버섯가루 중 하나 더하기, 다른 재료로 바꾸기 없음).
D(v1)는 올리는 요청에만 그 맛의 더하기 재료를 썼다. D2는 '더하기 없음'과 네 재료 각각을 시험해, 검사를 모두 통과한 답 중
재료 변화(바뀐 g 합 ÷ 총량)가 가장 작은 것을 고른다. 통과한 답이 없으면 D v1 답을 그대로 쓴다.
후보에 v1이 들어 있으므로 D2 통과 ≥ D 통과는 당연하다. 실패하던 사례를 얼마나 더 푸는지를 본다.
주의: 고르는 계산기와 채점 계산기가 같다(순환). 시스템 안에서 계산기가 스스로 검사하는 것과 같은 구조다.
출력: results/loop/d2.md, data/processed/f2_test_d2.jsonl(로컬 전용)
실행: .venv/bin/python src/d2_eval.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kr_calc import ADDITIVES, KO  # noqa: E402
from kr_eval import score  # noqa: E402
from kr_modify import solve  # noqa: E402
from rag_eval import dpct, pct  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CANDS = [None] + list(ADDITIVES.values())


def best(case: dict) -> dict:
    v1 = case.get("d_items")
    tried = []
    for add in CANDS:
        res = solve(case["items"], case["taste"], float(case["goal"]), add=add)
        if res is not None and res[1]["pass"]:
            tried.append((res[1]["shape"], add, res[0]))
    if tried:
        shape, add, items = min(tried, key=lambda x: x[0])
        return {"d2_items": items, "d2_add": add or "없음", "d2_from": "D2 후보"}
    return {"d2_items": v1, "d2_add": "-", "d2_from": "D v1(통과 후보 없음)"}


def main() -> None:
    cases = [json.loads(l) for l in open(ROOT / "data/processed/f2_test.jsonl")]
    with Pool() as pool:
        out = pool.map(best, cases, chunksize=4)
    d1 = pd.DataFrame([score(c, c.get("d_items")) for c in cases])
    d2 = pd.DataFrame([score(c, o["d2_items"]) for c, o in zip(cases, out)])
    with open(ROOT / "data/processed/f2_test_d2.jsonl", "w") as f:
        for c, o in zip(cases, out):
            f.write(json.dumps(c | o, ensure_ascii=False) + "\n")
    up = [float(c["goal"]) > 0 for c in cases]
    lines = ["# 계산기 양 조절기 보강(D2, 249개 평가 사례)\n",
             "D2 = 줄이는 요청에도 보정 재료 1개(소금·설탕·식초·표고버섯가루)를 더할 수 있게 하고, 계산기 검사를 통과한 답 중 재료 변화가 가장 작은 것을 고름."
             " LLM에게 준 규칙과 같은 범위다. 후보에 D가 들어 있어 D2 ≥ D는 당연하다. 고르는 계산기 = 채점 계산기(순환)."
             " 12/8에 양 조절기를 고친 뒤 다시 풀었다. D(v1) 행은 저장해 둔 고치기 전 답이라, D2 − D에는 양 조절기를 고친 효과(평가 세트 +5개)도 들어 있다.\n",
             "| 조건 | 방향 맞힘 | 모든 검사 통과 |", "|---|---:|---:|",
             f"| D(v1) | {pct(d1['dir_ok'].astype(bool).values)} | {pct(d1['pass'].astype(bool).values)} |",
             f"| D2 | {pct(d2['dir_ok'].astype(bool).values)} | {pct(d2['pass'].astype(bool).values)} |",
             f"\nD2 − D: 방향 {dpct(d2['dir_ok'].values, d1['dir_ok'].values)}, 통과 {dpct(d2['pass'].values, d1['pass'].values)}\n",
             "맛·방향별 통과(D → D2): " + ", ".join(
                 f"{KO[t]} {'올림' if u else '내림'} {100 * d1['pass'][m].mean():.0f}→{100 * d2['pass'][m].mean():.0f}%({m.sum()})"
                 for t in ADDITIVES for u in (False, True)
                 for m in [pd.Series([c['taste'] == t and up[i] == u for i, c in enumerate(cases)])] if m.sum()),
             "\n새로 푼 사례의 더한 재료: " + ", ".join(
                 f"{k} {v}" for k, v in Counter(o["d2_add"] for o, a, b in zip(out, d1["pass"], d2["pass"]) if b and not a).most_common())]
    text = "\n".join(lines)
    (ROOT / "results/loop").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/loop/d2.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
