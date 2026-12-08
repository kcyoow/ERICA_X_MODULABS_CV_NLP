"""계산기 양 조절기가 양념뿐 아니라 모든 재료의 양을 바꿀 수 있으면(D3) 계산기 검사를 얼마나 더 통과하나.

D2(src/d2_eval.py)는 양념 재료(is_lever)만 움직이고 보정 재료 1개를 더할 수 있다. D3는 레시피의 모든 재료를 움직일 수 있게 하고
(kr_modify.solve의 only = 모든 재료 이름), 더하기 후보는 D2와 같다(없음 + 소금·설탕·식초·표고버섯가루).
D2 답과 모든 재료 후보 중 계산기 검사(kr_eval.score, 이름별 합)를 통과한 답에서 재료 변화가 가장 작은 것을 고른다.
뜻: 계산기 검사에는 '요리로 자연스러운가'가 없다. 감자·우유 같은 주재료를 맛 조절에 써도 통과한다. 새로 푼 사례의 예를 함께 적는다.
고르는 계산기 = 채점 계산기(순환). 사람 평가가 필요하다.
입력: data/processed/f2_test_d2.jsonl(src/d2_eval.py)
출력: results/loop/d3.md
실행: .venv/bin/python src/d3_eval.py
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kr_calc import ADDITIVES, KO  # noqa: E402
from kr_eval import score  # noqa: E402
from kr_modify import is_changed, is_lever, solve  # noqa: E402
from rag_eval import dpct, pct  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CANDS = [None] + list(ADDITIVES.values())


def best(case: dict) -> list[dict] | None:
    names = {i["name"] for i in case["items"]}
    tried = []
    d2 = case.get("d2_items")
    if d2 is not None and score(case, d2)["pass"]:
        tried.append((score(case, d2)["shape"], d2))
    for add in CANDS:
        res = solve(case["items"], case["taste"], float(case["goal"]), add=add, only=names)
        if res is not None:
            s = score(case, res[0])
            if s["pass"]:
                tried.append((s["shape"], res[0]))
    return min(tried, key=lambda x: x[0])[1] if tried else d2


def sums(items: list[dict]) -> dict:
    g = {}
    for i in items:
        g[i["name"]] = g.get(i["name"], 0) + i["grams"]
    return g


def main() -> None:
    cases = [json.loads(l) for l in open(ROOT / "data/processed/f2_test_d2.jsonl")]
    with Pool() as pool:
        d3_items = pool.map(best, cases, chunksize=2)
    d2 = pd.DataFrame([score(c, c.get("d2_items")) for c in cases])
    d3 = pd.DataFrame([score(c, it) for c, it in zip(cases, d3_items)])
    new = [(c, it) for c, it, a, b in zip(cases, d3_items, d2["pass"].astype(bool), d3["pass"].astype(bool)) if b and not a]
    non_season = 0
    examples = []
    for c, it in new:
        g0, g1 = sums(c["items"]), sums(it)
        moved = [n for n in list(g0) + [n for n in g1 if n not in g0] if is_changed(g0.get(n, 0), g1.get(n, 0))]
        non_season += any(n in g0 and not is_lever(n) for n in moved)
        examples.append(f"- {c.get('title', '')} ({KO[c['taste']]} {float(c['goal']):+.0%}): "
                        + ", ".join(f"{n} {g0.get(n, 0):g} → {g1.get(n, 0):g} g" for n in moved))
    lines = ["# 계산기가 모든 재료를 움직이면(D3, 249개 평가 사례)\n",
             "D2는 양념 재료만 움직인다. D3는 모든 재료를 움직일 수 있다(더하기 후보는 같음). 통과한 답 중 재료 변화가 가장 작은 것. "
             "12/8부터 양념이 아닌 재료는 0.7~1.3배 안에서만 움직인다(그 전 D3는 범위 제한이 없었다). "
             "고르는 계산기 = 채점 계산기(순환).\n",
             "| 조건 | 방향 맞힘 | 모든 검사 통과 |", "|---|---:|---:|",
             f"| D2 | {pct(d2['dir_ok'].astype(bool).values)} | {pct(d2['pass'].astype(bool).values)} |",
             f"| D3 | {pct(d3['dir_ok'].astype(bool).values)} | {pct(d3['pass'].astype(bool).values)} |",
             f"\nD3 − D2: 통과 {dpct(d3['pass'].values, d2['pass'].values)}. 새로 푼 사례 {len(new)}개 중 양념이 아닌 원래 재료를 바꾼 것 {non_season}개.\n",
             "새로 푼 사례(요리로 자연스러운지는 계산기가 보지 않는다):\n"] + examples
    text = "\n".join(lines)
    (ROOT / "results/loop/d3.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
