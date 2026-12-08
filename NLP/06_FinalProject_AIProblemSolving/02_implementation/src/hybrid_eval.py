"""LLM이 고르고 계산기가 양을 맞추기(③ 레시피 바꾸기, CPU, 이미 받은 LLM 답을 다시 씀).

사례마다 LLM 답에서 '바꾼 재료'(양이 바뀌었거나 뺀 원래 재료)와 '더한 재료'(소금·설탕·식초·표고버섯가루 중 처음 것)를 읽고,
계산기 양 조절기(kr_modify.solve)가 그 재료만으로 양을 다시 정한다. LLM이 아무것도 안 바꿨거나 답을 못 읽으면 실패로 센다(대체 없음).
'+ D2로 대체'는 계산기 검사를 통과하지 못하면 D2 답을 쓰는 시스템이다(앱에서 실제로 쓸 수 있는 형태).
같은 249개 평가 사례, 짝지은 부트스트랩 95% 구간. 고르는 계산기와 채점 계산기가 같다(순환).
입력: results/rag/raw/f2_*_answer.jsonl, results/f2/raw/f2_q35_4b_ft.jsonl, results/loop/raw/(있으면), data/processed/f2_test_d2.jsonl(src/d2_eval.py)
출력: results/loop/hybrid.md
실행: .venv/bin/python src/hybrid_eval.py
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kr_calc import ADDITIVES  # noqa: E402
from kr_eval import parse, score  # noqa: E402
from kr_modify import by_name, is_changed, solve  # noqa: E402
from rag_eval import dpct, pct  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ADDS = list(ADDITIVES.values())
SOURCES = {"4B 프롬프트만(P)": "results/rag/raw/f2_q35_4b_P_answer.jsonl",
           "4B 계산기 정보(T)": "results/rag/raw/f2_q35_4b_T_answer.jsonl",
           "4B 계산기 정보 + 사례(TR)": "results/rag/raw/f2_q35_4b_TR_answer.jsonl",
           "C 4B 파인튜닝": "results/f2/raw/f2_q35_4b_ft.jsonl",
           "Claude 프롬프트만(P)": "results/rag/raw/f2_claude_opus55_P_answer.jsonl",
           "Claude 계산기 정보(T)": "results/rag/raw/f2_claude_opus55_T_answer.jsonl"}


def choice(case: dict, items1: list[dict] | None) -> tuple[set[str], str | None] | None:
    if items1 is None:
        return None
    g0, g1 = by_name(case["items"]), by_name(items1)  # 같은 이름이 두 번 나오는 레시피도 이름별 합으로 비교
    only = {n for n in g0 if is_changed(g0[n], g1.get(n, 0))}
    add = next((n for n in g1 if n not in g0 and n in ADDS and g1[n] > 0), None)
    return (only, add) if only or add else None


def hybrid(args: tuple[dict, str]) -> list[dict] | None:
    case, text = args
    ch = choice(case, parse(text))
    if ch is None:
        return None
    res = solve(case["items"], case["taste"], float(case["goal"]), add=ch[1], only=ch[0])
    return res[0] if res is not None else None


def main() -> None:
    cases = [json.loads(l) for l in open(ROOT / "data/processed/f2_test_d2.jsonl")]
    srcs = dict(SOURCES)
    for cond in ["TRS", "TS"]:  # 계산기 피드백 실험의 주 조건(있으면)
        for r in range(9, 0, -1):
            p = f"results/loop/raw/f2_q35_4b_{cond}_r{r}_answer.jsonl"
            if (ROOT / p).exists():
                srcs[f"4B {cond} {r}번 고침"] = p
                break
    d1 = pd.DataFrame([score(c, c.get("d_items")) for c in cases])
    d2 = pd.DataFrame([score(c, c.get("d2_items")) for c in cases])
    lines = ["# LLM이 고르고 계산기가 양을 맞추기 (③, 249개, CPU)\n",
             "LLM 답에서 바꾼 재료와 더한 재료만 골라, 계산기 양 조절기가 그 재료로 양을 다시 정한다. "
             "'+ D2 대체' = 계산기 검사를 통과하지 못하면 D2 답을 쓴다. 고르는 계산기 = 채점 계산기(순환). "
             "12/8에 고친 양 조절기로 다시 풀었다: 양념이 아닌 재료는 0.7~1.3배 안에서만 움직이고, 없던 맛을 만들지 않는다.\n",
             "| LLM | LLM 답 그대로 | LLM이 고르고 계산기가 양 | + D2 대체 | 바뀐 재료 중앙값(LLM → 조합) |", "|---|---:|---:|---:|---:|"]
    diffs = []
    with Pool() as pool:
        for name, rel in srcs.items():
            p = ROOT / rel
            if not p.exists():
                continue
            texts = {json.loads(l)["case"]: json.loads(l)["text"] for l in open(p)}
            raw = pd.DataFrame([score(c, parse(texts.get(i, ""))) for i, c in enumerate(cases)])
            hy_items = pool.map(hybrid, [(c, texts.get(i, "")) for i, c in enumerate(cases)], chunksize=4)
            hy = pd.DataFrame([score(c, h) for c, h in zip(cases, hy_items)])
            fb = pd.DataFrame([score(c, h if s else c.get("d2_items")) for c, h, s in zip(cases, hy_items, hy["pass"])])
            n0 = raw.loc[raw["format_ok"].astype(bool), "n_changed"].median()
            n1 = hy.loc[hy["format_ok"].astype(bool), "n_changed"].median()
            lines.append(f"| {name} | {pct(raw['pass'].astype(bool).values)} | {pct(hy['pass'].astype(bool).values)} | "
                         f"{pct(fb['pass'].astype(bool).values)} | {n0:.0f} → {n1:.0f} |")
            diffs.append(f"| {name} | {dpct(hy['pass'].values, raw['pass'].values)} | {dpct(hy['pass'].values, d2['pass'].values)} | "
                         f"{dpct(fb['pass'].values, d2['pass'].values)} |")
    lines += [f"\n참고: 계산기만 쓴 D {pct(d1['pass'].astype(bool).values)}, D2 {pct(d2['pass'].astype(bool).values)}",
              "\n짝지은 차이(모든 검사 통과, %p)\n", "| LLM | 조합 − LLM 답 그대로 | 조합 − D2 | 조합+D2 대체 − D2 |", "|---|---:|---:|---:|"] + diffs
    text = "\n".join(lines)
    (ROOT / "results/loop/hybrid.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
