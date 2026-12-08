"""질문 ③ 채점: 평가 사례(f2_test.jsonl, 레시피 83개 × 요청 3개)에 대한 조건 A·B·C·D의 답을 한식 계산기로 잰다.

조건  A = Qwen3.8-27B 프롬프트, B = Qwen3.5-4B 프롬프트, C = Qwen3.5-4B F2 파인튜닝, D = 파이프라인 D(양 조절기)
답 읽기: JSON {"ingredients": [{"name", "grams"}], ...}. 못 읽거나 재료 목록이 없으면 형식 실패(모든 지표 실패로 셈).
재료 이름은 kr_calc.clean으로 다듬어 원래 재료와 맞춘다. 원래에 없는 이름은 새 재료로 보고 성분은 계산기로 찾는다.
지표(사례마다, kr_modify.checks와 같은 기준)
  방향 맞힘: 요청한 맛 변화가 요청 방향이고 크기 2% 이상
  크기 오차: |변화 − 목표| (%p),  다른 맛: 요청하지 않은 맛 |변화| 평균,  모양: Σ|Δg| ÷ Σ원래 g,  바뀐 재료 수
  모두 통과: 방향 + 크기 오차 ≤ 5%p + 다른 맛 ≤ 5% + 원래 거의 없던 맛이 새로 생기지 않음 + 바뀐 재료 ≤ 3 + 총량 변화 ≤ 10%
  (12/8 수정: '새로 생기는 맛' 검사를 더했고, 원래 재료도 이름별로 합쳐서 센다. 이전 수치는 이 둘이 빠진 채점이다.)
주의: 채점 계산기는 D가 쓰는 것과 같아서 D에 유리하다(순환). 사람 평가로 따로 확인한다(4.3절).
실행: .venv/bin/python src/kr_eval.py  →  results/f2/summary.md, results/f2/cases.csv
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kr_calc import KO, clean, comp, vector  # noqa: E402
from kr_modify import checks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
RAW = ROOT / "results/f2/raw"
OUT = ROOT / "results/f2"
COND = {"A": ("f2_q38_27b_answer.jsonl", "A Qwen3.8-27B 프롬프트"), "B": ("f2_q35_4b_base.jsonl", "B Qwen3.5-4B 프롬프트"),
        "C": ("f2_q35_4b_ft.jsonl", "C Qwen3.5-4B F2 파인튜닝"),
        "M": ("f2_q35_4b_mtl.jsonl", "M Qwen3.5-4B 세 과제 함께 학습(MTL)"), "D": (None, "D 양 조절기(계산기 기반)")}


def parse(text: str) -> list[dict] | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    ing = d.get("ingredients") if isinstance(d, dict) else None
    if not isinstance(ing, list):
        return None
    out = []
    for i in ing:
        try:
            n, g = clean(str(i["name"])), float(i["grams"])
        except (KeyError, TypeError, ValueError):
            continue
        if n and g >= 0:
            out.append({"name": n, "grams": g})
    return out or None


def score(case: dict, items1: list[dict] | None) -> dict:
    items0 = case["items"]
    if items1 is None:
        return {"format_ok": False, "dir_ok": False, "pass": False}
    agg = {}
    for i in items1:  # 같은 이름이 두 번 나오면 합친다
        agg[i["name"]] = agg.get(i["name"], 0) + i["grams"]
    items1 = [{"name": n, "grams": g} for n, g in agg.items() if g > 0]
    r = checks(vector(items0), vector(items1), items0, items1, case["taste"], case["goal"])
    names0 = {i["name"] for i in items0}
    r["new_unknown"] = sum(1 for i in items1 if i["name"] not in names0 and not comp(i["name"])[6])
    r["removed"] = len(names0 - {i["name"] for i in items1})
    r["format_ok"] = True
    return r


def boot(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = [np.nanmean(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return float(np.nanpercentile(m, 2.5)), float(np.nanpercentile(m, 97.5))


def main() -> None:
    cases = [json.loads(l) for l in open(PROC / "f2_test.jsonl")]
    rows = []
    for c_key, (fname, lab) in COND.items():
        if fname is None:
            outs = [c.get("d_items") for c in cases]
        else:
            p = RAW / fname
            if not p.exists():
                continue
            texts = {json.loads(l)["case"]: json.loads(l)["text"] for l in open(p)}
            outs = [parse(texts.get(k, "")) for k in range(len(cases))]
        for k, (c, o) in enumerate(zip(cases, outs)):
            r = score(c, o)
            r.update(cond=c_key, case=k, taste=c["taste"], goal=c["goal"])
            rows.append(r)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "cases.csv", index=False)

    lines = [f"**질문 ③: 평가 사례 {len(cases)}개(레시피 83개 × 요청 3개), 한식 계산기로 채점**\n",
             "| 조건 | 형식 성공 | 방향 맞힘 [95% 구간] | 크기 오차 중앙값 | 다른 맛 변화 평균 | 모양 변화 중앙값 | 바뀐 재료 수 | 모두 통과 [95% 구간] | 모르는 새 재료 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c_key, (_, lab) in COND.items():
        d = df[df["cond"] == c_key]
        if d.empty:
            continue
        ok = d[d["format_ok"]]
        dr, ps = d["dir_ok"].astype(float).values, d["pass"].astype(float).values
        lo1, hi1 = boot(dr)
        lo2, hi2 = boot(ps)
        lines.append(f"| {lab} | {d['format_ok'].mean() * 100:.0f}% | {dr.mean() * 100:.0f}% [{lo1 * 100:.0f}, {hi1 * 100:.0f}] | "
                     f"{ok['err'].median() * 100:.1f}%p | {ok['other_mean'].mean() * 100:.1f}% | {ok['shape'].median() * 100:.1f}% | "
                     f"{ok['n_changed'].mean():.1f} | {ps.mean() * 100:.0f}% [{lo2 * 100:.0f}, {hi2 * 100:.0f}] | {ok['new_unknown'].sum():.0f} |")
    lines += ["\n**맛별 방향 맞힘(%)**\n", "| 조건 | " + " | ".join(KO[t] for t in ["salty", "sweet", "umami", "sour"]) + " |",
              "|---|---:|---:|---:|---:|"]
    for c_key, (_, lab) in COND.items():
        d = df[df["cond"] == c_key]
        if d.empty:
            continue
        cells = [f"{d[d['taste'] == t]['dir_ok'].mean() * 100:.0f}" for t in ["salty", "sweet", "umami", "sour"]]
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    lines += ["\n**짝지은 차이(같은 사례끼리, %p) [95% 구간]**\n", "| 비교 | 방향 맞힘 | 모두 통과 |", "|---|---:|---:|"]
    piv = {k: df[df["cond"] == k].set_index("case") for k in df["cond"].unique()}
    for a, b in [("C", "B"), ("C", "A"), ("A", "B"), ("D", "C"), ("M", "B"), ("M", "C")]:
        if a not in piv or b not in piv:
            continue
        cells = []
        for col in ["dir_ok", "pass"]:
            x = (piv[a][col].astype(float) - piv[b][col].astype(float)).values
            lo, hi = boot(x)
            cells.append(f"{x.mean() * 100:+.0f} [{lo * 100:+.0f}, {hi * 100:+.0f}]")
        lines.append(f"| {a} − {b} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    (OUT / "summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
