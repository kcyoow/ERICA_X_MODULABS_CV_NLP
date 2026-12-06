"""Recipe1MSubs 표본 1,000개에서 LLM 대체 후보를 채점한다(Hit@1·3·10, MRR@10, 부트스트랩 95% 구간).

- 모델이 쓴 이름을 어휘(이름 → 재료 번호)에 잇는다: 소문자·밑줄로 바꾼 뒤 그대로, 복수형 떼기, 손질 수식어 떼기 순서.
- 어휘에 못 이은 답과 바꿀 재료 자신도 순위 자리는 그대로 차지한다(유리하게 세지 않는다).
- 같은 레시피·같은 재료에 정답이 여럿이면 하나만 맞혀도 정답이다(GISMo 평가와 같음).
- MRR은 후보 10개 안에서만 잰다(MRR@10). GISMo의 MRR은 어휘 전체 순위라 조금 더 높게 나올 수 있다.
실행: .venv/bin/python src/subs_eval.py  →  results/subs/summary.md, results/subs/metrics.csv
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
RES = ROOT / "results/subs"
LABEL = {"q35_4b": "Qwen3.5-4B 프롬프트 (B)", "q38_27b": "Qwen3.8-27B 프롬프트 (A)",
         "q35_4b_f2ft": "Qwen3.5-4B F2 파인튜닝 (C)"}
PUBLISHED = [  # 전체 평가 세트 10,747개 기준 공개 값(%)
    ("GISMo (2025 논문 비교표 기준)", 20.56, 35.89, 54.27, 31.51),
    ("Mistral 7B 파인튜닝 SFT (2025)", 22.04, 33.66, 40.96, 28.83),
]
PREFIX = ("fresh_", "chopped_", "dried_", "ground_", "minced_", "sliced_", "diced_", "grated_", "shredded_",
          "frozen_", "canned_", "raw_", "cooked_", "whole_", "large_", "small_")


def parse_list(text: str) -> list[str]:
    m = re.search(r"\[.*?\]", text or "", re.S)
    if m:
        try:
            v = json.loads(m.group(0))
            return [str(x) for x in v if isinstance(x, (str, int, float))]
        except json.JSONDecodeError:
            pass
    items = re.split(r"[\n,]", text or "")
    return [re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", x).strip(" \"'") for x in items if x.strip()]


def norm(x: str) -> str:
    x = re.sub(r"\(.*?\)", "", x.lower())
    x = re.sub(r"[^a-z0-9%& ]+", " ", x)
    return re.sub(r"\s+", "_", x.strip())


def lookup(name: str, w2i: dict) -> int | None:
    x = norm(name)
    cands = [x]
    if x.endswith("es"):
        cands.append(x[:-2])
    if x.endswith("s"):
        cands.append(x[:-1])
    for p in PREFIX:
        if x.startswith(p):
            cands.append(x[len(p):])
    return next((w2i[c] for c in cands if c in w2i), None)


def score(samples: list[dict], outs: dict[int, str], w2i: dict) -> pd.DataFrame:
    rows = []
    for s in samples:
        names = parse_list(outs.get(s["row"], ""))[:10]
        ids = [lookup(n, w2i) for n in names]
        mapped = sum(i is not None for i in ids)
        targets = set(s["target_idx"])
        rank = next((k + 1 for k, i in enumerate(ids) if i is not None and i in targets and i != s["source_idx"]), None)
        rows.append({"row": s["row"], "n_names": len(names), "mapped": mapped,
                     "hit1": rank is not None and rank <= 1, "hit3": rank is not None and rank <= 3,
                     "hit10": rank is not None and rank <= 10, "rr": 1 / rank if rank else 0.0})
    return pd.DataFrame(rows)


def ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    samples = [json.loads(l) for l in open(PROC / "subs_test1000.jsonl")]
    w2i = json.load(open(PROC / "subs_vocab.json"))
    lines, table = [], []
    for tag, lab in LABEL.items():
        p = RES / "raw" / f"subs_{tag}.jsonl"
        if not p.exists():
            continue
        outs = {json.loads(l)["row"]: json.loads(l)["text"] for l in open(p)}
        d = score(samples, outs, w2i)
        r = {"model": lab, "n": len(d)}
        for k in ["hit1", "hit3", "hit10", "rr"]:
            v = d[k].astype(float).values
            lo, hi = ci(v)
            r[k], r[k + "_lo"], r[k + "_hi"] = 100 * v.mean(), 100 * lo, 100 * hi
        r["map_rate"] = 100 * d["mapped"].sum() / max(1, d["n_names"].sum())
        r["parse_fail"] = 100 * (d["n_names"] == 0).mean()
        table.append(r)
    df = pd.DataFrame(table)
    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(RES / "metrics.csv", index=False)
    lines.append("**Recipe1MSubs 평가 세트 표본 1,000개 — 값은 %, [95% 구간]**\n")
    lines.append("| 모델 | Hit@1 | Hit@3 | Hit@10 | MRR@10 | 어휘 연결률 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for _, r in df.iterrows():
        cell = lambda k: f"{r[k]:.1f} [{r[k + '_lo']:.1f}, {r[k + '_hi']:.1f}]"
        lines.append(f"| {r['model']} | {cell('hit1')} | {cell('hit3')} | {cell('hit10')} | {cell('rr')} | {r['map_rate']:.0f}% |")
    for name, h1, h3, h10, mrr in PUBLISHED:
        lines.append(f"| {name} | {h1:.1f} | {h3:.1f} | {h10:.1f} | {mrr:.1f} (전체 순위) | — |")
    lines.append("\n공개 값은 전체 평가 세트(10,747개) 결과이고, LLM 파인튜닝 값은 레시피 제목도 넣은 결과다. 우리 표본은 제목 없이 재료 목록만 준다.")
    text = "\n".join(lines)
    (RES / "summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
