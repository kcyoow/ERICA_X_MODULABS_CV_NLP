"""Recipe1MSubs 평가 세트 전체(10,747개)에서 빔 서치 후보 10개를 채점하고, 파인튜닝 모델과 원래 모델을 짝지어 비교한다.

후보 이름 → 어휘 번호 잇기와 순위 규칙은 subs_eval.py와 같다(못 이은 후보도 자리 차지, 바꿀 재료 자신은 정답이 아님).
실행: .venv/bin/python src/subs_eval_beam.py  →  results/subs/beam_summary.md, beam_metrics.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from subs_eval import PUBLISHED, lookup  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
RES = ROOT / "results/subs"
RUNS = [("beam_q35_4b.jsonl", "subs_testfull.jsonl", "B Qwen3.5-4B 원래 모델"),
        ("beam_q35_4b_subsft.jsonl", "subs_testfull.jsonl", "Qwen3.5-4B Recipe1MSubs 파인튜닝"),
        ("beam_q35_4b_mtl.jsonl", "subs_testfull.jsonl", "Qwen3.5-4B 여러 과제 함께 파인튜닝"),
        ("beam_q38_27b.jsonl", "subs_testfull.jsonl", "A Qwen3.8-27B 원래 모델(4비트)"),
        ("beam_q38_27b_subsft.jsonl", "subs_testfull.jsonl", "Qwen3.8-27B Recipe1MSubs 파인튜닝(4비트 QLoRA)")]
# B 말고 다른 짝끼리의 비교(앞이 뒤보다 얼마나 나은가)
PAIRS = [("Qwen3.8-27B Recipe1MSubs 파인튜닝(4비트 QLoRA)", "A Qwen3.8-27B 원래 모델(4비트)"),
         ("Qwen3.5-4B Recipe1MSubs 파인튜닝", "A Qwen3.8-27B 원래 모델(4비트)"),
         ("Qwen3.8-27B Recipe1MSubs 파인튜닝(4비트 QLoRA)", "Qwen3.5-4B Recipe1MSubs 파인튜닝")]


def score(samples: list[dict], cands: dict[int, list[str]], w2i: dict, drop_unmapped: bool = False) -> pd.DataFrame:
    """drop_unmapped: 어휘에 못 이은 후보를 빼고 다시 줄 세운다(이름 형식만 고쳤을 때의 최선)."""
    rows = []
    for s in samples:
        names = cands.get(s["row"], [])[:10]
        ids = [lookup(n, w2i) for n in names]
        top1_mapped = bool(ids) and ids[0] is not None
        if drop_unmapped:
            ids = [i for i in ids if i is not None]
        tg = set(s["target_idx"])
        pos = next((k + 1 for k, i in enumerate(ids) if i is not None and i in tg and i != s["source_idx"]), None)
        rows.append({"row": s["row"], "hit1": float(pos is not None and pos <= 1), "hit3": float(pos is not None and pos <= 3),
                     "hit10": float(pos is not None and pos <= 10), "rr": 1.0 / pos if pos else 0.0,
                     "n_cands": len(names), "mapped": sum(i is not None for i in ids), "top1_mapped": top1_mapped})
    return pd.DataFrame(rows).set_index("row")


def boot(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    w2i = json.load(open(PROC / "subs_vocab.json"))
    scored, inputs, lines = {}, {}, ["**Recipe1MSubs 평가 세트 전체(10,747개), 빔 서치 후보 10개 — 값은 %, [95% 구간]**\n",
                         "| 모델 | Hit@1 | Hit@3 | Hit@10 | MRR@10 | 어휘 연결률 |", "|---|---:|---:|---:|---:|---:|"]
    for fname, sname, lab in RUNS:
        p = RES / "raw" / fname
        if not p.exists():
            continue
        samples = [json.loads(l) for l in open(PROC / sname)]
        cands = {json.loads(l)["row"]: json.loads(l)["cands"] for l in open(p)}
        d = score(samples, cands, w2i)
        scored[lab], inputs[lab] = d, (samples, cands)
        cells = []
        for k in ["hit1", "hit3", "hit10", "rr"]:
            lo, hi = boot(d[k].values)
            cells.append(f"{100 * d[k].mean():.1f} [{100 * lo:.1f}, {100 * hi:.1f}]")
        lines.append(f"| {lab} | " + " | ".join(cells) + f" | {100 * d['mapped'].sum() / max(1, d['n_cands'].sum()):.0f}% |")
    for name, h1, h3, h10, mrr in PUBLISHED:
        lines.append(f"| 공개: {name} | {h1:.1f} | {h3:.1f} | {h10:.1f} | {mrr:.1f} (전체 순위) | — |")
    base = scored.get("B Qwen3.5-4B 원래 모델")
    if base is not None:
        lines += ["\n**원래 모델과의 짝지은 차이(%p) [95% 구간]**\n", "| 모델 | Hit@1 | Hit@3 | Hit@10 | MRR@10 |", "|---|---:|---:|---:|---:|"]
        for lab, d in scored.items():
            if lab == "B Qwen3.5-4B 원래 모델":
                continue
            cells = []
            for k in ["hit1", "hit3", "hit10", "rr"]:
                x = (d[k] - base.loc[d.index, k]).values
                lo, hi = boot(x)
                cells.append(f"{100 * x.mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
            lines.append(f"| {lab} − 원래 | " + " | ".join(cells) + " |")
    extra = [(a, b) for a, b in PAIRS if a in scored and b in scored]
    if extra:
        lines += ["\n**다른 짝의 차이(%p) [95% 구간]** — 모델 크기와 파인튜닝 중 무엇이 더 큰지\n",
                  "| 비교 | Hit@1 | Hit@3 | Hit@10 | MRR@10 |", "|---|---:|---:|---:|---:|"]
        for a, b in extra:
            cells = []
            for k in ["hit1", "hit3", "hit10", "rr"]:
                x = (scored[a][k] - scored[b].loc[scored[a].index, k]).values
                lo, hi = boot(x)
                cells.append(f"{100 * x.mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
            lines.append(f"| {a} − {b} | " + " | ".join(cells) + " |")
    if base is not None:
        lab0 = "B Qwen3.5-4B 원래 모델"
        bd = score(*inputs[lab0], w2i, drop_unmapped=True)
        lines += ["\n**이름 형식 점검** — 파인튜닝이 벤치마크 어휘의 이름 형식만 배워서 오른 것인지 본다\n",
                  f"- 원래 모델의 1위 후보가 어휘에 이어지는 비율: {100 * base['top1_mapped'].mean():.1f}%. "
                  f"어휘에 못 이은 후보를 빼고 다시 줄 세우면(형식만 고친 최선의 경우) Hit@1 {100 * base['hit1'].mean():.1f} → "
                  f"{100 * bd['hit1'].mean():.1f}, Hit@10 {100 * base['hit10'].mean():.1f} → {100 * bd['hit10'].mean():.1f}."]
        for lab, d in scored.items():
            if lab == lab0:
                continue
            both = (d["top1_mapped"] & base.loc[d.index, "top1_mapped"]).values
            x = (d["hit1"] - base.loc[d.index, "hit1"]).values[both]
            lo, hi = boot(x)
            y = (d["hit1"] - bd.loc[d.index, "hit1"]).values
            lo2, hi2 = boot(y)
            lines.append(f"- {lab}: 두 모델의 1위 후보가 모두 어휘에 이어진 예제 {both.sum():,}개에서 Hit@1 차이 "
                         f"{100 * x.mean():+.1f}%p [{100 * lo:+.1f}, {100 * hi:+.1f}]. 형식만 고친 원래 모델과의 Hit@1 차이 "
                         f"{100 * y.mean():+.1f}%p [{100 * lo2:+.1f}, {100 * hi2:+.1f}].")
    lines.append("\n두 모델 모두 같은 질문('가장 좋은 대체 재료 하나')과 같은 디코딩(빔 10개)을 쓴다. 공개 값은 같은 평가 세트 전체 기준이고, MRR은 공개 값이 어휘 전체 순위, 우리 값은 후보 10개 안이다. "
                 "정답 세기는 GISMo 논문(Fatemi 외 2023, 2절)과 같다: 같은 레시피·같은 바꿀 재료의 정답이 여러 개면 모두 정답으로 친다. "
                 "바꿀 재료 자신은 정답이 아니고, 우리 후보 목록에서는 자리를 차지한다(GISMo는 순위에서 뺌 → 우리 쪽이 조금 불리).")
    if any("27B" in lab for lab in scored):
        lines.append("\n27B는 A100 40 GB에 맞추려고 4비트(NF4)로 불러 평가했고, 27B 파인튜닝도 4비트 모델 위에 LoRA를 붙인 QLoRA다. "
                     "4B는 모두 bf16이다. 같은 질문, 같은 학습 데이터, 같은 LoRA 설정(r 16, alpha 32, 학습률 2e-4)과 같은 스텝(64개 × 767스텝, 1 에폭)을 썼고, 27B는 Colab, 4B는 Modal의 A100에서 돌렸다.")
    text = "\n".join(lines)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "beam_summary.md").write_text(text + "\n")
    pd.DataFrame({lab: {k: 100 * d[k].mean() for k in ["hit1", "hit3", "hit10", "rr"]} for lab, d in scored.items()}).T.to_csv(RES / "beam_metrics.csv")
    print(text)


if __name__ == "__main__":
    main()
