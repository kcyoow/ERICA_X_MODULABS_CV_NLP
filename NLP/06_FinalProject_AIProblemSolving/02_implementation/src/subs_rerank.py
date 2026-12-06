"""재료 대체 후보를 오미 벡터로 다시 줄 세우면 Recipe1MSubs 점수가 오르는가.

후보 목록: B(Qwen3.5-4B)와 A(Qwen3.8-27B)가 쓴 후보 10개(results/subs/raw/subs_*.jsonl).
오미 점수: 원래 재료와 각 후보를 B(프롬프트)와 C(파인튜닝)로 매긴 값(results/subs/raw/name_tastes.json).
정렬 방법(조절할 숫자 없음):
  원래       모델이 쓴 순서
  맛만       원래 재료와 오미 벡터 거리(유클리드, 0–100점)가 가까운 순. 같으면 원래 순서
  합치기     원래 순위 + 맛 거리 순위의 합이 작은 순. 같으면 원래 순서
후보 10개 안에서 순서만 바꾸므로 Hit@10은 그대로다. Hit@1·3, MRR@10과 원래 순서 대비 차이(짝지은 부트스트랩)를 낸다.
진단: 정답 후보가 목록에 있을 때, 정답이 오답보다 원래 재료와 맛이 가까운 쌍의 비율(0.5면 맛 신호 없음).
실행: .venv/bin/python src/subs_rerank.py  →  results/subs/rerank.md, rerank.csv
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from subs_eval import lookup, parse_list  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
RES = ROOT / "results/subs"
GEN = {"q35_4b": "B 4B 후보", "q38_27b": "A 27B 후보"}
SCORER = {"B": "B 프롬프트 오미", "C": "C 파인튜닝 오미"}


def clean(n: str) -> str:
    return re.sub(r"[\[\]\"']", "", n).strip().lower()


def rank_metrics(pos: int | None) -> tuple[float, float, float]:
    if pos is None:
        return 0.0, 0.0, 0.0
    return float(pos <= 1), float(pos <= 3), 1.0 / pos


def main() -> None:
    samples = [json.loads(l) for l in open(PROC / "subs_test1000.jsonl")]
    w2i = json.load(open(PROC / "subs_vocab.json"))
    tastes = json.load(open(RES / "raw" / "name_tastes.json"))
    rows, diag = [], []
    for g, glab in GEN.items():
        outs = {json.loads(l)["row"]: json.loads(l)["text"] for l in open(RES / "raw" / f"subs_{g}.jsonl")}
        for s in samples:
            names = [clean(n) for n in parse_list(outs.get(s["row"], ""))[:10]]
            ids = [lookup(n, w2i) for n in names]
            correct = [i is not None and i in set(s["target_idx"]) and i != s["source_idx"] for i in ids]
            src = s["source"].replace("_", " ")
            for sc in SCORER:
                sv = tastes.get(src, {}).get(sc)
                dist = []
                for n in names:
                    cv = tastes.get(n, {}).get(sc)
                    ok = sv is not None and cv is not None and np.isfinite(sv).all() and np.isfinite(cv).all()
                    dist.append(float(np.linalg.norm(np.array(sv) - np.array(cv))) if ok else np.inf)
                orig = list(range(len(names)))
                by_taste = sorted(orig, key=lambda k: (dist[k], k))
                taste_rank = {k: r for r, k in enumerate(by_taste)}
                fused = sorted(orig, key=lambda k: (k + taste_rank[k], k))
                for meth, order in [("원래", orig), ("맛만", by_taste), ("합치기", fused)]:
                    pos = next((r + 1 for r, k in enumerate(order) if correct[k]), None)
                    h1, h3, rr = rank_metrics(pos)
                    rows.append({"gen": glab, "scorer": SCORER[sc], "method": meth, "row": s["row"],
                                 "hit1": h1, "hit3": h3, "rr": rr})
                good = [dist[k] for k in orig if correct[k] and np.isfinite(dist[k])]
                bad = [dist[k] for k in orig if not correct[k] and ids[k] is not None and np.isfinite(dist[k])]
                if good and bad:
                    d = min(good)
                    diag.append({"gen": glab, "scorer": SCORER[sc],
                                 "pair_acc": float(np.mean([1.0 if d < b else 0.5 if d == b else 0.0 for b in bad]))})
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(0)
    out, lines = [], ["**후보 10개를 오미 벡터로 다시 줄 세운 결과 (Recipe1MSubs 표본 1,000개, %)**\n",
                      "| 후보 | 오미 점수 | 정렬 | Hit@1 | Hit@3 | MRR@10 | Hit@1 차이 [95% 구간] |",
                      "|---|---|---|---:|---:|---:|---:|"]
    for (g, sc), d in df.groupby(["gen", "scorer"], sort=False):
        base = d[d["method"] == "원래"].set_index("row")
        for meth in ["원래", "맛만", "합치기"]:
            x = d[d["method"] == meth].set_index("row").loc[base.index]
            diff = (x["hit1"] - base["hit1"]).values
            bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
            r = {"gen": g, "scorer": sc, "method": meth, "hit1": 100 * x["hit1"].mean(), "hit3": 100 * x["hit3"].mean(),
                 "mrr10": 100 * x["rr"].mean(), "d_hit1": 100 * diff.mean(),
                 "d_lo": 100 * np.percentile(bs, 2.5), "d_hi": 100 * np.percentile(bs, 97.5)}
            out.append(r)
            dtxt = "—" if meth == "원래" else f"{r['d_hit1']:+.1f} [{r['d_lo']:+.1f}, {r['d_hi']:+.1f}]"
            lines.append(f"| {g} | {sc} | {meth} | {r['hit1']:.1f} | {r['hit3']:.1f} | {r['mrr10']:.1f} | {dtxt} |")
    dg = pd.DataFrame(diag).groupby(["gen", "scorer"], sort=False)["pair_acc"].agg(["mean", "count"]).reset_index()
    lines += ["\n**진단: 정답 후보가 오답 후보보다 원래 재료와 맛이 가까운 비율** (0.5 = 맛 신호 없음)\n",
              "| 후보 | 오미 점수 | 비율 | 표본 수 |", "|---|---|---:|---:|"]
    lines += [f"| {r.gen} | {r.scorer} | {r['mean']:.2f} | {int(r['count'])} |" for _, r in dg.iterrows()]
    RES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(RES / "rerank.csv", index=False)
    text = "\n".join(lines)
    (RES / "rerank.md").write_text(text + "\n")
    print(text)
    miss = sum(1 for n in json.load(open(PROC / "subs_names.json")) if n not in tastes)
    print(f"\nnames without scores: {miss}")


if __name__ == "__main__":
    main()
