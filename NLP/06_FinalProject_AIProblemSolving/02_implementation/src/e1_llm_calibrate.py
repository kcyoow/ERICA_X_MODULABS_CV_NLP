"""질문 ② 기준선: 파인튜닝 없이 LLM 프롬프트 점수(zs)의 눈금만 직선으로 맞춘다.

맛 축마다 학습 식품에서 '패널 점수 ≈ a + b × LLM 점수'를 맞춘다(식품은 바깥 접기, 레시피는 학습 식품 전체).
순위는 그대로이고 MAE만 바뀐다. 파인튜닝이 '눈금 맞추기' 이상을 하는지 가르는 기준선이다.
출력: results/e1/preds_llmcal_{tag}.csv (방법 이름 V4_{tag}_zs_cal)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E1 = ROOT / "results/e1"
PROC = ROOT / "data/processed"
TASTES = ["sweet", "sour", "bitter", "umami", "salty"]


def line(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    b, a = np.polyfit(x[ok], y[ok], 1)
    return a, b


def main(tag: str) -> None:
    foods = pd.read_csv(PROC / "foods.csv").set_index("code")
    zs = pd.read_csv(E1 / f"preds_llm_{tag}_zs.csv")
    out = []
    for t in TASTES:
        d = zs[zs["taste"] == t].copy()
        d["gt"] = d["code"].map(foods[t])
        d["fold"] = d["code"].map(foods["fold"])
        tr = d[d["split"] == "train"]
        cal = pd.Series(np.nan, index=tr.index)
        for k in range(5):
            a, b = line(tr.loc[tr["fold"] != k, "pred"].values, tr.loc[tr["fold"] != k, "gt"].values)
            cal[tr["fold"] == k] = a + b * tr.loc[tr["fold"] == k, "pred"]
        rc = d[d["split"] == "recipe"]
        a, b = line(tr["pred"].values, tr["gt"].values)
        for part, pred in [(tr, cal), (rc, a + b * rc["pred"])]:
            out.append(pd.DataFrame({"method": f"V4_{tag}_zs_cal", "code": part["code"].values, "split": part["split"].values,
                                     "fold_model": -1, "taste": t, "pred": np.clip(np.asarray(pred, float), 0, 100)}))
    pd.concat(out).to_csv(E1 / f"preds_llmcal_{tag}.csv", index=False)
    print("saved", E1 / f"preds_llmcal_{tag}.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "q35_4b")
