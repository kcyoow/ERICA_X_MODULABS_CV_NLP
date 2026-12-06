"""질문 ①·② 결과 표: 모든 예측(results/e1/preds_*.csv)을 사람 패널 점수와 비교한다.

평가 묶음
  foods   학습용 식품 557개. 학습이 필요한 방법은 5겹 바깥 접기(OOF) 예측으로 잰다.
  recipe  레시피 70개(학습에 안 씀). 접기별 모델이 여럿이면 모델마다 재고 평균한다.
출력: results/e1/metrics.csv(맛 축별), results/e1/vector.csv(벡터 단위)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import TASTES, axis_report, vector_report  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
OUT = ROOT / "results/e1"
RAW_SCALE = {"V2_comp"}  # 0–100 점수가 아닌 원값: 오차(MAE)는 재지 않는다


def load_preds() -> pd.DataFrame:
    parts = []
    for p in sorted(OUT.glob("preds_*.csv")):
        d = pd.read_csv(p)
        if "fold_model" not in d:
            d["fold_model"] = -1
        parts.append(d[["method", "code", "split", "fold_model", "taste", "pred"]])
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    foods = pd.read_csv(PROC / "foods.csv")
    gt = foods.set_index("code")[TASTES]
    preds = load_preds()
    preds["gt"] = [gt.at[c, t] for c, t in zip(preds["code"], preds["taste"])]
    split_name = {"train": "foods", "recipe": "recipe"}
    rows, vrows = [], []
    for (m, s), d in preds.groupby(["method", "split"]):
        fms = sorted(d["fold_model"].unique())
        for t in TASTES:
            reps = []
            for fm in fms:
                x = d[(d["taste"] == t) & (d["fold_model"] == fm)]
                if x["pred"].notna().sum() >= 5:
                    reps.append(axis_report(x["pred"], x["gt"], with_mae=m not in RAW_SCALE, n_boot=1000))
            if not reps:
                continue
            r = {k: float(np.nanmean([q[k] for q in reps])) for k in reps[0]}
            r.update(method=m, set=split_name[s], taste=t, n_models=len(reps))
            rows.append(r)
        if m in RAW_SCALE:
            continue
        vr = []
        for fm in fms:
            w = d[d["fold_model"] == fm].pivot_table(index="code", columns="taste", values="pred")
            if set(TASTES) <= set(w.columns) and len(w) >= 5:
                vr.append(vector_report(w[TASTES].values, gt.loc[w.index, TASTES].values))
        if vr:
            v = {k: float(np.nanmean([q[k] for q in vr])) for k in vr[0]}
            v.update(method=m, set=split_name[s])
            vrows.append(v)
    met = pd.DataFrame(rows)[["set", "method", "taste", "n", "n_models", "spearman", "sp_lo", "sp_hi",
                               "pearson", "pair_acc", "mae"]]
    met.sort_values(["set", "taste", "spearman"], ascending=[True, True, False]).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(vrows).to_csv(OUT / "vector.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        for s in ["recipe", "foods"]:
            w = met[met["set"] == s].pivot_table(index="method", columns="taste", values="spearman")[TASTES]
            print(f"\n[{s}] Spearman"); print(w.round(2).to_string())
            w = met[met["set"] == s].pivot_table(index="method", columns="taste", values="mae")[TASTES]
            print(f"[{s}] MAE"); print(w.round(1).to_string())
        print("\n[vector]"); print(pd.DataFrame(vrows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
