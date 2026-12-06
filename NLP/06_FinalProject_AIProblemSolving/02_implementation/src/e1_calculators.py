"""질문 ①: LLM이 아닌 방법의 예측을 만든다 (긴 표 results/e1/preds_calc.csv).

방법
  V0_group   기준선: 학습 식품의 같은 식품군 평균 (식품은 바깥 접기, 레시피는 학습 식품 전체로)
  V1_ingr    재료 패널 점수 × 질량 비율 (레시피만, 논문 RV와 같음)
  V2_comp    NEVO 성분 원값 (순위 지표용): 짠맛 ← 나트륨, 단맛 ← 당류, 신맛 ← 유기산+비타민C,
             감칠맛 ← 단백질(대용), 쓴맛 ← 알코올(대용)
  V2_cal     V2 원값을 log1p 직선으로 0–100 점수에 맞춤 (식품은 바깥 접기, 레시피는 학습 식품 전체로 맞춤)
  P_*        논문 부록 Predictions 시트의 레시피 예측 (HS 중간값, Lasso 5D, Hybrid; Lasso·Hybrid는 LOO 학습)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
OUT = ROOT / "results/e1"
SUPP = ROOT.parent / "source/data/tagkopoulos2026_supplement/mmc1_RecipeDecomposition_TasteReferences.xlsx"
TASTES = ["sweet", "sour", "bitter", "umami", "salty"]


def v2_feature(df: pd.DataFrame, t: str) -> pd.Series:
    if t == "salty":
        return df["na_mg"]
    if t == "sweet":
        return df["sugar_g"]
    if t == "sour":
        return df["oa_g"] + df["vitc_mg"].fillna(0) / 1000
    if t == "umami":
        return df["prot_g"]
    return df["alc_g"]  # bitter


def fit_log_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    X = np.c_[np.ones(ok.sum()), np.log1p(np.clip(x[ok], 0, None))]
    a, b = np.linalg.lstsq(X, y[ok], rcond=None)[0]
    return float(a), float(b)


RIDGE_FEATS = ["na_mg", "sugar_g", "oa_g", "vitc_mg", "prot_g", "fat_g", "alc_g", "water_g", "k_mg", "kcal",
               "fiber_g", "starch_g"]


def ridge_fit_predict(fit: pd.DataFrame, ev: pd.DataFrame, t: str, lam: float = 1.0) -> np.ndarray:
    """NEVO 성분 12개(log1p, 표준화)로 맛 점수를 맞추는 릿지 회귀. 성분이 없는 식품은 빈 값."""
    def X(df):
        return np.log1p(np.clip(df[RIDGE_FEATS].astype(float).values, 0, None))
    f = fit[fit["nevo_found"] & fit[t].notna()]
    Xf = X(f)
    med = np.nanmedian(Xf, axis=0)
    Xf = np.where(np.isnan(Xf), med, Xf)
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-9
    Z = (Xf - mu) / sd
    y = f[t].values
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    Xe = X(ev)
    Xe = np.where(np.isnan(Xe), med, Xe)
    pred = y.mean() + ((Xe - mu) / sd) @ w
    return np.where(ev["nevo_found"].values, pred, np.nan)


def rows(method, df, t, pred):
    return pd.DataFrame({"method": method, "code": df["code"].values, "split": df["split"].values,
                         "fold": df["fold"].values, "taste": t, "pred": np.asarray(pred, float)})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    foods = pd.read_csv(PROC / "foods.csv")
    rec = pd.read_csv(PROC / "recipes.csv")
    tr = foods[foods["split"] == "train"]
    R = foods[foods["split"] == "recipe"].copy()
    out = []

    for t in TASTES:
        # V0 식품군 평균
        oof = pd.Series(np.nan, index=tr.index)
        for k in range(5):
            fit, ev = tr[tr["fold"] != k], tr[tr["fold"] == k]
            gm = fit.groupby("group")[t].mean()
            oof[ev.index] = ev["group"].map(gm).fillna(fit[t].mean()).values
        out.append(rows("V0_group", tr, t, oof))
        gm = tr.groupby("group")[t].mean()
        out.append(rows("V0_group", R, t, R["group"].map(gm).fillna(tr[t].mean())))

        # V2 원값과 맞춘 값
        x_all = v2_feature(foods, t)
        out.append(rows("V2_comp", foods, t, x_all))
        cal = pd.Series(np.nan, index=tr.index)
        for k in range(5):
            fit, ev = tr[tr["fold"] != k], tr[tr["fold"] == k]
            a, b = fit_log_line(v2_feature(fit, t).values, fit[t].values)
            cal[ev.index] = a + b * np.log1p(np.clip(v2_feature(ev, t).values, 0, None))
        out.append(rows("V2_cal", tr, t, cal))
        a, b = fit_log_line(v2_feature(tr, t).values, tr[t].values)
        out.append(rows("V2_cal", R, t, a + b * np.log1p(np.clip(v2_feature(R, t).values, 0, None))))

        # V2 릿지: 성분 12개를 함께 써서 학습 (성분만으로 어디까지 되나)
        rid = pd.Series(np.nan, index=tr.index)
        for k in range(5):
            fit, ev = tr[tr["fold"] != k], tr[tr["fold"] == k]
            rid[ev.index] = ridge_fit_predict(fit, ev, t)
        out.append(rows("V2_ridge", tr, t, rid))
        out.append(rows("V2_ridge", R, t, ridge_fit_predict(tr, R, t)))

    # V1 (레시피)
    Rv = R.merge(rec[["code"] + [f"v1_{t}" for t in TASTES]], on="code", how="left")
    for t in TASTES:
        out.append(rows("V1_ingr", Rv, t, Rv[f"v1_{t}"]))

    # 논문 예측 (레시피)
    pr = pd.read_excel(SUPP, sheet_name="Predictions", header=None).iloc[7:77]
    pr = pr[pr[0].astype(str).str.match(r"^RP\d+$")]
    blocks = {"P_HSmid": 7, "P_RV": 12, "P_Lasso5D": 17, "P_Hybrid": 22, "P_LassoIngr": 27}
    rid2code = dict(zip(rec["recipe_id"], rec["code"]))
    pr_codes = pr[0].map(rid2code)
    Rp = R.set_index("code")
    for m, c0 in blocks.items():
        for i, t in enumerate(TASTES):
            s = pd.Series(pd.to_numeric(pr[c0 + i], errors="coerce").values, index=pr_codes.values)
            out.append(rows(m, Rp.reset_index(), t, Rp.index.map(s)))

    df = pd.concat(out, ignore_index=True)
    df.to_csv(OUT / "preds_calc.csv", index=False)
    print(df.groupby(["method", "split"])["pred"].apply(lambda s: s.notna().sum()).unstack().fillna(0).astype(int))


if __name__ == "__main__":
    main()
