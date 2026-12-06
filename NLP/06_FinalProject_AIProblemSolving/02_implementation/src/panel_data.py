"""질문 ①용 정답 표를 만든다: 패널 맛 점수(Tagkopoulos 외 2026 부록) + NEVO 성분.

출력(data/processed/, 로컬 전용):
  foods.csv              식품 627개. 맛 5개(+지방) 평균·SD·n, 나누기(split, fold), NEVO 성분(100 g당), LLM 입력 글
  recipes.csv            레시피 70개. 정답 맛 5개, V1(재료 점수 가중 평균), NEVO 성분(위에서/아래에서), 덮은 비율
  recipe_ingredients.csv 레시피 재료 한 줄씩

실행: .venv/bin/python src/panel_data.py
NEVO 성분값은 'Based on data from NEVO online version 2025/9.0, RIVM, Bilthoven'.
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUPP = ROOT.parent / "source/data/tagkopoulos2026_supplement/mmc1_RecipeDecomposition_TasteReferences.xlsx"
NEVO_ZIP = ROOT / "data/raw/nevo_2025_9_0/NEVO2025_v9.0.zip"
OUT = ROOT / "data/processed"

TASTES = ["sweet", "sour", "bitter", "umami", "salty"]
PANEL = {"sweet": "Sweet", "sour": "Sour", "bitter": "Bitter", "umami": "Umami", "salty": "Salt"}
NEVO_COLS = {  # NEVO 열 → 우리 이름 (모두 100 g당)
    "NA (mg)": "na_mg", "SUGAR (g)": "sugar_g", "OA (g)": "oa_g", "VITC (mg)": "vitc_mg",
    "PROT (g)": "prot_g", "FAT (g)": "fat_g", "ALC (g)": "alc_g", "WATER (g)": "water_g",
    "K (mg)": "k_mg", "ENERCC (kcal)": "kcal", "FIBT (g)": "fiber_g", "STARCH (g)": "starch_g",
}
N_FOLDS = 5
SEED = 0


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False).str.strip(), errors="coerce")


def _norm_name(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def load_nevo() -> tuple[pd.DataFrame, pd.DataFrame]:
    """NEVO 본 표(성분)와 레시피 분해 표. 'NA'(나트륨)가 결측으로 읽히지 않게 keep_default_na=False."""
    with zipfile.ZipFile(NEVO_ZIP) as z:
        main = z.read("NEVO2025_v9.0.csv").decode("utf-8-sig")
        rec = z.read("NEVO2025_v9.0_Recepten_Recipes.csv").decode("utf-8-sig")
    nevo = pd.read_csv(io.StringIO(main), sep="|", dtype=str, keep_default_na=False)
    comp = pd.DataFrame({"code": _num(nevo["NEVO-code"]).astype("Int64"),
                         "nevo_name": nevo["Engelse naam/Food name"].str.strip()})
    for src, dst in NEVO_COLS.items():
        comp[dst] = _num(nevo[src])
    comp = comp.dropna(subset=["code"]).drop_duplicates("code").set_index("code")
    r = pd.read_csv(io.StringIO(rec), sep="|", dtype=str, keep_default_na=False)
    nrec = pd.DataFrame({
        "code": _num(r["NEVO-code"]).astype("Int64"),
        "ingr": r["Ingr_Food"].str.strip(),
        "pct": _num(r["Ingr_relatieve_hoeveelheid/Ingr_relative_amount"]),
    }).dropna(subset=["code"])
    return comp, nrec


def load_foods() -> pd.DataFrame:
    f = pd.read_excel(SUPP, sheet_name="foods")
    f = f[pd.to_numeric(f["Food Code"], errors="coerce").notna()].copy()
    out = pd.DataFrame({
        "code": f["Food Code"].astype(int).values,
        "name": f["Food Name (EN)"].astype(str).str.strip().values,
        "group": f["Food Group"].astype(str).str.strip().values,
        "serving": f["Serving Method"].fillna("").astype(str).str.strip().values,
        "preparation": f["Preparation Method"].fillna("").astype(str).str.strip().values,
    })
    for t, p in list(PANEL.items()) + [("fat", "Fat")]:
        out[t] = pd.to_numeric(f[f"{p} Mean"], errors="coerce").values
        out[f"{t}_sd"] = pd.to_numeric(f[f"{p} SD"], errors="coerce").values
        out[f"{t}_n"] = pd.to_numeric(f[f"n {p}"], errors="coerce").values
    return out


def load_recipes() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_excel(SUPP, sheet_name="food composition", header=None)
    d = raw.iloc[2:].reset_index(drop=True)
    cols = ["recipe_id", "code", "recipe_name", "brand", "source", "serving_g", "ing_id", "ing_name",
            "ing_code", "in_svt", "mass_fraction", *[f"ing_{t}" for t in TASTES], *[f"gt_{t}" for t in TASTES],
            "confidence"]
    d.columns = cols
    is_head = d["recipe_id"].astype(str).str.match(r"^RP\d+$")
    d["block"] = is_head.cumsum()
    d = d[d["block"] > 0].copy()
    for c in ["recipe_id", "code", "recipe_name", "confidence"] + [f"gt_{t}" for t in TASTES]:
        d[c] = d.groupby("block")[c].transform("first")
    d = d[d["ing_id"].notna()].copy()
    d["mass_fraction"] = pd.to_numeric(d["mass_fraction"], errors="coerce")
    for t in TASTES:
        d[f"ing_{t}"] = pd.to_numeric(d[f"ing_{t}"], errors="coerce")
        d[f"gt_{t}"] = pd.to_numeric(d[f"gt_{t}"], errors="coerce")
    d["code"] = pd.to_numeric(d["code"], errors="coerce").astype("Int64")
    d["ing_code"] = pd.to_numeric(d["ing_code"], errors="coerce").astype("Int64")
    d = d[d[[f"gt_{t}" for t in TASTES]].notna().all(axis=1)]
    ing = d[["recipe_id", "code", "recipe_name", "ing_id", "ing_name", "ing_code", "mass_fraction",
             *[f"ing_{t}" for t in TASTES]]].reset_index(drop=True)
    rec = d.groupby("recipe_id", sort=False).first()[["code", "recipe_name", "confidence",
                                                       *[f"gt_{t}" for t in TASTES]]].reset_index()
    return rec, ing


def ingredients_text(rows: pd.DataFrame, name_col: str, pct_col: str) -> str:
    rows = rows.sort_values(pct_col, ascending=False)
    return ", ".join(f"{n} {p:.0f}%" for n, p in zip(rows[name_col], rows[pct_col]) if pd.notna(p))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    comp, nrec = load_nevo()
    foods = load_foods()
    rec, ing = load_recipes()

    # --- V1: 재료 패널 점수를 질량 비율로 가중 평균 (논문의 RV와 같은 계산)
    w = ing.groupby("recipe_id")["mass_fraction"].sum()
    for t in TASTES:
        v = (ing["mass_fraction"] * ing[f"ing_{t}"]).groupby(ing["recipe_id"]).sum() / w
        rec[f"v1_{t}"] = rec["recipe_id"].map(v)
    rec["mass_sum"] = rec["recipe_id"].map(w)

    # --- NEVO 성분: 위에서(레시피 자체 코드) / 아래에서(재료 코드 × 질량 비율)
    feats = list(NEVO_COLS.values())
    top = comp.reindex(rec["code"].astype("Int64"))[feats].reset_index(drop=True)
    rec = pd.concat([rec, top.add_prefix("top_")], axis=1)
    rec["top_found"] = rec["code"].isin(comp.index)
    ing = ing.join(comp[feats], on="ing_code")
    ing["nevo_found"] = ing["ing_code"].isin(comp.index)
    m = ing[ing["nevo_found"]]
    cov = m.groupby("recipe_id")["mass_fraction"].sum() / w
    rec["bot_coverage"] = rec["recipe_id"].map(cov).fillna(0.0)
    for c in feats:
        val = (m["mass_fraction"] * m[c]).groupby(m["recipe_id"]).sum() / m.groupby("recipe_id")["mass_fraction"].sum()
        rec[f"bot_{c}"] = rec["recipe_id"].map(val)

    # --- 식품 표: NEVO 성분 붙이기, 나누기
    foods = foods.join(comp[feats], on="code")
    foods["nevo_found"] = foods["code"].isin(comp.index)
    rcodes = set(rec["code"].astype(int))
    rnames = {_norm_name(n) for n in foods.loc[foods["code"].isin(rcodes), "name"]}
    foods["name_norm"] = foods["name"].map(_norm_name)
    foods["split"] = np.where(foods["code"].isin(rcodes), "recipe",
                              np.where(foods["name_norm"].isin(rnames), "excluded", "train"))
    rng = np.random.default_rng(SEED)
    tr = foods[foods["split"] == "train"].groupby("name_norm")["group"].first().reset_index()
    tr["r"] = rng.random(len(tr))
    tr = tr.sort_values(["group", "r"]).reset_index(drop=True)
    tr["fold"] = np.arange(len(tr)) % N_FOLDS
    foods["fold"] = foods["name_norm"].map(dict(zip(tr["name_norm"], tr["fold"]))).fillna(-1).astype(int)

    # --- LLM 입력 글: 이름, 식품군, 내는 방법, (있으면) 재료 질량 비율
    nrec_txt = {c: ingredients_text(g, "ingr", "pct") for c, g in nrec.groupby("code")}
    rec_txt = {r: ingredients_text(g.assign(pct=100 * g["mass_fraction"] / g["mass_fraction"].sum()), "ing_name", "pct")
               for r, g in ing.groupby("recipe_id")}
    code2rid = dict(zip(rec["code"].astype(int), rec["recipe_id"]))
    foods["ingredients"] = [rec_txt.get(code2rid.get(c), nrec_txt.get(c, "")) for c in foods["code"]]
    foods["ingredients_source"] = ["paper" if c in code2rid else ("nevo" if c in nrec_txt else "") for c in foods["code"]]

    foods.drop(columns=["name_norm"]).to_csv(OUT / "foods.csv", index=False)
    rec.to_csv(OUT / "recipes.csv", index=False)
    ing.to_csv(OUT / "recipe_ingredients.csv", index=False)

    print(f"foods {len(foods)}: split {foods['split'].value_counts().to_dict()}, NEVO {foods['nevo_found'].sum()}")
    print(f"train folds {foods[foods.split == 'train']['fold'].value_counts().sort_index().to_dict()}")
    print(f"recipes {len(rec)}, ingredients rows {len(ing)}, mass sum range {rec['mass_sum'].min():.3f}-{rec['mass_sum'].max():.3f}")
    print(f"recipe NEVO top {rec['top_found'].sum()}/{len(rec)}, bottom coverage>=0.9: {(rec['bot_coverage'] >= 0.9).sum()}, mean {rec['bot_coverage'].mean():.2f}")
    print(f"ingredient text: {foods['ingredients_source'].value_counts().to_dict()}")
    print("V1 check RP1:", rec.loc[0, [f'v1_{t}' for t in TASTES]].round(1).tolist())


if __name__ == "__main__":
    main()
