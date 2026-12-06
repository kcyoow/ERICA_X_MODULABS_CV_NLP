"""질문 ① V3: Epicure 재료 임베딩으로 재료 맛을 추정하고, 질량 비율로 레시피 맛을 만든다.

1) 재료 참조 215개(패널 점수)의 영어 이름을 Epicure-Core 어휘(1,790개)에 잇는다(규칙 기반).
2) 임베딩(300차원, L2 정규화) → 맛 점수 릿지 회귀. 재료 5겹 바깥 접기로 모든 재료의 추정값을 만든다.
   재료 자신의 패널 점수는 그 재료의 추정에 쓰지 않는다. 릿지 세기는 학습 접기 안에서만 고른다.
3) 레시피 맛 = 이어진 재료 추정값 × 질량 비율 (이어진 재료의 질량 합으로 다시 나눈다)
출력: results/e1/preds_epicure.csv (V3_epicure), 재료 단위 지표는 화면에 출력
"""
from __future__ import annotations

import json
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import spearman  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EPI = ROOT.parent / "source/epicure/epicure-core"
SUPP = ROOT.parent / "source/data/tagkopoulos2026_supplement/mmc1_RecipeDecomposition_TasteReferences.xlsx"
PROC = ROOT / "data/processed"
OUT = ROOT / "results/e1"
TASTES = ["sweet", "sour", "bitter", "umami", "salty"]
PANEL = {"sweet": "Sweet m", "sour": "Sour m", "bitter": "Bitter m", "umami": "Umami m", "salty": "Salt m"}
STOP = {"raw", "boiled", "with", "without", "wo", "and", "av", "average", "fresh", "dried", "canned", "tinned",
        "semi", "skimmed", "full", "fat", "low", "unsalted", "salted", "whole", "prepared", "cooked", "fried",
        "baked", "skin", "skins", "product", "tub", "super", "fine", "g", "saturates", "of", "in", "type"}
LAMBDAS = [0.01, 0.1, 1.0, 10.0]


def load_embeddings() -> tuple[np.ndarray, dict]:
    b = (EPI / "embeddings.safetensors").read_bytes()
    n = struct.unpack("<Q", b[:8])[0]
    meta = json.loads(b[8:8 + n])["embeddings"]
    s, e = meta["data_offsets"]
    E = np.frombuffer(b[8 + n + s:8 + n + e], dtype="<f4").reshape(meta["shape"]).astype(float)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
    itos = json.loads((EPI / "itos.json").read_text())
    return E, {tok: int(i) for i, tok in itos.items()}


def singular(t: str) -> str:
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("oes") and len(t) > 4:
        return t[:-2]
    if t.endswith("s") and not t.endswith("ss") and len(t) > 3:
        return t[:-1]
    return t


def match(name: str, stoi: dict) -> str | None:
    toks = [singular(t) for t in re.sub(r"[^a-z ]", " ", name.lower()).split() if t not in STOP]
    cands = ["_".join(toks)]
    for i in range(len(toks) - 1):
        cands += [f"{toks[i]}_{toks[i + 1]}", f"{toks[i + 1]}_{toks[i]}"]
    cands += toks
    return next((c for c in cands if c in stoi), None)


def ridge_cv_predict(Xf, yf, Xe) -> np.ndarray:
    """학습 접기 안에서 3겹으로 릿지 세기를 고른 뒤 전체 학습 접기로 맞춘다."""
    def fit(X, y, lam):
        mu = y.mean()
        w = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ (y - mu))
        return lambda Z: mu + Z @ w
    idx = np.arange(len(yf)) % 3
    best = min(LAMBDAS, key=lambda lam: np.mean([np.mean((fit(Xf[idx != k], yf[idx != k], lam)(Xf[idx == k]) - yf[idx == k]) ** 2)
                                               for k in range(3)]))
    return fit(Xf, yf, best)(Xe)


def main() -> None:
    E, stoi = load_embeddings()
    ref = pd.read_excel(SUPP, sheet_name="ingredients")
    ref = ref[ref["Ingredient ID"].astype(str).str.match(r"^ING\d+$")].copy()
    ref["token"] = ref["Name"].astype(str).map(lambda n: match(n, stoi))
    ok = ref[ref["token"].notna()].reset_index(drop=True)
    print(f"reference ingredients {len(ref)}, matched to Epicure {len(ok)}")
    X = E[[stoi[t] for t in ok["token"]]]
    fold = np.random.default_rng(0).permutation(len(ok)) % 5
    est = pd.DataFrame(index=ok["Ingredient ID"])
    for t in TASTES:
        y = pd.to_numeric(ok[PANEL[t]], errors="coerce").values
        pred = np.full(len(ok), np.nan)
        for k in range(5):
            tr = (fold != k) & np.isfinite(y)
            pred[fold == k] = ridge_cv_predict(X[tr], y[tr], X[fold == k])
        est[t] = pred
        print(f"  ingredient-level OOF Spearman {t}: {spearman(pred, y):.2f}")

    ing = pd.read_csv(PROC / "recipe_ingredients.csv")
    ing = ing.join(est, on="ing_id")
    have = ing[TASTES[0]].notna()
    cov = ing[have].groupby("recipe_id")["mass_fraction"].sum()
    foods = pd.read_csv(PROC / "foods.csv")
    R = foods[foods["split"] == "recipe"]
    rec = pd.read_csv(PROC / "recipes.csv")[["recipe_id", "code"]]
    rows = []
    for t in TASTES:
        v = (ing.loc[have, "mass_fraction"] * ing.loc[have, t]).groupby(ing.loc[have, "recipe_id"]).sum() / cov
        by_code = dict(zip(rec["code"], rec["recipe_id"].map(v)))
        rows.append(pd.DataFrame({"method": "V3_epicure", "code": R["code"].values, "split": "recipe",
                                  "fold": R["fold"].values, "taste": t, "pred": R["code"].map(by_code).values}))
    pd.concat(rows).to_csv(OUT / "preds_epicure.csv", index=False)
    print(f"recipe mass coverage by matched ingredients: mean {cov.mean():.2f}, >=0.8: {(cov >= 0.8).sum()}/{len(cov)}")


if __name__ == "__main__":
    main()
