"""질문 ① 보강 시험: 계산기처럼 성분만 쓰는 예측에 LLM 오미 벡터를 더하면 사람 패널 점수를 더 잘 맞히나.

모델(맛마다 따로 릿지. 규제 세기는 학습 식품 안의 LOO 오차로 고른다)
  comp            NEVO 성분 12개(log1p, 표준화). V2 릿지와 같은 특징
  comp+int        comp + 맛 성분끼리의 곱 10개(나트륨·당류·유기산·단백질·지방의 짝): 맛끼리의 상호작용 대용
  llm:C           파인튜닝 4B(V5)가 낸 다섯 맛 점수만(선형으로 다시 맞춤)
  comp+llm:C      comp + C의 다섯 맛 점수
  comp+llm:rag    comp + 파인튜닝 없는 4B(비슷한 예시 10개)의 다섯 맛 점수
  comp+int+llm:C  comp+int + C의 다섯 맛 점수
평가
  레시피(성분이 있는 56개, 어떤 학습에도 안 씀)가 주 결과다.
  식품은 바깥 접기(5겹) 예측이다. 다만 LLM 점수가 다른 접기 모델에서 나와 평가 접기의 정답이 간접적으로 섞인다(약한 누수). 참고로만 본다.
비교: 같은 음식끼리 짝지은 부트스트랩 Δρ (원래 C 예측, 성분만 쓴 예측 대비)
입력: data/processed/foods.csv, results/e1/preds_llm_q35_4b_ft.csv, results/rag/raw/preds_llm_q35_4b_c_rag.csv
출력: results/calib/e1_combine.md, results/calib/preds_combine.csv
실행: .venv/bin/python src/e1_combine.py
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1_probe import fit_predict, loo_mse, standardize  # noqa: E402
from metrics import spearman  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
OUT = ROOT / "results/calib"
TASTES = ["sweet", "sour", "bitter", "umami", "salty"]
KO = {"sweet": "단맛", "sour": "신맛", "bitter": "쓴맛", "umami": "감칠맛", "salty": "짠맛"}
COMP = ["na_mg", "sugar_g", "oa_g", "vitc_mg", "prot_g", "fat_g", "alc_g", "water_g", "k_mg", "kcal", "fiber_g", "starch_g"]
INTER = ["na_mg", "sugar_g", "oa_g", "prot_g", "fat_g"]
LLM = {"C": (ROOT / "results/e1/preds_llm_q35_4b_ft.csv", "V5_q35_4b_ft"),
       "rag": (ROOT / "results/rag/raw/preds_llm_q35_4b_c_rag.csv", "V4_q35_4b_c_rag")}
MODELS = {"comp": ("comp", None), "comp+int": ("comp+int", None), "llm:C": (None, "C"),
          "comp+llm:C": ("comp", "C"), "comp+llm:rag": ("comp", "rag"), "comp+int+llm:C": ("comp+int", "C")}


def comp_features(foods: pd.DataFrame, kind: str) -> pd.DataFrame:
    """NEVO 성분이 있는 음식만. 빈 성분(유기산은 78%가 빔)은 V2 릿지처럼 학습 식품의 중앙값으로 채우고, 유기산이 빈 것은 표시 특징을 둔다.
    중앙값은 정답을 쓰지 않는 값이라 누수가 없다."""
    nevo = foods["nevo_found"].astype(bool)
    X = np.log1p(foods.loc[nevo, COMP].astype(float).clip(lower=0))
    med = X[foods.loc[nevo, "split"] == "train"].median()
    X["oa_missing"] = X["oa_g"].isna().astype(float)
    X = X.fillna(med)
    if kind == "comp+int":
        for a, b in itertools.combinations(INTER, 2):
            X[f"{a}*{b}"] = X[a] * X[b]
    return X


def llm_features(name: str) -> pd.DataFrame:
    path, method = LLM[name]
    d = pd.read_csv(path)
    d = d[d["method"] == method]
    w = d.groupby(["code", "taste"])["pred"].mean().unstack()  # 레시피는 접기 모델 5개 평균, 식품은 바깥 접기 예측 하나
    return w[TASTES].add_prefix(f"{name}_").dropna()


def design(foods: pd.DataFrame, model: str, cache: dict) -> pd.DataFrame:
    ckind, lname = MODELS[model]
    parts = []
    if ckind:
        parts.append(cache.setdefault(ckind, comp_features(foods, ckind)))
    if lname:
        parts.append(cache.setdefault(lname, llm_features(lname)))
    X = parts[0]
    for p in parts[1:]:
        X = X.join(p, how="inner")
    return X


def ridge(Xf: np.ndarray, y: np.ndarray, Xe: np.ndarray) -> np.ndarray:
    Zf, Ze = standardize(Xf, Xe)
    _, alpha = loo_mse(Zf, y)
    return fit_predict(Zf, y, alpha, Ze)[0]


def boot_delta(a: np.ndarray, b: np.ndarray, g: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    d = spearman(a, g) - spearman(b, g)
    bs = []
    for _ in range(n):
        k = rng.integers(0, len(g), len(g))
        bs.append(spearman(a[k], g[k]) - spearman(b[k], g[k]))
    return d, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))


def main() -> None:
    foods = pd.read_csv(PROC / "foods.csv").set_index("code")
    tr, rc = foods[foods["split"] == "train"], foods[foods["split"] == "recipe"]
    cache: dict = {}
    preds = []
    for model in MODELS:
        X = design(foods, model, cache)
        for t in TASTES:
            fit_all = tr[tr.index.isin(X.index) & tr[t].notna()]
            for k in range(5):  # 식품: 바깥 접기
                f, e = fit_all[fit_all["fold"] != k], tr[(tr["fold"] == k) & tr.index.isin(X.index) & tr[t].notna()]
                p = ridge(X.loc[f.index].values, f[t].to_numpy(float), X.loc[e.index].values)
                preds += [{"model": model, "split": "train", "code": c, "taste": t, "pred": v} for c, v in zip(e.index, p)]
            e = rc[rc.index.isin(X.index) & rc[t].notna()]  # 레시피: 학습 식품 전체로 맞춰 예측
            p = ridge(X.loc[fit_all.index].values, fit_all[t].to_numpy(float), X.loc[e.index].values)
            preds += [{"model": model, "split": "recipe", "code": c, "taste": t, "pred": v} for c, v in zip(e.index, p)]
    P = pd.DataFrame(preds)
    for name in LLM:  # 원래 LLM 예측(다시 맞추지 않은 그대로)
        w = cache.setdefault(name, llm_features(name))
        for t in TASTES:
            for split, idx in [("train", tr.index), ("recipe", rc.index)]:
                codes = w.index[w.index.isin(idx)]
                P = pd.concat([P, pd.DataFrame({"model": f"{name} 그대로", "split": split, "code": codes, "taste": t,
                                                "pred": w.loc[codes, f"{name}_{t}"].values})])
    OUT.mkdir(parents=True, exist_ok=True)
    P.to_csv(OUT / "preds_combine.csv", index=False)
    comp_codes = set(cache["comp"].index)
    lines = ["# 계산기(성분) + LLM 오미 벡터 결합 시험 (질문 ① 데이터)\n",
             "성분이 있는 음식만 비교한다(레시피 56개, 식품은 NEVO 성분이 있는 것). 모든 모델이 같은 음식으로 재진다. "
             "식품 값에는 약한 누수가 있어 참고용이다(설명은 src/e1_combine.py 머리말).\n"]
    order = ["comp", "comp+int", "llm:C", "C 그대로", "comp+llm:C", "comp+int+llm:C", "rag 그대로", "comp+llm:rag"]
    for split, title in [("recipe", "레시피 (학습에 안 씀, 주 결과)"), ("train", "식품 (바깥 접기, 참고)")]:
        lines += [f"\n## {title} — Spearman ρ\n", "| 모델 | " + " | ".join(KO[t] for t in TASTES) + " | n |", "|---|" + "---:|" * 6]
        for m in order:
            cells, ns = [], []
            for t in TASTES:
                d = P[(P["model"] == m) & (P["split"] == split) & (P["taste"] == t) & P["code"].isin(comp_codes)]
                g = foods.loc[d["code"], t].to_numpy(float)
                cells.append(f"{spearman(d['pred'].to_numpy(float), g):.2f}")
                ns.append(len(d))
            lines.append(f"| {m} | " + " | ".join(cells) + f" | {min(ns)}–{max(ns)} |")
        lines += [f"\n**짝지은 차이 Δρ [95% 구간] — {title}**\n", "| 비교 | " + " | ".join(KO[t] for t in TASTES) + " |", "|---|" + "---:|" * 5]
        for a, b in [("comp+llm:C", "C 그대로"), ("comp+llm:C", "comp"), ("comp+int", "comp"), ("comp+int+llm:C", "C 그대로"),
                     ("comp+llm:rag", "rag 그대로"), ("comp+llm:rag", "comp")]:
            cells = []
            for t in TASTES:
                A = P[(P["model"] == a) & (P["split"] == split) & (P["taste"] == t)].set_index("code")["pred"]
                B = P[(P["model"] == b) & (P["split"] == split) & (P["taste"] == t)].set_index("code")["pred"]
                codes = sorted(set(A.index) & set(B.index) & comp_codes)
                g = foods.loc[codes, t].to_numpy(float)
                d, lo, hi = boot_delta(A.loc[codes].to_numpy(float), B.loc[codes].to_numpy(float), g)
                cells.append(f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            lines.append(f"| {a} − {b} | " + " | ".join(cells) + " |")
    lines.append("\n레시피 쓴맛은 바닥 효과로 판단에 쓰지 않는다(EXPERIMENTS 2.1절).")
    text = "\n".join(lines)
    (OUT / "e1_combine.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
