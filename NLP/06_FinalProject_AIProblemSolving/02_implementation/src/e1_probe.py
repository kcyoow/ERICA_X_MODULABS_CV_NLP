"""V6: 파인튜닝 없이 원래 Qwen3.5-4B의 내부 벡터에 릿지 회귀(선형 프로브)를 얹어 오미 점수를 예측한다.

나누기는 C(V5 파인튜닝)와 같다. 식품 557개를 이름으로 묶은 5겹으로 나눈다. 접기 k마다 나머지 4겹으로 학습하고,
접기 k 식품(fold_model -1)과 레시피 70개(fold_model k)를 예측한다.
층과 규제 세기(alpha)는 학습 접기 안의 LOO(하나 빼고 맞히기) 오차로만 고른다. 평가 접기와 레시피는 보지 않는다.
입력: results/e1/raw/probe_feats_q35_4b.npz (colab/modal_probe.py)
출력: results/e1/preds_probe_q35_4b.csv
  V6_q35_4b_probe       B 조건과 같은 질문의 마지막 토큰 벡터
  V6_q35_4b_probe_desc  식품 설명 글의 토큰 평균 벡터
실행: .venv/bin/python src/e1_probe.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
E1 = ROOT / "results/e1"
TASTES = ["sweet", "sour", "bitter", "umami", "salty"]
ALPHAS = np.logspace(-1, 6, 15)
KINDS = [("prompt", "V6_q35_4b_probe"), ("desc", "V6_q35_4b_probe_desc")]


def standardize(fit: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    mu, sd = fit.mean(0), fit.std(0) + 1e-6
    return [(x - mu) / sd for x in (fit, *others)]


def loo_mse(Z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """커널 릿지의 LOO 오차를 고윳값 분해 한 번으로 모든 alpha에 대해 계산. (가장 작은 오차, 그 alpha)"""
    w, V = np.linalg.eigh(Z @ Z.T)
    w = np.clip(w, 0, None)
    yc = y - y.mean()
    Vy, V2 = V.T @ yc, V ** 2
    best = (np.inf, float(ALPHAS[0]))
    for a in ALPHAS:
        d = w / (w + a)
        e = (yc - V @ (d * Vy)) / np.clip(1 - V2 @ d, 1e-6, None)
        mse = float(np.mean(e ** 2))
        if mse < best[0]:
            best = (mse, float(a))
    return best


def fit_predict(Zf: np.ndarray, y: np.ndarray, alpha: float, *Zs: np.ndarray) -> list[np.ndarray]:
    c = np.linalg.solve(Zf @ Zf.T + alpha * np.eye(len(Zf)), y - y.mean())
    coef = Zf.T @ c
    return [np.clip(Z @ coef + y.mean(), 0, 100) for Z in Zs]


def main() -> None:
    f = np.load(E1 / "raw/probe_feats_q35_4b.npz")
    codes, layers = f["codes"], f["layers"]
    foods = pd.read_csv(PROC / "foods.csv").set_index("code").loc[codes].reset_index()
    tr, rc = foods[foods["split"] == "train"], foods[foods["split"] == "recipe"]
    rows, picks = [], []
    for kind, method in KINDS:
        X = f[kind].astype(np.float64)  # [식품, 층, 차원]
        for k in range(5):
            fit, ev = tr[tr["fold"] != k], tr[tr["fold"] == k]
            for t in TASTES:
                ff = fit[fit[t].notna()]
                y = ff[t].to_numpy(float)
                scores = [loo_mse(standardize(X[ff.index, j])[0], y) for j in range(len(layers))]
                j = int(np.argmin([s[0] for s in scores]))
                alpha = scores[j][1]
                Zf, Ze, Zr = standardize(X[ff.index, j], X[ev.index, j], X[rc.index, j])
                pe, pr = fit_predict(Zf, y, alpha, Ze, Zr)
                rows += [{"method": method, "code": int(c), "split": "train", "fold_model": -1, "taste": t, "pred": float(p)}
                         for c, p in zip(ev["code"], pe)]
                rows += [{"method": method, "code": int(c), "split": "recipe", "fold_model": k, "taste": t, "pred": float(p)}
                         for c, p in zip(rc["code"], pr)]
                picks.append({"method": method, "fold": k, "taste": t, "layer": int(layers[j]), "alpha": alpha})
    pd.DataFrame(rows).to_csv(E1 / "preds_probe_q35_4b.csv", index=False)
    p = pd.DataFrame(picks)
    print("고른 층(접기 5개):")
    print(p.groupby(["method", "taste"])["layer"].apply(lambda s: sorted(s.tolist())).to_string())
    print("saved", E1 / "preds_probe_q35_4b.csv", len(rows), "rows")


if __name__ == "__main__":
    main()
