"""질문 ②: 두 방법의 차이(Δρ, ΔMAE)를 짝지은 부트스트랩 95% 구간으로 잰다.

같은 음식을 함께 다시 뽑아 두 방법을 재므로, 음식 난이도 차이가 빠진 '방법 차이'만 남는다.
접기 모델이 여럿인 방법(레시피 세트의 fs·ft)은 다시 뽑을 때마다 모델별 지표를 평균한다.
실행: .venv/bin/python src/e2_compare.py  →  results/e1/compare.csv, 마크다운 표 출력
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import mae, spearman  # noqa: E402
from e1_report import load_preds  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
E1 = ROOT / "results/e1"
TASTES = ["sweet", "sour", "bitter", "umami", "salty"]
KO = {"sweet": "단맛", "sour": "신맛", "bitter": "쓴맛", "umami": "감칠맛", "salty": "짠맛"}
PAIRS = [  # (나중 방법, 기준 방법, 표에 쓸 이름)
    ("V5_q35_4b_ft", "V4_q35_4b_zs", "C 파인튜닝 − B 프롬프트"),
    ("V5_q35_4b_ft", "V4_q35_4b_zs_cal", "C 파인튜닝 − B 프롬프트+눈금 직선"),
    ("V5_q35_4b_ft", "V4_q35_4b_fs", "C 파인튜닝 − 예시 10개"),
    ("V4_q35_4b_fs", "V4_q35_4b_zs", "예시 10개 − B 프롬프트"),
    ("V4_q35_4b_zs_cal", "V4_q35_4b_zs", "B 눈금 직선 − B 프롬프트"),
    ("V5_q35_4b_ft", "V4_q38_27b_zs", "C 파인튜닝(4B) − A 27B 프롬프트"),
    ("V5_q35_4b_ft", "V4_q38_27b_fs", "C 파인튜닝(4B) − A 27B 예시 10개"),
    ("V4_q38_27b_zs", "V4_q35_4b_zs", "A 27B 프롬프트 − B 4B 프롬프트"),
]
PAIRS_LATER = [  # 나중에 더한 비교. 위 비교의 부트스트랩 난수 순서를 바꾸지 않도록 뒤에서 따로 돈다
    ("V5_q35_4b_mtl", "V4_q35_4b_zs", "MTL − B 프롬프트"),
    ("V5_q35_4b_mtl", "V5_q35_4b_ft", "MTL − C 파인튜닝"),
]
PAIRS_PROBE = [  # 선형 프로브(파인튜닝 없음) 비교. 앞 비교들의 난수 순서를 바꾸지 않도록 맨 뒤에서 돈다
    ("V6_q35_4b_probe", "V5_q35_4b_ft", "선형 프로브 − C 파인튜닝"),
    ("V6_q35_4b_probe", "V4_q35_4b_zs", "선형 프로브 − B 프롬프트"),
    ("V6_q35_4b_probe", "V3_epicure", "선형 프로브 − V3 Epicure"),
    ("V6_q35_4b_probe_desc", "V6_q35_4b_probe", "설명 평균 − 질문 마지막 토큰"),
]
N_BOOT = 1000


def matrix(preds: pd.DataFrame, method: str, split: str, taste: str, codes: np.ndarray) -> np.ndarray:
    d = preds[(preds["method"] == method) & (preds["split"] == split) & (preds["taste"] == taste)]
    if d.empty:
        return np.empty((0, len(codes)))
    w = d.pivot_table(index="fold_model", columns="code", values="pred", aggfunc="first")
    return w.reindex(columns=codes).values  # 행: 접기 모델, 열: 음식


def stat(P: np.ndarray, g: np.ndarray, fn) -> float:
    return float(np.nanmean([fn(p, g) for p in P]))


def main() -> None:
    foods = pd.read_csv(PROC / "foods.csv").set_index("code")
    preds = load_preds()
    rng = np.random.default_rng(0)
    rows = []
    for group in (PAIRS, PAIRS_LATER, PAIRS_PROBE):
        for split, set_name in [("recipe", "recipe"), ("train", "foods")]:
            for a, b, label in group:
                for t in TASTES:
                    codes = np.array(sorted(set(preds.loc[(preds["split"] == split) & (preds["taste"] == t), "code"])))
                    g = foods.loc[codes, t].values
                    A, B = matrix(preds, a, split, t, codes), matrix(preds, b, split, t, codes)
                    if A.size == 0 or B.size == 0:
                        continue
                    ok = np.isfinite(g) & np.isfinite(A).all(0) & np.isfinite(B).all(0)
                    A, B, g = A[:, ok], B[:, ok], g[ok]
                    d_sp = stat(A, g, spearman) - stat(B, g, spearman)
                    d_mae = stat(A, g, mae) - stat(B, g, mae)
                    bs_sp, bs_mae = [], []
                    for _ in range(N_BOOT):
                        k = rng.integers(0, len(g), len(g))
                        bs_sp.append(stat(A[:, k], g[k], spearman) - stat(B[:, k], g[k], spearman))
                        bs_mae.append(stat(A[:, k], g[k], mae) - stat(B[:, k], g[k], mae))
                    rows.append({"set": set_name, "pair": label, "taste": t, "n": int(ok.sum()),
                                 "d_spearman": d_sp, "sp_lo": np.nanpercentile(bs_sp, 2.5), "sp_hi": np.nanpercentile(bs_sp, 97.5),
                                 "d_mae": d_mae, "mae_lo": np.nanpercentile(bs_mae, 2.5), "mae_hi": np.nanpercentile(bs_mae, 97.5)})
    df = pd.DataFrame(rows)
    if df.empty:
        print("비교할 짝이 아직 없다")
        return
    df.to_csv(E1 / "compare.csv", index=False)
    for s in ["recipe", "foods"]:
        print(f"\n**{s} — Δρ [95% 구간] / ΔMAE [95% 구간]** (Δρ는 클수록, ΔMAE는 작을수록 앞 방법이 낫다)\n")
        print("| 비교 | " + " | ".join(KO[t] for t in TASTES) + " |")
        print("|---|" + "---|" * len(TASTES))
        for _, _, label in PAIRS + PAIRS_LATER + PAIRS_PROBE:
            x = df[(df["set"] == s) & (df["pair"] == label)].set_index("taste")
            if x.empty:
                continue
            cells = [f"{x.at[t, 'd_spearman']:+.2f} [{x.at[t, 'sp_lo']:+.2f}, {x.at[t, 'sp_hi']:+.2f}] / "
                     f"{x.at[t, 'd_mae']:+.1f} [{x.at[t, 'mae_lo']:+.1f}, {x.at[t, 'mae_hi']:+.1f}]"
                     if t in x.index else "—" for t in TASTES]
            print(f"| {label} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
