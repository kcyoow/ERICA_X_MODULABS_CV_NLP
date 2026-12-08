"""results/e1/metrics.csv·vector.csv를 실험 설계서에 붙일 마크다운 표로 바꾼다.

실행: .venv/bin/python src/e1_summary.py > results/e1/summary.md
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E1 = ROOT / "results/e1"
TASTES = ["sweet", "sour", "bitter", "umami", "salty"]
KO = {"sweet": "단맛", "sour": "신맛", "bitter": "쓴맛", "umami": "감칠맛", "salty": "짠맛"}
LABEL = {  # 표에 넣을 방법과 순서
    "V0_group": "V0 식품군 평균",
    "V1_ingr": "V1 재료 점수 평균",
    "V2_comp": "V2 성분 원값(1개)",
    "V2_ridge": "V2 성분 12개 릿지",
    "V3_epicure": "V3 Epicure 임베딩",
    "V4_q38_27b_zs": "V4 Qwen3.8-27B 프롬프트",
    "V4_q38_27b_fs": "V4 Qwen3.8-27B 예시 10개",
    "V4_q35_4b_zs": "V4 Qwen3.5-4B 프롬프트 (B)",
    "V4_q35_4b_zs_cal": "V4 Qwen3.5-4B 프롬프트 + 눈금 직선",
    "V4_q35_4b_fs": "V4 Qwen3.5-4B 예시 10개",
    "V5_q35_4b_ft": "V5 Qwen3.5-4B 파인튜닝 (C)",
    "V5_q35_4b_mtl": "V5 Qwen3.5-4B 세 과제 함께 학습 (MTL)",
    "V6_q35_4b_probe": "V6 Qwen3.5-4B 내부 벡터 + 릿지 (질문, 학습 없음)",
    "V6_q35_4b_probe_desc": "V6 Qwen3.5-4B 내부 벡터 + 릿지 (설명 평균)",
    "P_Lasso5D": "논문 Lasso 5D (LOO 학습)",
    "P_Hybrid": "논문 Hybrid (LOO 학습)",
}


def table(met: pd.DataFrame, s: str, col: str, ci: bool) -> str:
    d = met[met["set"] == s]
    head = "| 방법 | " + " | ".join(KO[t] for t in TASTES) + " | n |"
    lines = [head, "|---|" + "---:|" * (len(TASTES) + 1)]
    for m, lab in LABEL.items():
        x = d[d["method"] == m].set_index("taste")
        if x.empty or x[col].isna().all():
            continue
        cells = []
        for t in TASTES:
            if t not in x.index or pd.isna(x.at[t, col]):
                cells.append("—")
            elif ci and pd.notna(x.at[t, "sp_lo"]):
                cells.append(f"{x.at[t, col]:.2f} [{x.at[t, 'sp_lo']:.2f}, {x.at[t, 'sp_hi']:.2f}]")
            else:
                cells.append(f"{x.at[t, col]:.2f}" if col != "mae" else f"{x.at[t, col]:.1f}")
        n = x["n"].dropna()
        n_txt = f"{int(n.min())}" if n.min() == n.max() else f"{int(n.min())}–{int(n.max())}"
        lines.append(f"| {lab} | " + " | ".join(cells) + f" | {n_txt} |")
    return "\n".join(lines)


def main() -> None:
    met = pd.read_csv(E1 / "metrics.csv")
    vec = pd.read_csv(E1 / "vector.csv")
    for s, name in [("recipe", "레시피 70개"), ("foods", "식품 557개(바깥 접기)")]:
        print(f"\n**{name} — Spearman ρ [95% 구간]**\n")
        print(table(met, s, "spearman", ci=True))
        print(f"\n**{name} — MAE(0–100점, 낮을수록 좋음)**\n")
        print(table(met, s, "mae", ci=False))
    print("\n**벡터 단위 — 가장 센 맛 맞힘 / 맛 모양 상관**\n")
    print("| 방법 | 레시피 | 식품 |\n|---|---:|---:|")
    for m, lab in LABEL.items():
        cells = []
        for s in ["recipe", "foods"]:
            x = vec[(vec["method"] == m) & (vec["set"] == s)]
            cells.append("—" if x.empty else f"{x['top_taste_acc'].iloc[0]:.2f} / {x['profile_r'].iloc[0]:.2f} (n={int(x['n_vec'].iloc[0])})")
        if any(c != "—" for c in cells):
            print(f"| {lab} | " + " | ".join(cells) + " |")
    print("\nV2 값은 NEVO 성분으로 계산했다: Based on data from NEVO online version 2025/9.0, RIVM, Bilthoven.")


if __name__ == "__main__":
    main()
