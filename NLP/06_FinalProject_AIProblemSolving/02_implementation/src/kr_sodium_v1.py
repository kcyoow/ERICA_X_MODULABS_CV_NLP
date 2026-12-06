"""한식 짠맛 계산기 v1 점검: LLM 재료 연결(kr_match.json)과 kr_calc로 COOKRCP01 공식 나트륨(INFO_NA)과 비교한다.

v0(규칙 연결)와 같은 비교를 하고, 소금 쓰임 가설도 본다: 소금을 모두 셈 / 5 g 이상 소금은 뺌(데치기·절이기 추정).
실행: .venv/bin/python src/kr_sodium_v1.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kr_calc import parse_parts, vector  # noqa: E402
from metrics import spearman  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def report(df: pd.DataFrame, col: str, label: str) -> None:
    for lo in [0, 100]:
        g = df[(df["known"] >= 0.9) & (df["info_na"] >= max(lo, 0.01))]
        r = g[col] / g["info_na"]
        print(f"{label} | INFO_NA>={lo}: n={len(g)}, rho={spearman(g[col], g['info_na']):.2f}, "
              f"median ratio={r.median():.2f}, ±30%={((r > 0.7) & (r < 1.3)).mean():.2f}, ×2={((r > 0.5) & (r < 2)).mean():.2f}")


def main() -> None:
    rows = json.load(open(ROOT / "data/raw/cookrcp01/cookrcp01.json"))["rows"]
    out = []
    for r in rows:
        items = parse_parts(r.get("RCP_PARTS_DTLS", ""))
        if not items:
            continue
        v = vector(items)
        no_big_salt = [i for i in items if not (i["name"] == "소금" and i["grams"] >= 5)]
        out.append({"name": r.get("RCP_NM"), "info_na": pd.to_numeric(r.get("INFO_NA"), errors="coerce"),
                    "calc": v["na_total_mg"], "calc_nosalt5": vector(no_big_salt)["na_total_mg"],
                    "known": 1 - v["unknown_share"], "mass": v["mass"]})
    df = pd.DataFrame(out)
    df.to_csv(ROOT / "data/processed/kr_cookrcp01_sodium_v1.csv", index=False)
    print(f"recipes {len(df)}, known mass ≥90%: {(df['known'] >= 0.9).sum()}")
    report(df, "calc", "v1 모두")
    report(df, "calc_nosalt5", "v1 소금5g+ 뺌")


if __name__ == "__main__":
    main()
