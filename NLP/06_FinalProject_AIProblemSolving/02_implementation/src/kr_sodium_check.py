"""한식 짠맛 계산기 v0 점검: 식약처 레시피(COOKRCP01)의 공식 나트륨과 우리 계산을 비교한다.

계산: 재료 문자열에서 '이름 + g/ml'을 읽고, 이름을 국가표준식품성분 DB 10.4에 규칙으로 이어서
      나트륨 = Σ (g ÷ 100 × 100 g당 나트륨). ml은 1 g으로 본다(v0).
비교: 공식값 INFO_NA(1인분 mg)와 Spearman ρ, 비율(계산 ÷ 공식)의 중앙값, ±30% 안 비율.
      재료를 거의 다 이은 레시피(양이 있는 재료의 90% 이상 연결)만 쓴다.
출력: data/processed/kr_cookrcp01_sodium.csv, 이어지지 않은 이름 상위 목록은 화면에
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import spearman  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
PROC = ROOT / "data/processed"
KFCT = RAW / "kfct_db_10_4/식품성분표(10개정판).xlsx"
ITEM = re.compile(r"^(?P<name>[^\d]+?)\s*(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>kg|g|ml|L)\b", re.I)
DROP = ["다진", "채썬", "썬", "삶은", "데친", "구운", "말린", "냉동", "손질한", "깐", "볶은", "다져서", "곱게", "약간의"]
SYN = {  # 레시피 이름 → 성분 DB 기본 이름 (자주 나오는데 규칙으로 안 이어지는 것)
    "달걀": "달걀", "계란": "달걀", "물": "물", "청양고추": "고추", "홍고추": "고추", "풋고추": "고추",
    "대파": "파", "쪽파": "파", "실파": "파", "참기름": "참기름", "들기름": "들기름", "식용유": "대두유",
    "올리브유": "올리브유", "후춧가루": "후추", "후추": "후추", "깨": "참깨", "통깨": "참깨", "참깨": "참깨",
    "진간장": "간장", "국간장": "간장", "저염간장": "간장", "양조간장": "간장", "맛술": "미림",
    "올리고당": "올리고당", "물엿": "물엿", "멸치액젓": "멸치젓", "까나리액젓": "까나리젓", "새우젓": "새우젓",
    "배추김치": "김치", "김치": "김치", "마늘": "마늘", "생강": "생강", "양파": "양파", "당근": "당근",
    "애호박": "호박", "감자": "감자", "고구마": "고구마", "두부": "두부", "닭가슴살": "닭고기", "돼지고기": "돼지고기",
    "소고기": "소고기", "쇠고기": "소고기", "우유": "우유", "버터": "버터", "무염버터": "버터", "치즈": "치즈",
}


def load_kfct() -> pd.DataFrame:
    x = pd.read_excel(KFCT, sheet_name="국가표준식품성분 Database 10.4", header=None)
    d = x.iloc[3:, [3, 11, 26]].copy()
    d.columns = ["name", "sugar_g", "na_mg"]
    d["name"] = d["name"].astype(str).str.strip()
    for c in ["sugar_g", "na_mg"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["na_mg"])
    d["base"] = d["name"].str.split(",").str[0].str.replace(" ", "", regex=False)
    d["raw"] = d["name"].str.contains("생것")
    return d.reset_index(drop=True)


def clean(name: str) -> str:
    n = re.sub(r"\(.*?\)|\[.*?\]|<.*?>", "", name)
    n = re.sub(r"[^가-힣a-zA-Z ]", "", n).strip()
    for w in DROP:
        n = n.replace(w, "")
    return n.replace(" ", "")


def build_matcher(k: pd.DataFrame):
    by_base = {}
    for base, g in k.groupby("base"):
        g = g.sort_values(["raw", "name"], key=lambda s: s.map(lambda v: (not v) if isinstance(v, (bool, np.bool_)) else len(str(v))))
        by_base[base] = g.iloc[0]
    bases = sorted(by_base, key=len, reverse=True)

    def match(n: str):
        n = SYN.get(n, n)
        if n in by_base:
            return by_base[n]
        if n.startswith("저염") and n[2:] in by_base:
            return by_base[n[2:]]
        for b in bases:  # 가장 긴 기본 이름이 들어 있으면 그것
            if len(b) >= 2 and (b in n):
                return by_base[b]
        return None
    return match


def main() -> None:
    k = load_kfct()
    match = build_matcher(k)
    rows = json.load(open(RAW / "cookrcp01/cookrcp01.json"))["rows"]
    out, miss = [], Counter()
    for r in rows:
        na = pd.to_numeric(r.get("INFO_NA"), errors="coerce")
        tot, n_amt, n_hit, items = 0.0, 0, 0, 0
        for line in str(r.get("RCP_PARTS_DTLS", "")).split("\n"):
            for it in re.split(r",\s*", line):
                it = it.strip()
                if not it:
                    continue
                items += 1
                m = ITEM.match(it)
                if not m:
                    continue
                g = float(m["num"]) * (1000 if m["unit"].lower() in ("kg", "l") else 1)
                n_amt += 1
                row = match(clean(m["name"]))
                if row is None:
                    miss[clean(m["name"])] += 1
                    continue
                n_hit += 1
                tot += g / 100 * row["na_mg"]
        out.append({"rcp_seq": r.get("RCP_SEQ"), "name": r.get("RCP_NM"), "type": r.get("RCP_PAT2"),
                    "info_na": na, "calc_na": tot, "items": items, "with_amount": n_amt, "matched": n_hit})
    df = pd.DataFrame(out)
    df["match_share"] = df["matched"] / df["with_amount"].replace(0, np.nan)
    df.to_csv(PROC / "kr_cookrcp01_sodium.csv", index=False)
    good = df[(df["match_share"] >= 0.9) & (df["info_na"] > 0)]
    ratio = good["calc_na"] / good["info_na"]
    print(f"recipes {len(df)}, >=90% matched {len(good)}")
    print(f"Spearman calc vs INFO_NA: {spearman(good['calc_na'], good['info_na']):.2f}")
    print(f"ratio calc/official: median {ratio.median():.2f}, within ±30%: {((ratio > 0.7) & (ratio < 1.3)).mean():.2f}, "
          f"within ×2: {((ratio > 0.5) & (ratio < 2)).mean():.2f}")
    print("top unmatched:", miss.most_common(30))


if __name__ == "__main__":
    main()
