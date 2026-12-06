"""한식 오미 계산기 v1: 재료 g × 100 g당 성분으로 요리의 짠·단·감칠·신 지표를 낸다.

성분 출처
  나트륨·당류   국가표준식품성분 DB 10.4. 재료 이름은 LLM이 고른 항목(data/processed/kr_match.json)으로 잇는다.
  감칠·신       data/umami_acid_table.csv (유리 글루탐산·IMP·GMP mg/100 g, 산 g/100 g; 문헌·추정 표시)
  물·얼음       성분 0. 이름에 '저염'이 있으면 나트륨 ×0.7(가정: 저나트륨 표시 기준 25% 이상 감소).
지표(요리 100 g당 농도)
  짠맛 = 나트륨 mg, 단맛 = 당류 g, 신맛 = 산 g,
  감칠맛 = EUC g(MSG 상당) = Σglu + 1218 × Σglu × (ΣIMP + 2.3 × ΣGMP)  (모두 g/100 g, Yamaguchi 식)
요청한 변화는 바꾸기 전후 지표의 비율(새 값 ÷ 원래 값 − 1)로 잰다.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
KFCT = ROOT / "data/raw/kfct_db_10_4/식품성분표(10개정판).xlsx"
TABLE = ROOT / "data/umami_acid_table.csv"
TASTES = ["salty", "sweet", "umami", "sour"]
KO = {"salty": "짠맛", "sweet": "단맛", "umami": "감칠맛", "sour": "신맛"}
WATER = {"물", "얼음", "끓는물", "찬물", "생수", "뜨거운물", "따뜻한물", "육수용물", "얼음물"}
ITEM = re.compile(r"^(?P<name>[^\d]+?)\s*(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>kg|g|ml|L)\b", re.I)
# 재료 연결(kr_match.json)을 만들 때와 같은 규칙이어야 한다(src/kr_sodium_check.py의 DROP과 같음)
DROP = ["다진", "채썬", "썬", "삶은", "데친", "구운", "말린", "냉동", "손질한", "깐", "볶은", "다져서", "곱게", "약간의"]
OILS = {"식용유", "포도씨유", "카놀라유", "현미유", "해바라기유", "옥수수유", "올리브유", "올리브오일", "콩기름", "튀김기름", "버터"}
# 더할 수 있는 재료(요청한 맛을 올릴 때만)와 그 성분
ADDITIVES = {"salty": "소금", "sweet": "설탕", "sour": "식초", "umami": "표고버섯가루"}


def clean(name: str) -> str:
    n = re.sub(r"\(.*?\)|\[.*?\]|<.*?>", "", name)
    n = re.sub(r"[^가-힣a-zA-Z ]", "", n).strip()
    for w in DROP:
        n = n.replace(w, "")
    return n.replace(" ", "")


@lru_cache(maxsize=1)
def kfct() -> pd.DataFrame:
    x = pd.read_excel(KFCT, sheet_name="국가표준식품성분 Database 10.4", header=None)
    d = x.iloc[3:, [3, 11, 26]].copy()
    d.columns = ["name", "sugar_g", "na_mg"]
    d["name"] = d["name"].astype(str).str.strip()
    for c in ["sugar_g", "na_mg"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
    return d.reset_index(drop=True)


@lru_cache(maxsize=1)
def match() -> dict:
    p = PROC / "kr_match.json"
    return json.loads(p.read_text()) if p.exists() else {}


@lru_cache(maxsize=1)
def kfct_by_name() -> dict:
    """kr_match.json의 pick은 kfct_names.json(나트륨 결측 행을 뺀 목록)의 번호다. 번호 → 이름 → 행으로 찾는다."""
    names = json.loads((PROC / "kfct_names.json").read_text())
    rows = {}
    for _, r in kfct().iterrows():
        rows.setdefault(r["name"], r)
    return {i: rows.get(n) for i, n in enumerate(names)}


@lru_cache(maxsize=1)
def table() -> pd.DataFrame:
    return pd.read_csv(TABLE)


def table_row(name: str):
    """이름에 들어 있는 키워드 중 가장 뒤에 끝나는 것(한국어 복합명사는 뒤가 중심), 같으면 긴 것."""
    best, key = None, (-1, -1)
    for _, r in table().iterrows():
        i = name.rfind(r["keyword"])
        if i >= 0:
            k = (i + len(r["keyword"]), len(r["keyword"]))
            if k > key:
                best, key = r, k
    return best


@lru_cache(maxsize=4096)
def comp(name: str) -> tuple:
    """(na_mg, sugar_g, glu_mg, imp_mg, gmp_mg, acid_g, known) per 100 g."""
    n = clean(name)
    if n in WATER or n.endswith("물") and n[:-1] in {"끓는", "찬", "뜨거운", "따뜻한"}:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True)
    if (n.endswith("기름") or n in OILS) and n not in {"우유", "두유"}:  # 기름류는 나트륨·당 0
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True)
    special = {"소금": (38758.0, 0.0), "설탕": (0.0, 99.9), "식초": (2.0, 0.0), "표고버섯가루": (13.0, 9.0)}
    na, sugar, known = 0.0, 0.0, False
    if n in special:
        na, sugar = special[n]
        known = True
    else:
        m = match().get(n)
        row = kfct_by_name().get(m["pick"]) if m and m.get("pick", -1) >= 0 else None
        if row is not None:
            na, sugar, known = float(row["na_mg"]), float(row["sugar_g"]), True
    if "저염" in n:
        na *= 0.7
    t = table_row("건표고" if n == "표고버섯가루" else n)
    glu, imp, gmp, acid = (0.0, 0.0, 0.0, 0.0) if t is None else (float(t.glu_mg), float(t.imp_mg), float(t.gmp_mg), float(t.acid_g))
    return (na, sugar, glu, imp, gmp, acid, known)  # known은 나트륨·당을 아는지(성분 DB 연결)만 뜻한다


def parse_parts(text: str) -> list[dict]:
    items = []
    for line in str(text).split("\n"):
        for it in re.split(r",\s*", line):
            m = ITEM.match(it.strip())
            if m:
                g = float(m["num"]) * (1000 if m["unit"].lower() in ("kg", "l") else 1)
                n = clean(m["name"])
                if n and g > 0:
                    items.append({"name": n, "grams": g})
    return items


def vector(items: list[dict]) -> dict:
    """요리 100 g당 지표와 총량. items: [{"name", "grams"}]"""
    tot = sum(i["grams"] for i in items)
    s = [0.0] * 6
    unknown = 0.0
    for i in items:
        c = comp(i["name"])
        for k in range(6):
            s[k] += i["grams"] * c[k] / 100
        if not c[6]:
            unknown += i["grams"]
    if tot <= 0:
        return {t: 0.0 for t in TASTES} | {"mass": 0.0, "na_total_mg": 0.0, "unknown_share": 1.0}
    na, sugar, glu, imp, gmp, acid = [v / tot * 100 for v in s]  # 100 g당
    glu_g, imp_g, gmp_g = glu / 1000, imp / 1000, gmp / 1000
    euc = glu_g + 1218 * glu_g * (imp_g + 2.3 * gmp_g)
    return {"salty": na, "sweet": sugar, "umami": euc, "sour": acid, "mass": tot, "na_total_mg": s[0],
            "unknown_share": unknown / tot}


def change(before: dict, after: dict) -> dict:
    return {t: (after[t] / before[t] - 1) if before[t] > 1e-9 else float("nan") for t in TASTES}
