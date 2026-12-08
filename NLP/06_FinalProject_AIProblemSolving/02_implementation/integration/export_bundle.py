"""팀원 웹사이트(TasteFit_AI)에 넘길 데이터 묶음을 만든다. 팀원 저장소의 contracts.py·adapters.py 형식을 따른다.

담는 것
  ingredient_master : 재료 이름 → per_100g(나트륨·당류·유리 글루탐산·IMP·GMP·유기산), 조절 범위, 출처
  recipes           : 식약처 COOKRCP01 중 F2와 같은 조건을 통과한 레시피(재료 g, 조리 순서, 분류)
  demo_recipe_ids   : 시연용 한 요리군(밥) 10개
  reference         : 오미 비율(ratio)의 기준값(시연 10개의 중앙값, 전체 중앙값)
  substitutions     : 짠맛 양념의 저염 제품(나트륨 30% 감소 가정)
  additions         : 맛을 올릴 때 더할 수 있는 재료(소금·설탕·식초·표고버섯가루)
계산식은 src/kr_calc.py(한식 계산기 v1)와 같다. 묶음만 있으면 integration/tastefit_bridge.py가 같은 값을 낸다.
출력: data/processed/integration/tastefit_bundle.json (로컬 전용)
실행: .venv/bin/python integration/export_bundle.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kr_calc import ADDITIVES, ITEM, clean, comp, parse_parts, table_row, vector  # noqa: E402
from kr_modify import is_lever  # noqa: E402

# 식약처 재료 글은 "양념장 간장 10g"처럼 소제목이 첫 재료 앞에 붙는다. 계산기는 붙은 이름(양념장간장)으로 성분을 찾았으므로
# 성분은 그 이름으로 두고, 화면에 보일 이름만 소제목을 뗀다.
HEADER = re.compile(r"^(재료|주재료|부재료|양념|양념장|소스|드레싱|고명|장식|곁들임|토핑|반죽|육수|국물|속|쌈)$|(소스|드레싱|양념장?|육수|국물|반죽|고명|재료|곁들임채소|토핑)$")


def parse_display(text: str) -> list[dict]:
    """kr_calc.parse_parts와 같은 항목을 같은 순서로 내고, 화면용 이름(display)을 더한다."""
    out = []
    for line in str(text).split("\n"):
        for it in re.split(r",\s*", line):
            m = ITEM.match(it.strip())
            if not m:
                continue
            g = float(m["num"]) * (1000 if m["unit"].lower() in ("kg", "l") else 1)
            raw = clean(m["name"])
            if not raw or g <= 0:
                continue
            toks = m["name"].split()
            disp = raw
            if len(toks) >= 2 and HEADER.search(clean(toks[0])):
                disp = clean(" ".join(toks[1:])) or raw
            out.append({"name": raw, "display": disp, "grams": g})
    return out

OUT = ROOT / "data/processed/integration"
SRC_RECIPE = "식약처 조리식품의 레시피 DB(COOKRCP01) 재료 정보"
SRC_KFCT = "국가표준식품성분표 10.4 개정판(농촌진흥청), 이름 연결은 kr_match.json"
SRC_TABLE = "문헌표 data/umami_acid_table.csv(유리 글루탐산·IMP·GMP·유기산)"
SALTY_SWAP = ["간장", "진간장", "국간장", "양조간장", "된장", "고추장", "쌈장", "굴소스", "멸치액젓", "까나리액젓", "액젓", "춘장"]
LOW_SODIUM = 0.7  # kr_calc와 같은 가정: '저염' 제품은 나트륨 30% 감소


def steps_of(r: dict) -> list[str]:
    out = []
    for k in range(1, 21):
        s = (r.get(f"MANUAL{k:02d}") or "").strip()
        if s:
            s = re.sub(r"^\d+\.\s*", "", s)
            s = re.sub(r"[a-z]$", "", s).strip()  # 식약처 순서 글 끝의 사진 표시(a, b, …)
            out.append(s)
    return out


def merged(items: list[dict], profiles: dict) -> list[dict]:
    """화면 이름으로 바꾸고, 같은 이름이 두 번 나오면(데치기용 소금 등) 합친다. 팀원 형식은 재료 이름 중복을 허용하지 않는다.
    profiles: 화면 이름 → 성분을 찾은 원래 이름. 같은 화면 이름에 성분이 다른 원래 이름이 오면 원래 이름을 그대로 쓴다."""
    acc: dict[str, float] = {}
    for it in items:
        raw = it["name"]
        for name in (it["display"], raw, f"{it['display']}({raw})"):  # 앞 이름이 성분이 다른 재료에 이미 쓰였으면 다음 이름
            first = profiles.setdefault(name, raw)
            if first == raw or comp(first) == comp(raw):
                break
        acc[name] = acc.get(name, 0.0) + it["grams"]
    return [{"name": n, "grams": round(g, 3)} for n, g in acc.items()]


def profile(name: str, low_sodium_of: str | None = None) -> dict:
    """name: 성분을 찾을 이름(계산기가 쓴 원래 이름). low_sodium_of: 저염 제품이면 원래 제품 이름."""
    na, sugar, glu, imp, gmp, acid, known = comp(low_sodium_of or name)
    src = {}
    if known:
        src["sodium_mg"] = src["sugars_g"] = SRC_KFCT
    in_table = table_row("건표고" if (low_sodium_of or name) == "표고버섯가루" else (low_sodium_of or name)) is not None
    src["free_glutamate_mg"] = src["imp_mg"] = src["gmp_mg"] = src["organic_acids_g"] = SRC_TABLE if in_table else "문헌표에 없음(0으로 계산)"
    if low_sodium_of:
        na *= LOW_SODIUM
        src["sodium_mg"] = f"가정값: {low_sodium_of}의 나트륨 × {LOW_SODIUM}(저염 제품)"
    return {"per_100g": {"sodium_mg": round(na, 4) if known else None, "sugars_g": round(sugar, 4) if known else None,
                         "free_glutamate_mg": round(glu, 4), "imp_mg": round(imp, 4), "gmp_mg": round(gmp, 4),
                         "organic_acids_g": round(acid, 4)},
            "unit_grams": {}, "quantity_ratio_bounds": [0.0, 2.5] if is_lever(low_sodium_of or name) else [1.0, 1.0],
            "sources": src}


def main() -> None:
    rows = json.load(open(ROOT / "data/raw/cookrcp01/cookrcp01.json"))["rows"]
    recipes, values, profiles = [], {}, {}
    for r in rows:
        items = parse_display(r.get("RCP_PARTS_DTLS", ""))
        assert [(i["name"], i["grams"]) for i in items] == [(i["name"], i["grams"]) for i in parse_parts(r.get("RCP_PARTS_DTLS", ""))]
        if len(items) < 2:
            continue
        v = vector(items)
        if v["unknown_share"] > 0.10:  # kr_modify(F2 레시피 풀)와 같은 조건
            continue
        items = merged(items, profiles)
        rid = f"mfds-{r['RCP_SEQ']}"
        recipes.append({"recipe_id": rid, "name": r["RCP_NM"].strip(), "category": r.get("RCP_PAT2", ""),
                        "method": r.get("RCP_WAY2", ""),
                        "ingredients": [{"name": i["name"], "amount": f"{i['grams']:g} g", "grams": i["grams"],
                                         "amount_source": SRC_RECIPE} for i in items],
                        "steps": steps_of(r),
                        "official": {"sodium_mg_per_serving": float(r["INFO_NA"]) if str(r.get("INFO_NA", "")).replace(".", "", 1).isdigit() else None,
                                     "serving_g": float(r["INFO_WGT"]) if str(r.get("INFO_WGT", "")).replace(".", "", 1).isdigit() else None}})
        values[rid] = v
    # 시연 10개: '밥' 요리(죽·리조또 제외) 중 짠맛 양념이 있고 단·짠·감칠 값이 모두 있는 레시피.
    # 볶음밥·비빔밥·덮밥·김밥·주먹밥을 먼저, 이름이 같은 레시피는 하나만, 레시피 번호순으로 고정한다.
    def ok(rc):
        v = values[rc["recipe_id"]]
        has_salty_lever = any(is_lever(profiles[i["name"]]) and comp(profiles[i["name"]])[0] >= 500 for i in rc["ingredients"])
        return (rc["category"] == "밥" and not re.search(r"죽|리조또|약식|범벅", rc["name"]) and has_salty_lever
                and v["salty"] >= 50 and v["sweet"] >= 0.5 and v["umami"] > 0.005)
    num = lambda rc: int(rc["recipe_id"].split("-")[1])
    pool = sorted((rc for rc in recipes if ok(rc)), key=lambda rc: (not re.search(r"볶음밥|비빔밥|덮밥|김밥|주먹밥", rc["name"]), num(rc)))
    demo, seen = [], set()
    for rc in pool:
        if rc["name"].replace(" ", "") not in seen:
            seen.add(rc["name"].replace(" ", ""))
            demo.append(rc)
    demo = demo[:10]
    for a in ADDITIVES.values():
        profiles.setdefault(a, a)
    master = {d: profile(raw) for d, raw in sorted(profiles.items())}
    subs = {}
    for d, raw in sorted(profiles.items()):
        if d in SALTY_SWAP and comp(raw)[6]:  # 기본 양념 이름과 정확히 같을 때만(소스 이름에 '간장'이 들어간 경우 등은 뺀다)
            alt = f"저염{d}"
            if alt not in master:  # 레시피에 이미 있는 저염 제품이면 계산기가 쓴 그 값을 그대로 둔다
                master[alt] = profile(alt, low_sodium_of=raw)
            subs[d] = [alt]

    def ref(keys):
        out = {}
        for t, unit in [("salty", "나트륨 mg/100 g"), ("sweet", "당류 g/100 g"), ("umami", "EUC g/100 g"), ("sour", "유기산 g/100 g")]:
            xs = [values[k][t] for k in keys]
            m = median(xs)
            pos = [x for x in xs if x > 0]
            out[t] = {"value": m if m > 0 else (median(pos) if pos else None), "unit": unit,
                      "rule": "중앙값" if m > 0 else "0보다 큰 값의 중앙값(중앙값이 0이라서)"}
        return out

    bundle = {
        "data_kind": "observed",
        "notice": ("식약처 레시피와 국가표준식품성분표로 계산한 값이다. 맛의 세기가 아니라 맛 성분의 농도이고, "
                   "감칠맛은 EUC(유리 글루탐산과 핵산의 상승 효과 식), 신맛은 유기산 양이다. 쓴맛은 계산하지 않는다."),
        "version": "kr_calc v1 (2026-12-07)",
        "reference": {"demo10": ref([rc["recipe_id"] for rc in demo]), "all": ref(list(values))},
        "default_reference": "demo10",
        "ingredient_master": master,
        "recipes": recipes,
        "demo_recipe_ids": [rc["recipe_id"] for rc in demo],
        "substitutions": subs,
        "additions": {t: n for t, n in ADDITIVES.items()},
        "additions_rule": "맛을 올리는 요청일 때만 그 맛의 재료 하나를, 레시피 총량의 10%까지(파이프라인 D와 같음)",
        "lever_rule": "나트륨 ≥ 500 mg, 당류 ≥ 30 g, 유리 글루탐산 ≥ 200 mg, 유기산 ≥ 0.5 g, IMP ≥ 100 mg 또는 GMP ≥ 50 mg(100 g당)인 재료만 0–2.5배로 조절하고 나머지는 고정",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "tastefit_bundle.json"
    path.write_text(json.dumps(bundle, ensure_ascii=False, allow_nan=False, indent=1))
    print(f"recipes {len(recipes)}, demo {len(demo)}: {[rc['name'] for rc in demo]}")
    print(f"ingredients {len(master)}, low-sodium swaps {len(subs)}, size {path.stat().st_size / 1e6:.2f} MB")
    print("reference demo10:", {t: round(x['value'], 4) for t, x in bundle['reference']['demo10'].items()})


if __name__ == "__main__":
    main()
