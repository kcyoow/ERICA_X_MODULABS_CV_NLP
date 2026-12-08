"""연결 모듈 점검: (1) 계산이 src/kr_calc와 같은지, (2) 요청 해석이 맞는지, (3) 팀원 최적화기와 끝까지 도는지.

실행: .venv/bin/python integration/test_bridge.py --teammate <TasteFit_AI 폴더>
  --teammate를 주면 그 폴더의 contracts·optimizer·adapters로 시연 레시피 10개 × 요청 6개를 끝까지 돌리고,
  결과를 우리 계산기(kr_calc)로 다시 재서 파이프라인 D와 같은 검사(방향, 크기 오차 ≤ 5%p, 다른 맛 ≤ 5%)를 센다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
from export_bundle import parse_display  # noqa: E402
from kr_calc import vector  # noqa: E402
from kr_modify import PHRASES  # noqa: E402
from tastefit_bridge import Bridge, rule_parse  # noqa: E402

BUNDLE = ROOT / "data/processed/integration/tastefit_bundle.json"

# 팀원의 평가 요청 40개에 대한 기대(부호 또는 정확한 값, 제약). 이 표는 사람이 문장을 읽고 정했다.
NAMES = ["밥", "새우", "마늘", "대파", "굴소스", "간장", "소금", "설탕", "새송이버섯", "식용유"]
ADDS = ["소금", "설탕", "식초", "표고버섯가루"]
SWAPS = ["저염굴소스", "저염간장"]
EXPECT = {
    "R01": {"salty": "-"}, "R02": {"salty": -0.10}, "R03": {"salty": -0.20}, "R04": {"salty": "-", "fixed": ["밥"]},
    "R05": {"salty": "-"}, "R06": {"salty": "-", "excluded": ["소금"]}, "R07": {"salty": "-"}, "R08": {"salty": -0.30},
    "R09": {"salty": "-"}, "R10": {"salty": "-"}, "R11": {"sweet": 0.15}, "R12": {"sweet": "-"}, "R13": {"sweet": -0.20},
    "R14": {"sweet": 0.10, "salty": 0}, "R15": {"sweet": 0.15, "excluded": ["설탕"]}, "R16": {"sweet": "-"},
    "R17": {"umami": "+"}, "R18": {"umami": 0.10}, "R19": {"umami": 0.25, "sweet": 0},
    "R20": {"umami": "+", "excluded": ["새송이버섯", "표고버섯가루"]}, "R21": {"umami": "-"}, "R22": {"umami": "+"},
    "R23": {"salty": "-", "umami": "+"}, "R24": {"salty": -0.30, "umami": 0.20}, "R25": {"salty": "-", "sweet": "-"},
    "R26": {"salty": "-", "sweet": "+"}, "R27": {"salty": "-", "sweet": "-", "umami": 0}, "R28": {"salty": "-", "sour": "+"},
    "R29": {"umami": "+", "sweet": "-", "excluded": ["소금"]}, "R30": {"salty": -0.10, "umami": 0.30}, "R31": {"sour": "+"},
    "R32": {"sour": "-"}, "R33": {"sour": 0.10, "sweet": 0}, "R34": {"sour": "-", "umami": "+"},
    "R35": {"sweet": "-", "fixed": ["밥"]}, "R36": {"sweet": "+", "umami": "+"}, "R37": {"salty": "+", "cap": 0.8},
    "R38": {"salty": 0.10, "sweet": -0.10}, "R39": {"umami": "+", "excluded": SWAPS}, "R40": {},
}


def matches(spec: dict | None, exp: dict) -> list[str]:
    if spec is None:
        return ["해석 못 함"]
    bad, ch = [], spec["changes"]
    for a in ["salty", "sweet", "umami", "sour", "bitter"]:
        want, got = exp.get(a), ch.get(a)
        if want is None:
            if got:
                bad.append(f"{a} 기대 없음, 결과 {got}")
        elif want == "+" and not (got and got > 0) or want == "-" and not (got and got < 0):
            bad.append(f"{a} 기대 {want}, 결과 {got}")
        elif isinstance(want, (int, float)) and (got is None or abs(got - want) > 1e-9):
            bad.append(f"{a} 기대 {want}, 결과 {got}")
    for key, field in [("fixed", "fixed_ingredients"), ("excluded", "excluded_ingredients")]:
        miss = [n for n in exp.get(key, []) if n not in spec[field]]
        if miss:
            bad.append(f"{key}에 {miss} 없음")
    if exp.get("cap") != spec["max_salinity_pct"] and ("cap" in exp or spec["max_salinity_pct"] is not None):
        bad.append(f"염도 상한 기대 {exp.get('cap')}, 결과 {spec['max_salinity_pct']}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teammate", default="")
    args = ap.parse_args()
    bridge = Bridge.load(str(BUNDLE), llm=False)
    b = bridge.bundle

    # (1) 계산 일치: 묶음 + 연결 모듈 vs 원래 계산기(kr_calc.vector, 원래 이름)
    rows = {f"mfds-{r['RCP_SEQ']}": r for r in json.load(open(ROOT / "data/raw/cookrcp01/cookrcp01.json"))["rows"]}
    worst = 0.0
    for rc in b["recipes"]:
        raw = parse_display(rows[rc["recipe_id"]]["RCP_PARTS_DTLS"])
        v0 = vector([{"name": i["name"], "grams": i["grams"]} for i in raw])
        v1 = bridge.values([(i["name"], i["grams"]) for i in rc["ingredients"]])
        for t in ["salty", "sweet", "umami", "sour", "unknown_share"]:
            worst = max(worst, abs(v1[t] - v0[t]) / max(abs(v0[t]), 1e-6) if abs(v0[t]) > 1e-9 else abs(v1[t]))
    print(f"(1) 계산 일치: 레시피 {len(b['recipes'])}개, 가장 큰 상대 차이 {worst:.2e}")

    # (2) 요청 해석
    ok = total = 0
    for (taste, d, s), phrases in PHRASES.items():
        for p in phrases:
            spec = rule_parse(p, NAMES, ADDS, SWAPS)
            total += 1
            ok += spec is not None and spec["changes"] == {taste: round(d * s, 4)}
    print(f"(2a) F2 요청 문장: {ok}/{total} 정확히 맞음")
    reqs = json.load(open(args.teammate + "/examples/evaluation_requests.ko.json"))["requests"] if args.teammate else []
    fails = []
    for r in reqs:
        bad = matches(rule_parse(r["prompt"], NAMES, ADDS, SWAPS), EXPECT[r["request_id"]])
        if bad:
            fails.append((r["request_id"], r["prompt"], bad))
    if reqs:
        print(f"(2b) 팀원 요청 40개: {len(reqs) - len(fails)}/{len(reqs)} 기대와 같음")
        for f in fails:
            print("     ", *f)

    if not args.teammate:
        return
    # (3) 팀원 최적화기와 끝까지
    sys.path.insert(0, args.teammate)
    from adapters import JsonTeammateAdapter  # noqa: E402
    from optimizer import NoFeasibleRecipe, rebalance  # noqa: E402
    master = bridge.master()
    requests = ["조금 덜 짜게 해 주세요", "짠맛을 30% 줄여 주세요", "덜 짜고 감칠맛은 더 풍부하게 해 주세요",
                "단맛을 조금 높여 주세요", "감칠맛을 조금 더 살려 주세요", "짠맛을 줄이되 단맛은 약간 더해 주세요"]
    stats = {"runs": 0, "infeasible": 0, "dir_ok": 0, "err_ok": 0, "other_ok": 0, "all_ok": 0, "issues": 0, "swaps": 0}
    example = None
    for recipe in bridge.recipes(demo=True):
        for req in requests:
            target = bridge.parse_request(req, recipe)
            stats["runs"] += 1
            try:
                result = rebalance(recipe, target, master, bridge.taste_vector, bridge.substitutions,
                                   bridge.additions_for(recipe, target), bridge.contributions)
            except NoFeasibleRecipe:
                stats["infeasible"] += 1
                continue
            writeup = bridge.write_recipe(recipe, result)
            issues = bridge.check_recipe(writeup, result)
            stats["issues"] += bool(issues)
            stats["swaps"] += bool(result.substitutions)
            v0 = bridge.values([(i.name, i.grams) for i in recipe.ingredients])
            v1 = bridge.values([(i.name, i.grams) for i in result.ingredients])
            asked = {a.value: x for a, x in target.changes.items() if x}
            d_ok = all((v1[a] / v0[a] - 1) * x > 0 and abs(v1[a] / v0[a] - 1) >= 0.02 for a, x in asked.items() if v0[a] > 1e-9)
            e_ok = all(abs((v1[a] / v0[a] - 1) - x) <= 0.05 for a, x in asked.items() if v0[a] > 1e-9)
            o_ok = all(abs(v1[a] / v0[a] - 1) <= 0.05 for a in ["salty", "sweet", "umami", "sour"] if a not in asked and v0[a] > 1e-9)
            stats["dir_ok"] += d_ok
            stats["err_ok"] += e_ok
            stats["other_ok"] += o_ok
            stats["all_ok"] += d_ok and e_ok and o_ok
            if example is None and result.substitutions:
                example = (recipe, req, target, result, writeup, issues)
    print("(3) 팀원 최적화기:", stats)
    if example:
        recipe, req, target, result, writeup, issues = example
        print(f"    예: {recipe.name} / {req} → 목표 { {a.value: x for a, x in target.changes.items()} }")
        print("    바꾼 재료:", result.substitutions, "| 못 맞춘 맛:", [a.value for a in result.unmet_axes])
        print("    설명:", *writeup.reasons, sep="\n      ")
        print("    검사 문제:", issues or "없음")
    # JSON 연결(팀원 adapters)도 한 번
    adapter = JsonTeammateAdapter(bridge.call)
    rc = bridge.recipes(demo=True)[0]
    tv = adapter.taste_vector(rc)
    spec = adapter.parse_request("조금 덜 짜게", rc)
    res = rebalance(rc, spec, master, adapter.taste_vector, bridge.substitutions, bridge.additions_for(rc, spec), bridge.contributions)
    wu = adapter.write_recipe(rc, res)
    print(f"(4) JSON 연결: 염도 {tv.salinity_pct:.2f}%, 짠맛 비율 {tv.ratios[list(tv.ratios)[1]]:.2f}, 목표 {dict((a.value, x) for a, x in spec.changes.items())},"
          f" 검사 문제 {adapter.check_recipe(wu, res) or '없음'}")
    parsed = adapter.parse_recipe("간단 볶음밥\n밥 200g, 간장 10g, 대파 15g, 식용유 8g\n1. 기름에 대파를 볶다가 밥과 간장을 넣어 볶는다.")
    print(f"    글 레시피 읽기: {parsed.name}, 재료 {[(i.name, i.grams) for i in parsed.ingredients]}, 순서 {len(parsed.steps)}개")


if __name__ == "__main__":
    main()
