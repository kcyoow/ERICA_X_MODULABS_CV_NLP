"""파이프라인 D v1(양 조절)과 F2 학습·평가 데이터 만들기.

D: 요청한 맛(짠·단·감칠·신)을 목표(±15% 또는 ±30%)만큼 바꾸도록 양념 재료의 배율을 최적화한다.
   올릴 때만 더하기 재료 1개(소금·설탕·식초·표고버섯가루)를 쓸 수 있다. 다른 재료로 바꾸기는 v1에서 하지 않는다.
   목표 함수의 가중치는 미리 정했다(평가 세트를 보고 고르지 않음).
검사(모두 통과해야 정답으로 씀): |요청 맛 변화 − 목표| ≤ 5%p, 다른 맛 |변화| ≤ 5%(원래 값이 기준 BASE_MIN 이상일 때),
   원래 기준 미만이던 맛이 기준 이상으로 새로 생기지 않음(12/8 추가), 바뀐 재료 ≤ 3개, 총량 변화 ≤ 10%.
   재료는 이름별로 합쳐서 센다(12/8 수정: 같은 이름이 두 번 나오는 레시피에서 원래 재료를 합치지 않던 것을 고침).
   양 조절기(solve)도 12/8에 고쳤다: 새로 생기는 맛에 벌점, 바꾼 재료만 반올림, 반올림 한 칸 위·아래 시험,
   only로 받은 주재료는 0.7~1.3배 안(설명은 solve 머리말). 이 파일을 다시 실행하면 학습·평가 정답이 새 양 조절기로 바뀐다.
데이터: 식약처 COOKRCP01 중 재료 양이 다 g·ml이고 성분을 아는 질량이 90% 이상인 레시피.
   레시피 단위로 학습 70% / 검증 15% / 평가 15% (시드 0).
출력(data/processed/, 로컬 전용): f2_train.jsonl, f2_val.jsonl, f2_test.jsonl(평가 사례, D의 답 포함), f2_stats.json
실행: .venv/bin/python src/kr_modify.py
"""
from __future__ import annotations

import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kr_calc import ADDITIVES, KO, TASTES, change, comp, parse_parts, vector  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
RAW = ROOT / "data/raw"
BASE_MIN = {"salty": 50.0, "sweet": 0.5, "umami": 0.005, "sour": 0.05}  # 이보다 작으면 그 맛 요청은 만들지 않는다
PHRASES = {
    ("salty", -1, 0.15): ["조금 덜 짜게 해 줘", "간을 살짝 약하게 해 줘", "나트륨을 조금 줄여 줘"],
    ("salty", -1, 0.30): ["훨씬 덜 짜게 해 줘", "간을 많이 약하게 해 줘", "나트륨을 크게 줄여 줘"],
    ("salty", 1, 0.15): ["조금 더 짜게 해 줘", "간을 살짝 세게 해 줘"],
    ("salty", 1, 0.30): ["훨씬 더 짜게 해 줘", "간을 확 세게 해 줘"],
    ("sweet", -1, 0.15): ["조금 덜 달게 해 줘", "단맛을 살짝 줄여 줘"],
    ("sweet", -1, 0.30): ["훨씬 덜 달게 해 줘", "단맛을 크게 줄여 줘"],
    ("sweet", 1, 0.15): ["조금 더 달게 해 줘", "단맛을 살짝 올려 줘"],
    ("sweet", 1, 0.30): ["훨씬 더 달게 해 줘", "단맛을 확 올려 줘"],
    ("umami", -1, 0.15): ["감칠맛을 조금 줄여 줘"],
    ("umami", -1, 0.30): ["감칠맛을 많이 줄여 줘"],
    ("umami", 1, 0.15): ["감칠맛을 조금 더 살려 줘", "조금 더 감칠맛 나게 해 줘"],
    ("umami", 1, 0.30): ["감칠맛을 훨씬 진하게 해 줘", "훨씬 더 감칠맛 나게 해 줘"],
    ("sour", -1, 0.15): ["조금 덜 시게 해 줘", "신맛을 살짝 줄여 줘"],
    ("sour", -1, 0.30): ["훨씬 덜 시게 해 줘", "신맛을 크게 줄여 줘"],
    ("sour", 1, 0.15): ["조금 더 새콤하게 해 줘", "신맛을 살짝 올려 줘"],
    ("sour", 1, 0.30): ["훨씬 더 새콤하게 해 줘", "신맛을 확 올려 줘"],
}
SYSTEM = ("너는 요리 레시피를 사용자의 입맛에 맞게 고치는 도우미다. 기존 재료의 양을 바꾸거나, 꼭 필요하면 "
          "소금·설탕·식초·표고버섯가루 중 하나를 더할 수 있다. 다른 재료로 바꾸지는 않는다. 답은 JSON만 쓴다.")


def is_lever(name: str) -> bool:
    na, sugar, glu, imp, gmp, acid, _ = comp(name)
    return na >= 500 or sugar >= 30 or glu >= 200 or acid >= 0.5 or imp >= 100 or gmp >= 50


def is_changed(a: float, b: float) -> bool:
    return (a == 0 and b > 0) or abs(b - a) > max(0.1, 0.02 * a)


def rnd(g: float) -> float:
    """5 g 미만은 0.1 g, 그 이상은 0.5 g 단위."""
    return round(g, 1) if g < 5 else round(g * 2) / 2


def josa(word: str, pair=("을", "를")) -> str:
    c = word[-1]
    has = "가" <= c <= "힣" and (ord(c) - 0xAC00) % 28 != 0
    return pair[0] if has else pair[1]


def by_name(items: list[dict]) -> dict:
    """이름별 g 합. 같은 이름이 두 번 나오는 레시피(예: 밥용·양념용 올리브유)를 한 재료로 센다."""
    g = {}
    for i in items:
        g[i["name"]] = g.get(i["name"], 0) + i["grams"]
    return g


def checks(v0: dict, v1: dict, items0: list[dict], items1: list[dict], taste: str, goal: float) -> dict:
    ch = change(v0, v1)
    others = [t for t in TASTES if t != taste and v0[t] >= BASE_MIN[t]]
    # 원래 기준 미만이던 맛은 변화율로 잴 수 없다. 대신 기준 이상으로 새로 생기면 실패로 본다(예: 신맛 없는 요리에 식초 74 g).
    new = [t for t in TASTES if t != taste and v0[t] < BASE_MIN[t] <= v1[t]]
    g0, g1 = by_name(items0), by_name(items1)
    names = set(g0) | set(g1)
    changed = [n for n in names if is_changed(g0.get(n, 0), g1.get(n, 0))]
    shape = sum(abs(g1.get(n, 0) - g0.get(n, 0)) for n in names) / max(1e-9, sum(g0.values()))
    mass = abs(sum(g1.values()) - sum(g0.values())) / max(1e-9, sum(g0.values()))
    r = {"d_req": ch[taste], "err": abs(ch[taste] - goal) if np.isfinite(ch[taste]) else float("nan"),
         "dir_ok": bool(np.isfinite(ch[taste]) and np.sign(ch[taste]) == np.sign(goal) and abs(ch[taste]) >= 0.02),
         "other_max": max([abs(ch[o]) for o in others if np.isfinite(ch[o])], default=0.0),
         "other_mean": float(np.mean([abs(ch[o]) for o in others if np.isfinite(ch[o])])) if others else 0.0,
         "n_changed": len(changed), "shape": shape, "mass": mass, "n_new": len(new)}
    r["pass"] = bool(r["dir_ok"] and r["err"] <= 0.05 and r["other_max"] <= 0.05 and r["n_new"] == 0
                     and r["n_changed"] <= 3 and r["mass"] <= 0.10)
    return r


# 양 조절기 설정(12/8 추가). 값은 임시로 정했다. 요리로 자연스러운지는 사람 평가로 확인해야 한다.
NEW_MARGIN, NEW_WEIGHT = 0.9, 500.0  # 원래 거의 없던 맛이 기준의 90%를 넘으면 목표 함수에 큰 벌점을 준다
MAIN_RANGE = (0.7, 1.3)              # only로 받은 재료 중 양념이 아닌 것(주재료)은 이 배율 안에서만 움직인다


def step(g: float) -> float:
    """rnd의 한 칸."""
    return 0.1 if g < 5 else 0.5


def solve(items: list[dict], taste: str, goal: float, add: str | None = "v1",
          only: set[str] | None = None) -> tuple[list[dict], dict] | None:
    """add: 더할 수 있는 재료. "v1"(기본)은 올리는 요청에만 그 맛의 더하기 재료(학습 데이터를 만든 규칙). src/d2_eval은 다른 재료도 시험한다.
    only: 주면 이 이름의 재료만 양을 바꾼다. src/hybrid_eval에서 LLM이 고른 재료로 제한할 때 쓴다.
          양념(is_lever)은 0–2.5배, 양념이 아닌 재료는 MAIN_RANGE 안에서만 움직인다.
    12/8에 세 가지를 고쳤다. 저장된 학습·평가 정답(f2_train, f2_test의 d_items)은 고치기 전 것이다.
      1) 원래 거의 없던 맛이 새로 생기지 않게 벌점을 둔다(검사에서 떨어지는 답을 내지 않게).
      2) 바꾼 재료만 반올림한다(안 바꾼 재료는 원래 양 그대로. 전에는 0.05 g 미만 재료가 반올림으로 사라졌다).
      3) 반올림한 답이 검사에서 떨어지면 반올림 한 칸 위·아래를 시험한다(전에는 소금 0.04 g이 0 g이 되어 '변화 없음'이 됐다)."""
    v0 = vector(items)
    levers = [k for k, i in enumerate(items) if (i["name"] in only if only is not None else is_lever(i["name"]))]
    if add == "v1":
        add = ADDITIVES[taste] if goal > 0 else None
    if not levers and add is None:
        return None
    tot = v0["mass"]
    others = [t for t in TASTES if t != taste and v0[t] >= BASE_MIN[t]]
    absent = [t for t in TASTES if t != taste and v0[t] < BASE_MIN[t]]

    def build(x):
        out = [dict(i) for i in items]
        for j, k in enumerate(levers):
            out[k]["grams"] = items[k]["grams"] * x[j]
        if add is not None:
            a = x[-1]
            hit = [o for o in out if o["name"] == add]
            if hit:
                hit[0]["grams"] += a
            elif a > 1e-6:
                out.append({"name": add, "grams": a})
        return out

    def obj(x):
        v1 = vector(build(x))
        ch = change(v0, v1)
        j = 50 * (ch[taste] - goal) ** 2 + sum(10 * ch[o] ** 2 for o in others if np.isfinite(ch[o]))
        for a in absent:  # 원래 거의 없던 맛이 기준 가까이 올라오면 벌점
            over = (v1[a] - max(v0[a], NEW_MARGIN * BASE_MIN[a])) / BASE_MIN[a]
            if over > 0:
                j += NEW_WEIGHT * over ** 2
        j += 0.05 * sum(np.sqrt((x[i] - 1) ** 2 + 1e-4) for i in range(len(levers)))  # 바꾸는 재료 수를 줄이는 쪽으로
        moved = sum(items[k]["grams"] * np.sqrt((x[i] - 1) ** 2 + 1e-6) for i, k in enumerate(levers))
        if add is not None:
            moved += x[-1]
        j += 1.0 * moved / tot  # 바뀐 g 합이 작은 쪽(진한 양념·더하기 재료)을 고른다
        if add is not None:
            j += 0.5 * (x[-1] / tot) + 0.05 * np.sqrt(x[-1] ** 2 + 1e-4) / tot
        return j

    lev_bounds = [(0.0, 2.5) if is_lever(items[k]["name"]) else MAIN_RANGE for k in levers]
    bounds = lev_bounds + ([(0.0, 0.1 * tot)] if add is not None else [])
    starts = [[1.0] * len(levers) + ([0.0] if add is not None else [])]
    if add is not None:  # 더하기 재료는 아주 적은 양부터 여러 출발점(표고의 GMP처럼 상승 효과가 큰 경우)
        starts += [[1.0] * len(levers) + [f * tot] for f in (0.0005, 0.002, 0.01)]
    starts.append([1.0 + goal] * len(levers) + ([0.0] if add is not None else []))
    best = min((minimize(obj, x0, bounds=bounds, method="L-BFGS-B") for x0 in starts), key=lambda r: r.fun)
    x = np.array(best.x)
    x[: len(levers)] = np.where(np.abs(x[: len(levers)] - 1) < 0.03, 1.0, x[: len(levers)])  # 아주 작은 변화는 안 바꾼 것으로

    def assemble(lev: dict, addg: float) -> list[dict]:
        """바꾼 재료의 양(재료 번호 → g)과 더한 양으로 답을 만든다. 안 바꾼 재료는 원래 양 그대로 둔다."""
        out = [dict(i) for i in items]
        for k, g in lev.items():
            out[k]["grams"] = g
        if add is not None and addg > 0:
            hit = [o for o in out if o["name"] == add]
            if hit:
                hit[0]["grams"] = rnd(hit[0]["grams"] + addg)
            else:
                out.append({"name": add, "grams": addg})
        return [o for o in out if o["grams"] > 0]

    span = {k: (lev_bounds[j][0] * items[k]["grams"], lev_bounds[j][1] * items[k]["grams"]) for j, k in enumerate(levers)}
    inside = lambda k, g: span[k][0] - 1e-9 <= g <= span[k][1] + 1e-9  # noqa: E731
    lev = {}
    for j, k in enumerate(levers):
        if x[j] != 1.0:
            g = rnd(items[k]["grams"] * x[j])
            if inside(k, g):  # 반올림으로 범위를 벗어나면 안 바꾼 것으로
                lev[k] = g
    addg = rnd(float(x[-1])) if add is not None else 0.0
    out = assemble(lev, addg)
    r = checks(v0, vector(out), items, out, taste, goal)
    if not r["pass"] and 0 < len(lev) + (add is not None) <= 4:
        # 반올림 때문에 떨어졌을 수 있다. 한 칸 위·아래를 시험해 검사를 통과하는 답 중 변화가 가장 작은 것을 쓴다.
        opts = [(k, sorted({v for v in (round(g + d * step(g), 1) for d in (-1, 0, 1)) if inside(k, v)})) for k, g in lev.items()]
        if add is not None:
            opts.append((None, sorted({v for v in (round(addg + d * step(addg), 1) for d in (-1, 0, 1)) if 0 <= v <= 0.1 * tot})))
        for combo in itertools.product(*[o for _, o in opts]):
            pick = {k: g for (k, _), g in zip(opts, combo) if k is not None}
            cand = assemble(pick, next((g for (k, _), g in zip(opts, combo) if k is None), 0.0))
            rc = checks(v0, vector(cand), items, cand, taste, goal)
            if rc["pass"] and (not r["pass"] or rc["shape"] < r["shape"]):
                out, r = cand, rc
    return out, r


def fmt_items(items: list[dict]) -> str:
    return ", ".join(f"{i['name']} {i['grams']:g}g" for i in items)


def summary(items0: list[dict], items1: list[dict], taste: str, goal: float) -> str:
    g0 = {i["name"]: i["grams"] for i in items0}
    parts = []
    for i in items1:
        a, b = g0.get(i["name"]), i["grams"]
        if a is None:
            parts.append(f"{i['name']}{josa(i['name'])} {b:g}g 더하고")
        elif is_changed(a, b):
            parts.append(f"{i['name']}{josa(i['name'])} {a:g}g에서 {b:g}g으로 {'늘리고' if b > a else '줄이고'}")
    for n, a in g0.items():
        if n not in {i["name"] for i in items1}:
            parts.append(f"{n}{josa(n)} 빼고")
    word = "올렸어요" if goal > 0 else "낮췄어요"
    return (" ".join(parts) + f" {KO[taste]}{josa(KO[taste])} 약 {abs(goal) * 100:.0f}% {word}.").strip()


def user_text(title: str, items: list[dict], request: str) -> str:
    return (f"레시피: {title}\n재료: {fmt_items(items)}\n요청: {request}\n"
            '바뀐 레시피의 재료 전체를 JSON으로 답하세요. 형식: {"ingredients": [{"name": "재료", "grams": 숫자}], "summary": "한 줄 설명"}')


def main() -> None:
    rows = json.load(open(RAW / "cookrcp01/cookrcp01.json"))["rows"]
    rng = random.Random(0)
    recipes = []
    for r in rows:
        items = parse_parts(r.get("RCP_PARTS_DTLS", ""))
        if len(items) < 2:
            continue
        v = vector(items)
        if v["unknown_share"] <= 0.10:
            recipes.append({"id": r.get("RCP_SEQ"), "title": r.get("RCP_NM"), "items": items, "v": v})
    rng.shuffle(recipes)
    n = len(recipes)
    split = {"train": recipes[: int(0.7 * n)], "val": recipes[int(0.7 * n): int(0.85 * n)], "test": recipes[int(0.85 * n):]}
    stats = {"eligible_recipes": n}
    for name, recs in split.items():
        per = 6 if name == "train" else 3
        out, tried, passed = [], 0, 0
        for rc in recs:
            reqs = [(t, d, s) for (t, d, s) in PHRASES if rc["v"][t] >= BASE_MIN[t]]
            rng.shuffle(reqs)
            for t, d, s in reqs[:per]:
                tried += 1
                res = solve(rc["items"], t, d * s)
                ok = res is not None and res[1]["pass"]
                passed += ok
                phrase = rng.choice(PHRASES[(t, d, s)])
                case = {"recipe_id": rc["id"], "title": rc["title"], "items": rc["items"], "taste": t, "goal": d * s,
                        "request": phrase, "user": user_text(rc["title"], rc["items"], phrase)}
                if res is not None:
                    case["d_items"], case["d_check"] = res
                if name == "test":
                    out.append(case)  # 평가 사례는 D가 실패해도 남긴다(D의 실패도 결과)
                elif ok:
                    case["answer"] = json.dumps({"ingredients": [{"name": i["name"], "grams": i["grams"]} for i in res[0]],
                                                 "summary": summary(rc["items"], res[0], t, d * s)}, ensure_ascii=False)
                    out.append(case)
        with open(PROC / f"f2_{name}.jsonl", "w") as f:
            for c in out:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        stats[name] = {"recipes": len(recs), "requests_tried": tried, "d_pass": passed, "saved": len(out)}
        print(name, stats[name])
    (PROC / "f2_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
