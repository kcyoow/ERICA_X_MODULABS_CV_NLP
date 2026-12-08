"""파인튜닝 없이 프롬프트에 정보를 넣는 실험(RAG·지침)의 입력 파일을 만든다. 모델은 그대로 두고 입력만 바꾼다.

세 벤치마크 모두 '프롬프트만(P)'과 같은 질문에 정보를 더한다. 정보는 학습 세트와 계산기에서만 가져온다(평가 정답은 안 씀).
  ③ 레시피 바꾸기(f2_test 249개)
     T  : 한식 계산기 정보 — 요청한 맛의 지금 값(100 g당)과 목표값, 그 맛에 기여하는 재료와 비율, 다른 맛 값
     R  : 비슷한 학습 사례 3개(같은 맛·같은 방향·같은 세기, 재료가 가장 많이 겹치는 레시피)와 그 정답(파이프라인 D)
     TR : 둘 다(예시도 T 형식)
  ① 오미 점수(foods 557 + recipes 70)
     rag: 예시 10개를 무작위 대신 가장 비슷한 학습 식품으로(글자 n-gram TF-IDF 코사인). 접기 k 평가에는 접기 k 밖에서만 찾는다
     ing: 레시피만. 재료마다 패널 오미 점수와 질량 비율을 입력에 더한다(V1 계산의 재료 정보)
  ② 재료 대체(Recipe1MSubs)
     R  : 학습 데이터에서 그 재료가 바뀐 대상 상위 10개와 횟수
     RT : R + 그 재료와 후보들의 오미 점수(C 모델이 매긴 값, results/subs/raw/name_tastes.json)
출력: data/processed/rag/ (로컬 전용)
실행: .venv/bin/python src/rag_build.py
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "colab"))
from kr_calc import KO, comp, vector  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
OUT = PROC / "rag"
TASTES5 = ["sweet", "sour", "bitter", "umami", "salty"]
UNIT = {"salty": ("나트륨", "mg"), "sweet": ("당류", "g"), "umami": ("감칠맛 지수(EUC)", "g"), "sour": ("유기산", "g")}


# ---------- ③ 레시피 바꾸기 ----------
def euc(glu_mg: float, imp_mg: float, gmp_mg: float, mass: float) -> float:
    """kr_calc.vector와 같은 EUC(100 g당). 입력은 레시피 전체의 mg 합."""
    g, i, m = (x / mass * 100 / 1000 for x in (glu_mg, imp_mg, gmp_mg))
    return g + 1218 * g * (i + 2.3 * m)


def taste_amounts(items: list[dict]) -> dict:
    """재료마다 맛 기여량. 짠·단·신맛은 성분의 절대량, 감칠맛은 그 재료를 뺐을 때 EUC가 줄어드는 양(상승 효과 포함)."""
    comps = {it["name"]: comp(it["name"]) for it in items}
    mass = sum(it["grams"] for it in items)
    tot = [sum(it["grams"] * comps[it["name"]][j] / 100 for it in items) for j in (2, 3, 4)]
    full = euc(*tot, mass) if mass > 0 else 0.0
    out = {}
    for it in items:
        na, sugar, glu, imp, gmp, acid, known = comps[it["name"]]
        g = it["grams"] / 100
        loo = euc(tot[0] - glu * g, tot[1] - imp * g, tot[2] - gmp * g, mass) if mass > 0 else 0.0
        out[it["name"]] = {"salty": na * g, "sweet": sugar * g, "umami": max(0.0, full - loo), "sour": acid * g, "known": known}
    return out


def fmt(x: float) -> str:
    return f"{x:.3g}" if abs(x) < 100 else f"{x:.0f}"


def calc_info(case: dict) -> str:
    items, t, goal = case["items"], case["taste"], float(case["goal"])
    v = vector(items)
    amt = taste_amounts(items)
    total = sum(a[t] for a in amt.values())
    name, unit = UNIT[t]
    lines = ["[계산기 정보]",
             f"- 지금 {KO[t]}: 요리 100 g당 {name} {fmt(v[t])}{unit if t != 'umami' else ''} → 요청대로 {goal:+.0%} 바꾸면 목표 {fmt(v[t] * (1 + goal))}"]
    if total > 0:
        shares = sorted(((n, a[t] / total) for n, a in amt.items() if a[t] > 0), key=lambda x: -x[1])[:4]
        lines.append(f"- {KO[t]}에 기여하는 재료(비율): " + ", ".join(f"{n} {s:.0%}" for n, s in shares))
    else:
        lines.append(f"- 이 레시피에는 {KO[t]}을 내는 재료가 거의 없다. 올리려면 허용된 재료를 더해야 한다.")
    others = [k for k in ["salty", "sweet", "umami", "sour"] if k != t]
    lines.append("- 다른 맛(되도록 그대로 둘 것): " + ", ".join(f"{KO[k]} {fmt(v[k])}" for k in others))
    lines.append(f"- 총량 {v['mass']:.0f} g(총량 변화는 10% 이내로)")
    return "\n".join(lines)


def with_info(user: str, info: str) -> str:
    head, sep, tail = user.partition("\n바뀐 레시피의")
    return f"{head}\n{info}{sep}{tail}" if sep else f"{user}\n{info}"


def as_items(x):
    if isinstance(x, list):
        return x
    import ast
    return ast.literal_eval(x)


def build_f2() -> None:
    test = [json.loads(l) for l in open(PROC / "f2_test.jsonl")]
    train = [json.loads(l) for l in open(PROC / "f2_train.jsonl")]
    for c in train:
        c["items"] = as_items(c["items"])
    by_key = defaultdict(list)
    for c in train:
        by_key[(c["taste"], float(c["goal"]))].append(c)

    def neighbors(case: dict, k: int = 3) -> list[dict]:
        names = {i["name"] for i in case["items"]}
        pool = by_key[(case["taste"], float(case["goal"]))]
        scored = sorted(pool, key=lambda c: (-len(names & {i["name"] for i in c["items"]}) / len(names | {i["name"] for i in c["items"]}),
                                             c["recipe_id"]))
        out, seen = [], set()
        for c in scored:  # 같은 레시피는 한 번만
            if c["recipe_id"] in seen or c["recipe_id"] == case["recipe_id"]:
                continue
            seen.add(c["recipe_id"])
            out.append(c)
            if len(out) == k:
                break
        return out[::-1]  # 가장 비슷한 사례를 질문 바로 앞에

    OUT.mkdir(parents=True, exist_ok=True)
    for var in ["T", "R", "TR"]:
        with open(OUT / f"f2_test_{var}.jsonl", "w") as f:
            for c in test:
                d = dict(c)
                if "T" in var:
                    d["user"] = with_info(c["user"], calc_info(c))
                if "R" in var:
                    d["shots"] = [{"user": with_info(s["user"], calc_info(s)) if "T" in var else s["user"], "answer": s["answer"]}
                                  for s in neighbors(c)]
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print("f2:", len(test), "cases × T/R/TR; example T info:\n" + calc_info(test[0]))


# ---------- ① 오미 점수 ----------
def food_text(r) -> str:  # colab/llm_taste.food_text와 같은 글
    lines = [f"Food: {r['name']}", f"Food group: {r['group']}"]
    for key, label in [("serving", "Serving"), ("preparation", "Preparation"), ("ingredients", "Ingredients (by mass)")]:
        v = r.get(key)
        if isinstance(v, str) and v.strip():
            lines.append(f"{label}: {v.strip()}")
    return "\n".join(lines)


def tfidf(texts: list[str], n=(3, 5)) -> np.ndarray:
    docs = []
    for t in texts:
        s = " " + re.sub(r"\s+", " ", t.lower()) + " "
        docs.append(Counter(s[i:i + k] for k in range(n[0], n[1] + 1) for i in range(len(s) - k + 1)))
    vocab = {g: j for j, g in enumerate(sorted({g for d in docs for g in d}))}
    df = Counter(g for d in docs for g in d)
    idf = {g: math.log((1 + len(docs)) / (1 + c)) + 1 for g, c in df.items()}
    X = np.zeros((len(docs), len(vocab)), np.float32)
    for i, d in enumerate(docs):
        for g, c in d.items():
            X[i, vocab[g]] = (1 + math.log(c)) * idf[g]
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def build_e1() -> None:
    foods = pd.read_csv(PROC / "foods.csv")
    X = tfidf([food_text(r) for _, r in foods.iterrows()])
    pos = {int(c): i for i, c in enumerate(foods["code"])}
    tr = foods[foods["split"] == "train"]
    rc = foods[foods["split"] == "recipe"]
    shots = {"food": {}, "recipe": {}}
    for k in range(5):
        pool = tr[(tr["fold"] != k)].dropna(subset=TASTES5)
        P = X[[pos[int(c)] for c in pool["code"]]]
        for split, items in [("food", tr[tr["fold"] == k]), ("recipe", rc)]:
            sims = X[[pos[int(c)] for c in items["code"]]] @ P.T
            shots[split][str(k)] = {str(int(c)): [int(pool["code"].iloc[j]) for j in np.argsort(-s)[:10][::-1]]
                                    for c, s in zip(items["code"], sims)}  # 가장 비슷한 식품이 질문 바로 앞
    ing = pd.read_csv(PROC / "recipe_ingredients.csv")
    extra = {}
    for code, g in ing.groupby("code"):
        val = lambda r, t: "n/a" if pd.isna(getattr(r, "ing_" + t)) else str(int(round(getattr(r, "ing_" + t))))
        parts = [f"{r.ing_name} ({r.mass_fraction:.0%}): " + ", ".join(f"{t} {val(r, t)}" for t in TASTES5)
                 for r in g.sort_values("mass_fraction", ascending=False).itertuples()]
        extra[str(int(code))] = "Panel taste scores of the ingredients (0-100): " + "; ".join(parts)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"shots": shots, "extra": extra}, open(OUT / "e1_rag.json", "w"), ensure_ascii=False)
    k0 = next(iter(shots["food"]["0"]))
    name = dict(zip(foods["code"].astype(int), foods["name"]))
    print("e1: food", name[int(k0)], "→ shots", [name[c] for c in shots["food"]["0"][k0][-3:]], "| recipes with ingredient scores:", len(extra))


# ---------- ② 재료 대체 ----------
def build_subs() -> None:
    train = [json.loads(l) for l in open(PROC / "subs_train.jsonl")]
    cnt = defaultdict(Counter)
    for s in train:
        if s["target"] != s["source"]:
            cnt[s["source"]][s["target"]] += 1
    tastes = json.load(open(ROOT / "results/subs/raw/name_tastes.json"))
    tv = {n: (v["C"] if isinstance(v, dict) else json.loads(v.replace("'", '"'))["C"]) for n, v in tastes.items()}

    def hint(s: dict, with_taste: bool) -> str:
        top = cnt.get(s["source"], Counter()).most_common(10)
        nice = lambda x: x.replace("_", " ")
        if not top:
            return "Substitution data: this ingredient was never replaced in the training recipes."
        out = ["Substitution data from other recipes (how often cooks replaced this ingredient with each): "
               + ", ".join(f"{nice(t)} ({c})" for t, c in top)]
        if with_taste:
            named = [nice(s["source"])] + [nice(t) for t, _ in top]
            got = [f"{n} [{', '.join(str(int(x)) for x in tv[n])}]" for n in named if n in tv]
            if got:
                out.append("Estimated taste scores (sweet, sour, bitter, umami, salty; 0-100): " + "; ".join(got))
        return "\n".join(out)

    for src in ["subs_testfull", "subs_test1000"]:
        rows = [json.loads(l) for l in open(PROC / f"{src}.jsonl")]
        for var, wt in [("R", False), ("RT", True)]:
            with open(OUT / f"{src}_{var}.jsonl", "w") as f:
                for s in rows:
                    f.write(json.dumps(s | {"hint": hint(s, wt)}, ensure_ascii=False) + "\n")
    rows = [json.loads(l) for l in open(PROC / "subs_test1000.jsonl")]
    have = np.mean([s["source"] in cnt for s in rows])
    print(f"subs: hint written; sources seen in training: {have:.1%}; example:\n" + hint(rows[0], True))


if __name__ == "__main__":
    build_f2()
    build_e1()
    build_subs()
