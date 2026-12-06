"""한식 재료 이름을 국가표준식품성분 DB 10.4 항목에 잇는다(LLM 두 번: 표준 이름 쓰기 → 후보 중 고르기).

1) 표준 이름: 재료 이름마다 성분표에서 찾기 쉬운 이름 1–3개를 쓰게 한다(예: 홍고추 → 고추, 붉은고추).
2) 후보 모으기: 원래 이름·표준 이름·끝 두 글자가 들어 있는 성분표 항목(없으면 글자 2-gram이 비슷한 항목).
3) 고르기: 후보 목록에서 가장 같은 항목 번호를 고르게 한다(없으면 0).
usage: python kr_match.py --model Qwen/Qwen3.8-27B --names /root/kr_names.json --kfct /root/kfct_names.json --out /tmp/out
출력: {out}/kr_match.json  {이름: {"terms": [...], "cands": [...], "pick": 항목 번호 또는 -1, "raw": "..."}}
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_taste import generate, load, log, render  # noqa: E402

NORM_SYS = "너는 한국 식품 영양 전문가다. 레시피 재료 이름을 국가표준식품성분표에서 찾기 쉬운 표준 이름으로 바꾼다."
PICK_SYS = "너는 한국 식품 영양 전문가다. 레시피 재료와 같은 식품을 국가표준식품성분표 항목에서 고른다."


def norm_prompt(name: str) -> str:
    return (f"재료 이름: {name}\n"
            "이 재료를 국가표준식품성분표에서 찾을 때 쓸 표준 식품 이름을 1–3개 쓰세요. "
            "동의어와 일반 이름을 우선하세요(예: 계란 → 달걀, 녹말가루 → 전분, 홍고추 → 고추). "
            '답은 JSON 배열만 쓰세요. 예: ["달걀"]')


def pick_prompt(name: str, cands: list[str]) -> str:
    lines = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(cands))
    return (f"레시피 재료: {name}\n후보:\n{lines}\n"
            "레시피에 넣는 상태(보통 생것, 가루, 액체 등)로 볼 때 이 재료와 가장 같은 항목의 번호를 고르세요. "
            "알맞은 항목이 없으면 0을 쓰세요. 번호만 답하세요.")


def bigrams(s: str) -> set[str]:
    s = s.replace(" ", "").replace(",", "")
    return {s[i:i + 2] for i in range(len(s) - 1)} or {s}


def candidates(name: str, terms: list[str], kfct: list[str], k: int = 25) -> list[int]:
    flat = [x.replace(" ", "") for x in kfct]
    qs = {t.replace(" ", "") for t in [name, *terms] if len(t.replace(" ", "")) >= 2}
    if len(name) >= 3:
        qs.add(name[-2:])
    hits = {i for i, f in enumerate(flat) for q in qs if q in f}
    if not hits:
        b = bigrams(name)
        scored = sorted(range(len(kfct)), key=lambda i: -len(b & bigrams(kfct[i])) / len(b | bigrams(kfct[i])))
        return scored[:15]

    def key(i):
        base = flat[i].split(",")[0]
        return (0 if base in qs else 1, 0 if "생것" in kfct[i] else 1, len(kfct[i]))
    return sorted(hits, key=key)[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--names", default="/root/kr_names.json")
    ap.add_argument("--kfct", default="/root/kfct_names.json")
    ap.add_argument("--out", default="/tmp/out")
    ap.add_argument("--bs", type=int, default=32)
    args = ap.parse_args()
    names = json.load(open(args.names))
    kfct = json.load(open(args.kfct))
    tok, model = load(args.model)
    msgs = lambda sysm, u: [{"role": "system", "content": sysm}, {"role": "user", "content": u}]
    t1 = generate(tok, model, [render(tok, msgs(NORM_SYS, norm_prompt(n))) for n in names], args.bs, max_new=48)
    terms = []
    for t in t1:
        m = re.search(r"\[.*?\]", t, re.S)
        try:
            terms.append([str(x) for x in json.loads(m.group(0))][:3] if m else [])
        except json.JSONDecodeError:
            terms.append([])
    log("normalized", len(terms), "example:", names[0], terms[0])
    cands = [candidates(n, ts, kfct) for n, ts in zip(names, terms)]
    t2 = generate(tok, model, [render(tok, msgs(PICK_SYS, pick_prompt(n, [kfct[i] for i in c]))) for n, c in zip(names, cands)],
                  args.bs, max_new=8)
    out = {}
    for n, ts, c, t in zip(names, terms, cands, t2):
        m = re.search(r"\d+", t)
        k = int(m.group(0)) if m else 0
        out[n] = {"terms": ts, "cands": c, "pick": c[k - 1] if 1 <= k <= len(c) else -1, "raw": t.strip()[:20]}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "kr_match.json").write_text(json.dumps(out, ensure_ascii=False))
    log("picked", sum(v["pick"] >= 0 for v in out.values()), "of", len(out))


if __name__ == "__main__":
    main()
