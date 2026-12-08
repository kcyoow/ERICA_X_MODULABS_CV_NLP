"""계산기 피드백 실험 준비: GPU 기계용 성분 표(calc_table.json)를 만들고, colab/calc_loop.py가 src/kr_eval과 같은 채점을 내는지 확인한다.

표에 넣는 이름: 재료 연결표(kr_match.json)의 모든 이름 + F2 학습·평가 재료 + 더하기 재료 + 지금까지 모델 답에 나온 이름
확인: 평가 249개에서 파이프라인 D 답, 4B T 답, Claude T 답을 두 채점기로 재서 결과가 같은지 본다.
실행: .venv/bin/python src/loop_check.py  →  colab/calc_table.json (로컬 전용, 성분값이라 git 제외 권장)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "colab"))
import calc_loop  # noqa: E402
from kr_calc import ADDITIVES, comp, match  # noqa: E402
from kr_eval import parse, score  # noqa: E402

PROC = ROOT / "data/processed"
ANSWERS = [ROOT / "results/rag/raw/f2_q35_4b_T_answer.jsonl", ROOT / "results/rag/raw/f2_claude_opus55_T_answer.jsonl",
           ROOT / "results/rag/raw/f2_q35_4b_P_answer.jsonl", ROOT / "results/f2/raw/f2_q35_4b_ft.jsonl"]


def main() -> None:
    names = set(match().keys()) | set(ADDITIVES.values())
    cases = [json.loads(l) for l in open(PROC / "f2_test.jsonl")]
    for f in ["f2_train.jsonl", "f2_test.jsonl"]:
        for l in open(PROC / f):
            c = json.loads(l)
            for key in ("items", "d_items"):
                v = c.get(key)
                if isinstance(v, str):
                    import ast
                    v = ast.literal_eval(v)
                names |= {i["name"] for i in v or []}
    texts = {}
    for p in ANSWERS:
        texts[p.name] = {json.loads(l)["case"]: json.loads(l)["text"] for l in open(p)}
        for t in texts[p.name].values():
            names |= {i["name"] for i in parse(t) or []}
    tab = {n: list(comp(n)) for n in sorted(names) if n}
    out = ROOT / "colab/calc_table.json"
    out.write_text(json.dumps(tab, ensure_ascii=False))
    print(f"calc table: {len(tab)} names → {out} ({out.stat().st_size / 1e3:.0f} kB)")
    calc_loop.table.cache_clear()
    calc_loop.comp.cache_clear()
    worst, n = 0.0, 0
    for label, outs in [("D", [c.get("d_items") for c in cases])] + [
            (k, [parse(v.get(i, "")) for i in range(len(cases))]) for k, v in texts.items()]:
        same = 0
        for c, o in zip(cases, outs):
            a, b = score(c, o), calc_loop.score(c, o)
            n += 1
            ok = a["pass"] == b["pass"] and a["dir_ok"] == b["dir_ok"]
            if a.get("format_ok") and b.get("format_ok"):
                for k in ("err", "other_max", "mass", "shape"):
                    x, y = a[k], b[k]
                    if not (math.isnan(x) and math.isnan(y)):
                        worst = max(worst, abs(x - y))
                ok = ok and a["n_changed"] == b["n_changed"]
            same += ok
        print(f"{label:34s} same pass/direction/changed: {same}/{len(cases)}")
    print(f"largest numeric difference: {worst:.2e} over {n} scored answers")
    print("example block:\n" + calc_loop.sensitivity_block(cases[0]))
    ok, msg = calc_loop.feedback(cases[0], texts["f2_q35_4b_T_answer.jsonl"][0])
    print("example feedback (pass=%s):\n%s" % (ok, msg))


if __name__ == "__main__":
    main()
