"""파인튜닝 없이 프롬프트에 정보를 넣은 실험(src/rag_build.py) 채점. 세 벤치마크를 한 번에 잰다.

입력: results/rag/raw/ (Colab A100에서 받은 답: 4B는 bf16, 27B는 4비트) + 기존 결과(파인튜닝 C, 파이프라인 D, 빈도 조회)
  ③ f2_{q35_4b|q38_27b}_{P|T|R|TR}_answer.jsonl   P는 같은 기계에서 다시 돌린 '프롬프트만'
  ① preds_llm_{q35_4b_c|q38_27b_c4}_{zs|fs|rag|ing}.csv
  ② beam_{q35_4b|q38_27b}_{R|RT}.jsonl            4B는 평가 세트 전체, 27B는 표본 1,000개
비교는 모두 같은 사례를 짝지은 부트스트랩 95% 구간이다.
출력: results/rag/summary.md
실행: .venv/bin/python src/rag_eval.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kr_eval import parse as f2_parse, score as f2_score  # noqa: E402
from metrics import spearman  # noqa: E402
from subs_data import RAW as SUBS_RAW, safe_load  # noqa: E402
from subs_eval import lookup  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
RR = ROOT / "results/rag/raw"
OUT = ROOT / "results/rag"
TASTES = ["sweet", "sour", "bitter", "umami", "salty"]
KO = {"sweet": "단맛", "sour": "신맛", "bitter": "쓴맛", "umami": "감칠맛", "salty": "짠맛"}


def boot(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def pct(x: np.ndarray) -> str:
    lo, hi = boot(x.astype(float))
    return f"{100 * x.mean():.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"


def dpct(a: np.ndarray, b: np.ndarray) -> str:
    x = a.astype(float) - b.astype(float)
    lo, hi = boot(x)
    return f"{100 * x.mean():+.0f} [{100 * lo:+.0f}, {100 * hi:+.0f}]"


# ---------------------------------------------------------------- ③ 레시피 바꾸기
def f2_section() -> list[str]:
    cases = [json.loads(l) for l in open(PROC / "f2_test.jsonl")]
    files = {f"{m} {v}": RR / f"f2_{tag}_{v}_answer.jsonl" for m, tag in [("4B", "q35_4b"), ("27B", "q38_27b")] for v in ["P", "T", "R", "TR"]}
    files.update({f"Claude Opus 5.5 {v}": RR / f"f2_claude_opus55_{v}_answer.jsonl" for v in ["P", "T"]})  # API, effort low, 배치
    files["4B P (Modal, 12/7)"] = ROOT / "results/f2/raw/f2_q35_4b_base.jsonl"
    files["C 4B 파인튜닝"] = ROOT / "results/f2/raw/f2_q35_4b_ft.jsonl"
    res = {}
    for k, p in files.items():
        if p.exists():
            texts = {json.loads(l)["case"]: json.loads(l)["text"] for l in open(p)}
            res[k] = pd.DataFrame([f2_score(c, f2_parse(texts.get(i, ""))) for i, c in enumerate(cases)])
    res["D 양 조절기"] = pd.DataFrame([f2_score(c, c.get("d_items")) for c in cases])  # D가 못 푼 사례는 실패로 센다(kr_eval과 같음)
    lines = [f"## ③ 레시피 바꾸기 (평가 사례 {len(cases)}개, 한식 계산기 채점)\n",
             "P = 프롬프트만, T = 계산기 정보(요청한 맛의 지금 값과 목표, 기여 재료 비율, 다른 맛 값), "
             "R = 비슷한 학습 사례 3개와 정답(파이프라인 D), TR = 둘 다. 파인튜닝은 없다.\n",
             "| 조건 | 방향 맞힘 | 크기 오차 중앙값 | 다른 맛 변화 평균 | 모든 검사 통과 | 형식 실패 |", "|---|---:|---:|---:|---:|---:|"]
    for k, d in res.items():
        ok = d["format_ok"].astype(bool)
        lines.append(f"| {k} | {pct(d['dir_ok'].astype(bool).values)} | {100 * d.loc[ok, 'err'].median():.1f}%p | "
                     f"{100 * d.loc[ok, 'other_mean'].mean():.1f}% | {pct(d['pass'].astype(bool).values)} | {100 * (~ok).mean():.0f}% |")
    lines += ["\n짝지은 차이(%p, 방향 맞힘 / 모든 검사 통과)\n", "| 비교 | 방향 맞힘 | 모든 검사 통과 |", "|---|---:|---:|"]
    pairs = [(f"{m} {v}", f"{m} P") for m in ["4B", "27B"] for v in ["T", "R", "TR"]]
    pairs += [("4B T", "C 4B 파인튜닝"), ("4B TR", "C 4B 파인튜닝"), ("27B TR", "C 4B 파인튜닝"), ("27B TR", "4B TR"),
              ("D 양 조절기", "4B TR"), ("4B P", "4B P (Modal, 12/7)"),
              ("Claude Opus 5.5 T", "Claude Opus 5.5 P"), ("Claude Opus 5.5 P", "4B P"), ("Claude Opus 5.5 T", "4B T"),
              ("Claude Opus 5.5 T", "C 4B 파인튜닝"), ("D 양 조절기", "Claude Opus 5.5 T")]
    for a, b in pairs:
        if a in res and b in res:
            lines.append(f"| {a} − {b} | {dpct(res[a]['dir_ok'].values, res[b]['dir_ok'].values)} | "
                         f"{dpct(res[a]['pass'].values, res[b]['pass'].values)} |")
    return lines


# ---------------------------------------------------------------- ① 오미 점수
def e1_section() -> list[str]:
    foods = pd.read_csv(PROC / "foods.csv").set_index("code")
    import re
    parts = [pd.read_csv(p) for p in sorted(RR.glob("preds_llm_*.csv"))
             if not re.search(r"_f\d+$", p.stem)]  # 접기별 중간 파일(같은 내용이 합친 파일에도 있다)은 뺀다
    ft = ROOT / "results/e1/preds_llm_q35_4b_ft.csv"
    if parts and ft.exists():
        parts.append(pd.read_csv(ft))
    if not parts:
        return ["## ① 오미 점수\n", "결과 파일이 아직 없다."]
    preds = pd.concat(parts, ignore_index=True)
    label = {"V4_q35_4b_c_zs": "4B 프롬프트", "V4_q35_4b_c_fs": "4B 예시 10개(무작위+기준점)", "V4_q35_4b_c_rag": "4B 비슷한 예시 10개",
             "V4_q35_4b_c_ing": "4B 재료 오미 점수 입력", "V5_q35_4b_ft": "C 4B 파인튜닝",
             "V4_q38_27b_c4_zs": "27B 프롬프트", "V4_q38_27b_c4_fs": "27B 예시 10개(무작위+기준점)",
             "V4_q38_27b_c4_rag": "27B 비슷한 예시 10개", "V4_q38_27b_c4_ing": "27B 재료 오미 점수 입력"}

    def matrix(method, split, taste, codes):
        d = preds[(preds["method"] == method) & (preds["split"] == split) & (preds["taste"] == taste)]
        if d.empty:
            return np.empty((0, len(codes)))
        return d.pivot_table(index="fold_model", columns="code", values="pred", aggfunc="first").reindex(columns=codes).values

    def rho(P, g):
        return float(np.nanmean([spearman(p, g) for p in P]))

    lines = ["## ① 오미 점수 (Spearman ρ, 레시피는 접기 모델 평균)\n",
             "비슷한 예시 = 학습 식품 중 글이 가장 비슷한 10개(글자 n-gram TF-IDF). 재료 오미 점수 = 레시피 재료마다 패널 점수와 질량 비율을 입력에 더함. 파인튜닝은 C만.\n"]
    for split, name in [("recipe", "레시피 70개"), ("train", "식품 557개(바깥 접기)")]:
        lines += [f"\n**{name}**\n", "| 방법 | " + " | ".join(KO[t] for t in TASTES) + " |", "|---|" + "---:|" * len(TASTES)]
        for m, lab in label.items():
            cells = []
            for t in TASTES:
                codes = np.array(sorted(set(preds.loc[(preds["split"] == split) & (preds["taste"] == t), "code"])))
                g = foods.loc[codes, t].values
                P = matrix(m, split, t, codes)
                if P.size == 0:
                    cells.append("—")
                    continue
                ok = np.isfinite(g) & np.isfinite(P).all(0)
                cells.append(f"{rho(P[:, ok], g[ok]):.2f}")
            if any(c != "—" for c in cells):
                lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    pairs = [("V4_q35_4b_c_rag", "V4_q35_4b_c_zs"), ("V4_q35_4b_c_rag", "V4_q35_4b_c_fs"), ("V4_q35_4b_c_ing", "V4_q35_4b_c_zs"),
             ("V5_q35_4b_ft", "V4_q35_4b_c_rag"), ("V5_q35_4b_ft", "V4_q35_4b_c_ing"),
             ("V4_q38_27b_c4_rag", "V4_q38_27b_c4_fs"), ("V4_q38_27b_c4_ing", "V4_q38_27b_c4_zs"),
             ("V5_q35_4b_ft", "V4_q38_27b_c4_rag"), ("V5_q35_4b_ft", "V4_q38_27b_c4_ing")]
    rng = np.random.default_rng(0)
    for split, name in [("recipe", "레시피"), ("train", "식품")]:
        lines += [f"\n**짝지은 차이 Δρ [95% 구간] — {name}** (0보다 크면 앞 방법이 낫다)\n",
                  "| 비교 | " + " | ".join(KO[t] for t in TASTES) + " |", "|---|" + "---:|" * len(TASTES)]
        for a, b in pairs:
            cells = []
            for t in TASTES:
                codes = np.array(sorted(set(preds.loc[(preds["split"] == split) & (preds["taste"] == t), "code"])))
                g = foods.loc[codes, t].values
                A, B = matrix(a, split, t, codes), matrix(b, split, t, codes)
                if A.size == 0 or B.size == 0:
                    cells.append("—")
                    continue
                ok = np.isfinite(g) & np.isfinite(A).all(0) & np.isfinite(B).all(0)
                A, B, gg = A[:, ok], B[:, ok], g[ok]
                d = rho(A, gg) - rho(B, gg)
                bs = []
                for _ in range(1000):
                    k = rng.integers(0, len(gg), len(gg))
                    bs.append(rho(A[:, k], gg[k]) - rho(B[:, k], gg[k]))
                cells.append(f"{d:+.2f} [{np.nanpercentile(bs, 2.5):+.2f}, {np.nanpercentile(bs, 97.5):+.2f}]")
            if any(c != "—" for c in cells):
                lines.append(f"| {label[a]} − {label[b]} | " + " | ".join(cells) + " |")
    lines.append("\n레시피 쓴맛은 바닥 효과로 판단에 쓰지 않는다(EXPERIMENTS 2.1절).")
    return lines


# ---------------------------------------------------------------- ② 재료 대체
def subs_section() -> list[str]:
    w2i = json.load(open(PROC / "subs_vocab.json"))
    raw = safe_load(SUBS_RAW / "test_comments_subs.pkl")
    full = [json.loads(l) for l in open(PROC / "subs_testfull.jsonl")]
    rows1000 = {json.loads(l)["row"] for l in open(PROC / "subs_test1000.jsonl")}
    own = {s["row"]: w2i.get(raw[s["row"]]["subs"][1]) for s in full}
    train = [json.loads(l) for l in open(PROC / "subs_train.jsonl")]
    cnt, glob = defaultdict(Counter), Counter()
    for s in train:
        if s["target"] != s["source"]:
            cnt[s["source"]][s["target"]] += 1
            glob[s["target"]] += 1

    def freq(s):
        c = cnt.get(s["source"])
        order = [t for t, _ in c.most_common()] if c else []
        order += [t for t, _ in glob.most_common(30) if t not in order]
        return order[:10]

    def beams(path):
        return {json.loads(l)["row"]: json.loads(l)["cands"] for l in open(path)} if path.exists() else None

    def pos(names, s, strict):
        ids = [lookup(n, w2i) for n in names[:10]]
        tg, y, src = set(s["target_idx"]), own[s["row"]], s["source_idx"]
        if strict:
            return next((k + 1 for k, i in enumerate(ids) if y is not None and i == y and i != src), 99)
        return next((k + 1 for k, i in enumerate(ids) if i is not None and i in tg and i != src), 99)

    S = ROOT / "results/subs/raw"
    # 4B는 표본 1,000개를 먼저 돌리고(…_R1k), 평가 세트 전체는 시간이 남으면 돌린다. 전체가 있으면 전체를 쓴다.
    full4 = (RR / "beam_q35_4b_R.jsonl").exists() and (RR / "beam_q35_4b_RT.jsonl").exists()
    sfx, keep4, title4 = ("", None, "4B (평가 세트 전체 10,747개)") if full4 else ("1k", rows1000, "4B (표본 1,000개)")
    groups = [(title4, keep4, {"프롬프트만": S / "beam_q35_4b.jsonl", "R 대체 통계": RR / f"beam_q35_4b_R{sfx}.jsonl",
                               "RT 대체 통계+오미 점수": RR / f"beam_q35_4b_RT{sfx}.jsonl", "파인튜닝": S / "beam_q35_4b_subsft.jsonl"}),
              ("27B 4비트 (표본 1,000개)", rows1000, {"프롬프트만": S / "beam_q38_27b.jsonl", "R 대체 통계": RR / "beam_q38_27b_R.jsonl",
                                                    "RT 대체 통계+오미 점수": RR / "beam_q38_27b_RT.jsonl", "파인튜닝": S / "beam_q38_27b_subsft.jsonl"})]
    lines = ["## ② 재료 대체 (Recipe1MSubs, 빔 후보 10개)\n",
             "R = 학습 데이터에서 그 재료가 바뀐 대상 상위 10개와 횟수를 입력에 더함, RT = R + 그 재료와 후보들의 오미 점수(C 모델 값). "
             "'학습 빈도 순위'는 모델 없이 R의 목록을 그대로 순서대로 낸 것이다.\n"]
    for title, keep, files in groups:
        sub = [s for s in full if keep is None or s["row"] in keep]
        res = {}
        for k, p in files.items():
            b = beams(p)
            if b is not None:
                res[k] = np.array([[pos(b.get(s["row"], []), s, st) for st in (False, True)] for s in sub])
        res["학습 빈도 순위"] = np.array([[pos([t.replace("_", " ") for t in freq(s)], s, st) for st in (False, True)] for s in sub])
        lines += [f"\n**{title}**\n", "| 조건 | Hit@1 | Hit@10 | 엄격 기준 Hit@1 |", "|---|---:|---:|---:|"]
        for k, P in res.items():
            lines.append(f"| {k} | {pct(P[:, 0] <= 1)} | {100 * (P[:, 0] <= 10).mean():.1f}% | {100 * (P[:, 1] <= 1).mean():.1f}% |")
        pairs = [(a, b) for a, b in [("R 대체 통계", "프롬프트만"), ("RT 대체 통계+오미 점수", "R 대체 통계"), ("R 대체 통계", "학습 빈도 순위"),
                                     ("파인튜닝", "R 대체 통계"), ("파인튜닝", "RT 대체 통계+오미 점수")] if a in res and b in res]
        if pairs:
            lines += ["", "| 비교 (Hit@1, %p) | 넉넉 기준 | 엄격 기준 |", "|---|---:|---:|"]
        for a, b in pairs:
            lines.append(f"| {a} − {b} | {dpct(res[a][:, 0] <= 1, res[b][:, 0] <= 1)} | {dpct(res[a][:, 1] <= 1, res[b][:, 1] <= 1)} |")
    return lines


def main() -> None:
    lines = ["# 파인튜닝 없이 정보 넣기(RAG·지침) 실험\n",
             "모델은 그대로 두고 입력만 바꿨다(src/rag_build.py). 4B는 bf16, 27B는 4비트로 같은 Colab A100에서 돌렸다. "
             "정보는 학습 세트와 계산기에서만 가져왔고 평가 정답은 쓰지 않았다.\n"]
    lines += f2_section() + [""] + e1_section() + [""] + subs_section()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
