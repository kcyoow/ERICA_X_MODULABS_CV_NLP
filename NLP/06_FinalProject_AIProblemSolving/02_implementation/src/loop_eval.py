"""계산기를 도구처럼 쓴 4B(③ 레시피 바꾸기) 채점. colab/llm_f2_loop.py 결과를 기존 조건과 짝지어 비교한다.

조건 이름의 글자: T 계산기 정보, S 재료별 영향 표, R 비슷한 학습 사례 3개. 'k번 고침' = 계산기 검사를 통과하지 못한 사례만
고칠 점을 받아 k번 다시 답한 뒤(통과한 사례는 그 답 유지). 주 비교 조건은 결과를 보기 전에 정했다: TRS의 마지막 고침(없으면 TS).
입력: results/loop/raw/f2_q35_4b_{T|TS|TR|TRS}_r{k}_answer.jsonl (Colab T4에서 함께 돌림)
      비교용: results/rag/raw/f2_q35_4b_{T,TR}_answer.jsonl(이전 A100), f2_claude_opus55_T_answer.jsonl, results/f2/raw/f2_q35_4b_ft.jsonl, D(f2_test의 d_items)
출력: results/loop/summary.md
실행: .venv/bin/python src/loop_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kr_eval import parse, score  # noqa: E402
from rag_eval import dpct, pct  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/loop/raw"
OUT = ROOT / "results/loop"
CONDS = ["T", "TS", "TR", "TRS", "TSB", "TO", "TH", "TRH"]
COLS = ["format_ok", "dir_ok", "pass", "err", "other_max", "other_mean", "n_changed", "mass", "n_new"]
NAME = {"T": "계산기 정보", "TS": "+ 영향 표", "TR": "+ 사례 3개", "TRS": "+ 사례 3개 + 영향 표", "TSB": "+ 영향 표, 고칠 점 없이 '다시'만", "TO": "+ 계산기 후보, 결과 보고 추가",
        "TH": "LLM이 재료 고르고 계산기가 양, 결과 보고 추가", "TRH": "+ 사례 3개, LLM이 재료 고르고 계산기가 양, 결과 보고 추가"}


def label(cond: str, r: int) -> str:
    return f"4B {cond}({NAME[cond]}) {r}번 고침"


def reasons(d: pd.DataFrame) -> str:
    f = d[~d["pass"].astype(bool)]
    ok = f["format_ok"].astype(bool)
    g = f[ok]
    return (f"{len(f)} | {(~ok).sum()} | {(~g['dir_ok'].astype(bool)).sum()} | {(g['dir_ok'].astype(bool) & (g['err'] > 0.05)).sum()} | "
            f"{(g['other_max'] > 0.05).sum()} | {(g['n_new'] > 0).sum()} | {(g['n_changed'] > 3).sum()} | {(g['mass'] > 0.10).sum()}")


def main() -> None:
    cases = [json.loads(l) for l in open(ROOT / "data/processed/f2_test.jsonl")]
    files, rounds = {}, {}
    for cond in CONDS:
        for r in range(0, 10):
            p = RAW / f"f2_q35_4b_{cond}_r{r}_answer.jsonl"
            if p.exists():
                files[label(cond, r)] = p
                rounds[cond] = r
    files.update({"4B T(이전 A100)": ROOT / "results/rag/raw/f2_q35_4b_T_answer.jsonl",
                  "4B TR(이전 A100)": ROOT / "results/rag/raw/f2_q35_4b_TR_answer.jsonl",
                  "C 4B 파인튜닝": ROOT / "results/f2/raw/f2_q35_4b_ft.jsonl",
                  "Claude Opus 5.5 T": ROOT / "results/rag/raw/f2_claude_opus55_T_answer.jsonl"})
    res = {}
    for k, p in files.items():
        if p.exists():
            texts = {json.loads(l)["case"]: json.loads(l)["text"] for l in open(p)}
            res[k] = pd.DataFrame([score(c, parse(texts.get(i, ""))) for i, c in enumerate(cases)]).reindex(columns=COLS)
    res["D 양 조절기"] = pd.DataFrame([score(c, c.get("d_items")) for c in cases]).reindex(columns=COLS)
    d2 = ROOT / "data/processed/f2_test_d2.jsonl"  # src/d2_eval.py
    if d2.exists():
        res["D2 양 조절기(보정 재료)"] = pd.DataFrame([score(c, json.loads(l)["d2_items"]) for c, l in zip(cases, open(d2))]).reindex(columns=COLS)
        for cond in ["TRH", "TH"]:  # 앱에서 쓸 형태: 계산기 검사를 통과하지 못하면 D2 답을 쓴다
            k = label(cond, rounds[cond]) if cond in rounds else None
            if k in res:
                ok = res[k]["pass"].astype(bool)
                fb = res["D2 양 조절기(보정 재료)"].copy()
                fb.loc[ok, :] = res[k].loc[ok, :]
                res[f"{k} + D2 대체"] = fb

    lines = ["# ③ 4B가 계산기를 도구처럼 쓰기 (파인튜닝 없음, Colab T4)\n",
             "조건 글자: T = 계산기 정보(지금 값·목표·기여 재료), S = 재료별 영향 표(양념 재료를 10% 바꾸면 각 맛이 몇 % 바뀌나), "
             "R = 비슷한 학습 사례 3개, B = 고칠 점 없이 '통과 못 함, 다시'만, O = 계산기 후보 표, "
             "H = LLM은 바꿀 재료만 고르고 계산기 양 조절기가 양을 정함(통과 못 하면 계산기가 그 재료로 해 본 결과를 보고 재료를 다시 고름). 'k번 고침' = 계산기 검사를 통과하지 못한 사례만 고칠 점(요청 맛·다른 맛·바뀐 재료 수·총량)을 받아 "
             "k번 다시 답한 결과(통과한 사례는 그 답 유지). 채점은 src/kr_eval과 같다.",
             "주의: 고칠 점을 주는 계산기와 채점 계산기가 같다(시스템 설계상 의도지만 순환이 있다). 249개 평가 사례, 짝지은 부트스트랩 95% 구간.",
             "12/8 오전 채점기 수정 뒤 다시 채점한 값이다: 원래 거의 없던 맛이 새로 생기면 실패로 보고, 같은 이름 재료는 합쳐서 센다. "
             "고치기 답(r1 이후)은 수정 전 검사기로 받은 것이라, 수정한 검사기로 고치기를 다시 돌리면 달라질 수 있다. "
             "파인튜닝 모델과 Claude는 고치기 없이 한 번 답한 것이므로 고친 조건과 같은 구조의 비교가 아니다. "
             "TH·TRH 답의 양은 12/8에 고치기 전 양 조절기(Colab)가 정한 것이고, D2와 'D2 대체'는 고친 양 조절기로 다시 풀었다(D 행은 저장해 둔 고치기 전 답).\n",
             "| 조건 | 방향 맞힘 | 크기 오차 중앙값 | 다른 맛 변화 평균 | 바뀐 재료 중앙값 | 모든 검사 통과 | 형식 실패 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k, d in res.items():
        ok = d["format_ok"].astype(bool)
        lines.append(f"| {k} | {pct(d['dir_ok'].astype(bool).values)} | {100 * d.loc[ok, 'err'].median():.1f}%p | "
                     f"{100 * d.loc[ok, 'other_mean'].mean():.1f}% | {d.loc[ok, 'n_changed'].median():.0f} | {pct(d['pass'].astype(bool).values)} | "
                     f"{100 * (~ok).mean():.0f}% |")

    def last(cond: str) -> str | None:
        return label(cond, rounds[cond]) if cond in rounds else None

    def first(cond: str) -> str | None:
        return label(cond, 0) if cond in rounds else None

    main_k = last("TRS") or last("TS")
    trl = last("TR") if rounds.get("TR", 0) > 0 else None  # TR 고치기(시간이 없어 끝나지 않으면 비교에서 뺀다)
    kr = rounds.get("TR", 0)
    pairs = [(first("TS"), first("T"), "영향 표 효과(고치기 전)"),
             (last("T"), first("T"), "고치기 효과(영향 표 없음)"),
             (last("TS"), first("TS"), "고치기 효과(영향 표 있음)"),
             (last("TS"), last("T"), "영향 표 효과(고친 뒤)"),
             (first("TRS"), first("TR"), "영향 표 효과(사례 있음, 고치기 전)"),
             (first("TRS"), first("TS"), "사례 효과(영향 표 있음, 고치기 전)"),
             (label("TRS", 2), first("TRS"), "고치기 2번 효과(사례 + 영향 표)"),
             (last("TRS"), label("TRS", 2), "3번째 이후 고치기 효과"),
             (label("TRS", 2), label("TS", 2), "사례 효과(영향 표 + 2번 고침)"),
             (last("TSB"), first("TSB"), "'다시'만 준 효과(영향 표 있음)"),
             (last("TS"), last("TSB"), "고칠 점 내용의 효과(같은 횟수)"),
             (first("TO"), first("T"), "계산기 후보 효과(고치기 전)"),
             (last("TO"), first("TO"), "고치기 효과(계산기 후보)"),
             (last("TO"), "C 4B 파인튜닝", "후보 조건 − 파인튜닝"),
             (last("TO"), "Claude Opus 5.5 T", "후보 조건 − Claude"),
             ("D2 양 조절기(보정 재료)", last("TO"), "D2 − 후보 조건"),
             (label("TRS", 2), label("T", 2), "사례 + 영향 표 − 계산기 정보만(2번 고친 뒤)"),
             (trl, first("TR"), "고치기 효과(사례, 영향 표 없음, 결과 보고 추가)"),
             (label("TRS", kr) if trl else None, trl, "영향 표 효과(사례, 같은 횟수 고친 뒤)"),
             (trl, "C 4B 파인튜닝", "사례 + 고치기 − 파인튜닝"),
             (trl, "Claude Opus 5.5 T", "사례 + 고치기 − Claude"),
             (first("TRH"), first("TR"), "계산기가 양 − LLM이 양(같은 첫 답, 사례)"),
             (label("TRH", kr) if trl else None, trl, "계산기가 양 − LLM이 양(사례, 같은 횟수 고친 뒤)"),
             (last("TH"), first("TH"), "고치기 효과(재료 다시 고르기)"),
             (last("TRH"), first("TRH"), "고치기 효과(사례 + 재료 다시 고르기)"),
             (last("TH"), last("T"), "재료 다시 고르기 − LLM이 양 고치기(사례 없음, 같은 횟수)"),
             (last("TRH"), main_k, "H 주 조건 − 주 조건(둘 다 사례, 같은 횟수)"),
             (last("TRH"), "Claude Opus 5.5 T", "H 주 조건 − Claude"),
             ("D2 양 조절기(보정 재료)", last("TRH"), "D2 − H 주 조건"),
             (f"{last('TRH')} + D2 대체", "D2 양 조절기(보정 재료)", "H 주 조건 + D2 대체 − D2"),
             (f"{last('TH')} + D2 대체", "D2 양 조절기(보정 재료)", "TH + D2 대체 − D2"),
             (main_k, "C 4B 파인튜닝", "주 조건 − 파인튜닝"),
             (main_k, "Claude Opus 5.5 T", "주 조건 − Claude"),
             ("D 양 조절기", main_k, "양 조절기 − 주 조건"),
             (first("T"), "4B T(이전 A100)", "같은 조건, 다른 GPU(T4 fp16 − A100 bf16)"),
             (first("TR"), "4B TR(이전 A100)", "같은 조건, 다른 GPU(T4 fp16 − A100 bf16)")]
    lines += [f"\n주 조건(미리 정함): {main_k}. H 주 조건(H 결과 전에 정함): {last('TRH')}\n", "짝지은 차이(%p)\n", "| 비교 | 뜻 | 방향 맞힘 | 모든 검사 통과 |", "|---|---|---:|---:|"]
    for a, b, why in pairs:
        if a in res and b in res and a != b:
            lines.append(f"| {a} − {b} | {why} | {dpct(res[a]['dir_ok'].values, res[b]['dir_ok'].values)} | "
                         f"{dpct(res[a]['pass'].values, res[b]['pass'].values)} |")
    lines += ["\n실패 이유(겹쳐 셈)\n", "| 조건 | 실패 | 형식 | 방향 | 크기 >5%p | 다른 맛 >5% | 없던 맛 생김 | 바뀐 재료 >3 | 총량 >10% |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in dict.fromkeys([first("T"), last("T"), first("TS"), last("TS"), first("TRS"), label("TRS", 2), last("TRS"), last("TSB"), first("TO"), last("TO"), first("TH"), last("TH"), first("TR"), last("TR"), first("TRH"), last("TRH"), "C 4B 파인튜닝", "Claude Opus 5.5 T", "D 양 조절기"]):
        if k in res:
            lines.append(f"| {k} | {reasons(res[k])} |")
    for mk in dict.fromkeys([main_k, trl, last("TRH"), last("TO"), "D2 양 조절기(보정 재료)"]):
        if mk not in res:
            continue
        by = pd.DataFrame({"taste": [c["taste"] for c in cases], "up": [float(c["goal"]) > 0 for c in cases],
                           "pass": res[mk]["pass"].astype(bool)})
        t = by.groupby(["taste", "up"])["pass"].agg(["mean", "size"])
        ko = {"salty": "짠맛", "sweet": "단맛", "umami": "감칠맛", "sour": "신맛"}
        lines.append(f"\n맛·방향별 모든 검사 통과({mk}): " + ", ".join(
            f"{ko[a]} {'올림' if u else '내림'} {100 * r['mean']:.0f}%({int(r['size'])})" for (a, u), r in t.iterrows()))
    text = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
