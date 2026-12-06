"""Recipe1MSubs 공식 분할로 파인튜닝·평가 데이터를 만든다(Fatemi 외 2023과 같은 분할).

출력(data/processed/, 로컬 전용)
  subs_train.jsonl     학습 49,044개: 재료 목록, 바꿀 재료, 정답 대체 재료 1개
  subs_val1000.jsonl   검증 표본 1,000개(시드 0): 학습 중 확인용. 평가 세트는 보지 않는다
  subs_testfull.jsonl  평가 세트 전체 10,747개: 같은 레시피·같은 재료의 정답을 모두 모은 목록(GISMo 평가와 같음)
pickle은 subs_data.py의 제한 언피클러로 연다.
실행: .venv/bin/python src/subs_sft_data.py
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from subs_data import RAW, safe_load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed"


def first_names(s: dict) -> list[str]:
    return [g[0] if isinstance(g, (list, tuple)) else g for g in s["ingredients"]]


def with_targets(rows: list, w2i: dict, keep: list[int]) -> list[dict]:
    valid = defaultdict(set)
    for s in rows:
        valid[(s["id"], s["subs"][0])].add(s["subs"][1])
    out = []
    for i in keep:
        s = rows[i]
        src = s["subs"][0]
        tg = sorted(valid[(s["id"], src)])
        out.append({"row": i, "id": s["id"], "ingredients": first_names(s), "source": src, "targets": tg,
                    "source_idx": w2i.get(src), "target_idx": sorted({w2i[t] for t in tg if t in w2i})})
    return out


def main() -> None:
    vocab = safe_load(RAW / "vocab_ingrs.pkl").word2idx
    train = safe_load(RAW / "train_comments_subs.pkl")
    val = safe_load(RAW / "val_comments_subs.pkl")
    test = safe_load(RAW / "test_comments_subs.pkl")
    print(f"train {len(train)}, val {len(val)}, test {len(test)}")
    with open(OUT / "subs_train.jsonl", "w") as f:
        for i, s in enumerate(train):
            f.write(json.dumps({"row": i, "id": s["id"], "ingredients": first_names(s), "source": s["subs"][0],
                                "target": s["subs"][1]}, ensure_ascii=False) + "\n")
    vkeep = random.Random(0).sample(range(len(val)), 1000)
    for name, rows in [("subs_val1000.jsonl", with_targets(val, vocab, vkeep)),
                       ("subs_testfull.jsonl", with_targets(test, vocab, list(range(len(test)))))]:
        with open(OUT / name, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("saved", name, len(rows))
    test_ids, train_ids = {s["id"] for s in test}, {s["id"] for s in train}
    print("recipes shared by train and test:", len(test_ids & train_ids))


if __name__ == "__main__":
    main()
