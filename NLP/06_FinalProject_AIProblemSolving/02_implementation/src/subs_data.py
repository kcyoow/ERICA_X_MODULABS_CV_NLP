"""Recipe1MSubs(Fatemi 외 2023) 평가 세트를 안전하게 읽어 LLM 평가용 표본을 만든다.

pickle은 실행 위험이 있어 제한 언피클러로 연다. 평가 파일은 기본 자료형만 허용하고, 어휘 파일은
GISMo의 Vocabulary 클래스 하나만 빈 껍데기 클래스로 바꿔 읽는다. 그 밖의 클래스가 나오면 멈춘다.
출력(data/processed/, 로컬 전용):
  subs_test{N}.jsonl  표본: id, ingredients(재료 이름), source(바꿀 재료), targets(정답 재료들), 어휘 번호
  subs_vocab.json     어휘: 이름 → 번호 (LLM 답을 어휘에 잇는 데 쓴다)
실행: .venv/bin/python src/subs_data.py 1000
"""
from __future__ import annotations

import json
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/recipe1msubs"
OUT = ROOT / "data/processed"


class _Vocab:  # GISMo Vocabulary 대신 쓰는 빈 껍데기(상태만 담는다)
    def __setstate__(self, state):
        self.__dict__.update(state)


class SafeUnpickler(pickle.Unpickler):
    ALLOWED = {("inv_cooking.datasets.vocabulary", "Vocabulary"): _Vocab}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return self.ALLOWED[(module, name)]
        raise pickle.UnpicklingError(f"blocked global: {module}.{name}")


def safe_load(path: Path):
    with open(path, "rb") as f:
        return SafeUnpickler(f).load()


def main(n: int) -> None:
    test = safe_load(RAW / "test_comments_subs.pkl")
    vocab = safe_load(RAW / "vocab_ingrs.pkl")
    w2i = vocab.word2idx
    print(f"test samples {len(test)}, vocab words {len(w2i)}, ingredient ids {len(set(w2i.values()))}")
    print("first sample:", {k: (v if k != 'ingredients' else v[:3]) for k, v in test[0].items()})

    # 같은 레시피의 같은 재료에 정답이 여러 개면 모두 정답으로 본다(GISMo 평가와 같음)
    valid = defaultdict(set)
    for s in test:
        src, tgt = s["subs"]
        valid[(s["id"], src)].add(tgt)
    rng = random.Random(0)
    pick = rng.sample(range(len(test)), n)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"subs_test{n}.jsonl", "w") as f:
        for i in pick:
            s = test[i]
            src, _ = s["subs"]
            ingrs = [g[0] if isinstance(g, (list, tuple)) else g for g in s["ingredients"]]
            targets = sorted(valid[(s["id"], src)])
            f.write(json.dumps({"row": i, "id": s["id"], "ingredients": ingrs, "source": src, "targets": targets,
                                "source_idx": w2i.get(src), "target_idx": sorted({w2i[t] for t in targets if t in w2i})},
                               ensure_ascii=False) + "\n")
    (OUT / "subs_vocab.json").write_text(json.dumps(w2i, ensure_ascii=False))
    multi = sum(len(valid[(test[i]["id"], test[i]["subs"][0])]) > 1 for i in pick)
    print(f"saved {n} samples (with >1 valid target: {multi}); vocab saved")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
