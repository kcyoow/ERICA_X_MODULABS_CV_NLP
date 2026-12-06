"""GPU에서 받은 LLM 결과를 results/e1/의 본 파일로 모은다.

- results/e1/modal/{tag}/job*/ 의 preds_llm_{tag}_{mode}_f{k}.csv(접기별)를 합쳐 preds_llm_{tag}_{mode}.csv로 쓴다.
  접기별 파일이 없으면 그 작업의 preds_llm_{tag}_{mode}.csv를 그대로 쓴다.
- 같은 이름의 이전 본 파일(예: Colab T4 결과)은 results/e1/archive/{label}/로 옮긴다.
실행: .venv/bin/python src/merge_gpu_results.py q35_4b t4_fp16
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E1 = ROOT / "results/e1"


def main(tag: str, archive_label: str) -> None:
    src = E1 / "modal" / tag
    parts: dict[str, list[Path]] = {}
    whole: dict[str, Path] = {}
    for p in sorted(src.glob("job*/preds_llm_*.csv")):
        m = re.match(rf"preds_llm_{tag}_(\w+?)(?:_f(\d))?\.csv$", p.name)
        if not m:
            continue
        mode, fold = m.group(1), m.group(2)
        if fold is None:
            whole.setdefault(mode, p)
        else:
            parts.setdefault(mode, []).append(p)
    arch = E1 / "archive" / archive_label
    for mode in sorted(set(parts) | set(whole)):
        dst = E1 / f"preds_llm_{tag}_{mode}.csv"
        if parts.get(mode):
            df = pd.concat([pd.read_csv(p) for p in parts[mode]], ignore_index=True)
            source = f"{len(parts[mode])} fold files"
        else:
            df = pd.read_csv(whole[mode])
            source = whole[mode].parent.name
        for old in E1.glob(f"preds_llm_{tag}_{mode}*.csv"):  # 이전 본 파일과 접기별 파일은 보관
            arch.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old), arch / old.name)
        df.to_csv(dst, index=False)
        print(f"{mode}: {len(df)} rows from {source} -> {dst.name}")
    cal = E1 / f"preds_llmcal_{tag}.csv"
    if cal.exists():  # 눈금 직선은 새 zs로 다시 만들어야 하므로 보관
        arch.mkdir(parents=True, exist_ok=True)
        shutil.move(str(cal), arch / cal.name)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "q35_4b", sys.argv[2] if len(sys.argv) > 2 else "previous")
