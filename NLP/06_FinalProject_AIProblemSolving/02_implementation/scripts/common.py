"""데이터 받기 스크립트가 함께 쓰는 함수."""
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # 02_implementation
RAW = ROOT / "data" / "raw"


def load_key(name):
    """환경변수에서 키를 읽고, 없으면 02_implementation/.env 에서 읽는다. 둘 다 없으면 None."""
    value = os.environ.get(name, "").strip()
    if value:
        return value
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            k, sep, v = line.partition("=")
            if sep and k.strip() == name and v.strip():
                return v.strip()
    return None


def get_json(url, timeout=60):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.load(resp)


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    return path
