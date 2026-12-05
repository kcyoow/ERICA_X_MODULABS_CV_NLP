"""농림수산식품교육문화정보원 레시피 기본·재료·과정 정보를 받아 data/raw/mafra_recipes/ 에 저장한다.

인증키: 환경변수 MAFRA_API_KEY 또는 02_implementation/.env 의 같은 이름(농림축산식품 공공데이터 포털에서 발급).
키가 없으면 샘플 키로 표마다 5건만 받는다(형식 확인용).
"""
import sys
import time

from common import RAW, get_json, load_key, save_json

URL = "http://211.237.50.150:7080/openapi/{key}/json/{grid}/{start}/{end}"
PAGE = 1000  # 한 번에 최대 1000건
GRIDS = {
    "recipe_basic": "Grid_20150827000000000226_1",
    "recipe_ingredient": "Grid_20150827000000000227_1",
    "recipe_process": "Grid_20150827000000000228_1",
}


def fetch(key, grid, sample):
    rows, start = [], 1
    while True:
        end = 5 if sample else start + PAGE - 1
        body = get_json(URL.format(key=key, grid=grid, start=start, end=end))[grid]
        result = body["result"]
        if result["code"] != "INFO-000":
            sys.exit(f"{grid} API 오류 {result['code']}: {result['message']}")
        total = int(body["totalCnt"])
        rows.extend(body.get("row", []))
        if sample or end >= total:
            return total, rows
        start = end + 1
        time.sleep(1)


def main():
    key = load_key("MAFRA_API_KEY")
    sample = key is None
    if sample:
        print("MAFRA_API_KEY가 없어 표마다 샘플 5건만 받는다.")
        key = "sample"
    for name, grid in GRIDS.items():
        total, rows = fetch(key, grid, sample)
        suffix = "_sample" if sample else ""
        path = save_json({"total_count": total, "rows": rows}, RAW / "mafra_recipes" / f"{name}{suffix}.json")
        print(f"{name}: {len(rows)}/{total}건 저장: {path}")


if __name__ == "__main__":
    main()
