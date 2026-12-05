"""식약처 조리식품의 레시피 DB(COOKRCP01) 전체를 받아 data/raw/cookrcp01/ 에 저장한다.

인증키: 환경변수 FOODSAFETY_API_KEY 또는 02_implementation/.env 의 같은 이름.
키가 없으면 샘플 키로 5건만 받는다(형식 확인용).
"""
import sys
import time

from common import RAW, get_json, load_key, save_json

URL = "http://openapi.foodsafetykorea.go.kr/api/{key}/COOKRCP01/json/{start}/{end}"
PAGE = 1000  # 한 번에 최대 1000건


def main():
    key = load_key("FOODSAFETY_API_KEY")
    sample = key is None
    if sample:
        print("FOODSAFETY_API_KEY가 없어 샘플 5건만 받는다.")
        key = "sample"
    rows, start = [], 1
    while True:
        end = 5 if sample else start + PAGE - 1
        body = get_json(URL.format(key=key, start=start, end=end))["COOKRCP01"]
        result = body["RESULT"]
        if result["CODE"] != "INFO-000":
            sys.exit(f"API 오류 {result['CODE']}: {result['MSG']}")
        total = int(body["total_count"])
        rows.extend(body.get("row", []))
        if sample or end >= total:
            break
        start = end + 1
        time.sleep(1)
    name = "cookrcp01_sample.json" if sample else "cookrcp01.json"
    path = save_json({"total_count": total, "rows": rows}, RAW / "cookrcp01" / name)
    print(f"{len(rows)}/{total}건 저장: {path}")


if __name__ == "__main__":
    main()
