#!/usr/bin/env bash
# USDA FoodData Central(CC0)에서 SR Legacy(CSV)와 Foundation Foods(JSON)를 받아 data/raw/usda_fdc/ 에 둔다.
# Foundation Foods는 2026-10-29 CSV 묶음에 food.csv·food_nutrient.csv가 빠져 있어 JSON을 받는다(12/6 확인).
set -euo pipefail
cd "$(dirname "$0")/../data/raw"
mkdir -p usda_fdc
cd usda_fdc
base=https://fdc.nal.usda.gov/fdc-datasets
for f in FoodData_Central_sr_legacy_food_csv_2018-04.zip FoodData_Central_foundation_food_json_2026-10-29.zip; do
  [ -f "$f" ] || curl -fsS -o "$f" "$base/$f"
  unzip -tq "$f"
done
ls -l
