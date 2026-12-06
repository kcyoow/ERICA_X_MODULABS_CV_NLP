# 데이터

> 받은 원본은 `raw/`에 둔다. `raw/`와 인증키 파일 `../.env`는 저장소에 올리지 않는다(로컬 전용). 받는 스크립트는 [../scripts/](../scripts/)에 있다. 어느 데이터를 어느 질문에 쓰는지는 [../PLAN.md](../PLAN.md)를 따른다.

## 1. 현황 (12/7)

| 데이터 | 쓰는 곳 | 상태 | 위치 | 받는 방법 | 이용 조건 |
|---|---|---|---|---|---|
| 국가표준식품성분 DB 10.4 (엑셀, 식품 3,366점) | ①②③ 성분 계산 | 받음 | `raw/kfct_db_10_4/` | 농식품올바로 '국가표준식품성분 DB (Excel) 다운로드'(사용 목적·직업군 선택) | 공공누리 제1유형(출처 표시) |
| USDA FoodData Central: SR Legacy(CSV), Foundation Foods(JSON, 424개) | ①의 서양 재료, ②③의 외국 재료 | 받음 | `raw/usda_fdc/` | `scripts/fetch_usda_fdc.sh` | CC0 |
| 패널 맛 점수: 레시피 70개(정답 있는 것), 재료 참조 209개, 식품 627개 (Tagkopoulos 외 2026 부록) | ① 정답 | 받음 | `source/data/tagkopoulos2026_supplement/` | 이미 받아 둠 | CC BY-NC |
| Epicure 임베딩 | ① 비교 방법 V3 | 받음 | `source/epicure/` | 이미 받아 둠 | CC BY 4.0 |
| 계량·밀도·보존 계수 (FAO/INFOODS, USDA R6) | 계산기 | 받음 | `source/data/` | 이미 받아 둠 | 공개 자료 |
| 식약처 조리식품의 레시피 DB `COOKRCP01` (1,156개) | ②③ 한국 레시피 | 받음(12/6, 1,156개 전체) | `raw/cookrcp01/` | 인증키를 넣고 `scripts/fetch_cookrcp01.py` | 이용허락범위 제한 없음 |
| 농정원 레시피 기본·재료·과정 (537개, 재료 6,104행, 과정 3,022행) | ②③ 한국 레시피 | 받음(12/6, 3개 표 전체) | `raw/mafra_recipes/` | 인증키를 넣고 `scripts/fetch_mafra_recipes.py` | 공공데이터포털 표기 '이용허락범위 제한 없음' |
| Umami Database (유리 글루탐산·IMP·GMP, mg/100 g) | V2 감칠맛 | 없음 | — | 내려받기가 없어 재료별로 웹에서 옮겨 적는다 | — |
| NEVO 2025/9.0 (네덜란드 성분 DB, 식품 2,328개, 나트륨·당류·단백질·지방 등 약 140개 열) | ①의 패널 데이터에 성분 붙이기(V2) | 받음(12/6, 이용 조건 동의) | `raw/nevo_2025_9_0/` | RIVM 신청 페이지에서 조건에 동의하고 받은 ZIP(엑셀·CSV·이용 조건 PDF) | 원본 그대로 쓰고 출처·버전을 적는다. 수정 금지, 덧붙이기는 표시하면 가능. 계산 결과에는 'Based on data from NEVO online version 2025/9.0, RIVM, Bilthoven'을 적는다 |
| Recipe1MSubs 평가 세트·어휘 (Fatemi 외 2023, Meta AI) | 외부 재료 대체 벤치마크([EXPERIMENTS.md 4.4절](../EXPERIMENTS.md#44-외부-벤치마크-제안-127-조사)) | 받음(12/7, 평가 10,747개와 어휘만) | `raw/recipe1msubs/` | `dl.fbaipublicfiles.com/gismo/`의 `test_comments_subs.pkl`, `vocab_ingrs.pkl`. pickle이라 `src/subs_data.py`의 제한 언피클러로 연다 | CC BY-NC(GISMo 저장소 기준) |
| 감칠·신맛 성분표 (유리 글루탐산·IMP·GMP mg/100 g, 산 g/100 g) | 한식 계산기 v1 | 만듦(12/7, 61행) | [umami_acid_table.csv](umami_acid_table.csv) | Umami Information Center 표, FSANZ 보고서, 리뷰 논문 값으로 만들고 근거 없는 것은 '추정'으로 표시 | 행마다 출처 열 |

`source/`는 `NLP/06_FinalProject_AIProblemSolving/source/`(로컬 전용 참고 자료)다. `data/processed/`(정답 표, 대체 표본 1,000개 등)도 로컬 전용이다.

## 2. 인증키 넣고 받기

`02_implementation/.env`를 만들고 아래처럼 적는다. 이 파일은 저장소에 올라가지 않는다.

```text
FOODSAFETY_API_KEY=식품안전나라에서_받은_인증키
MAFRA_API_KEY=농림축산식품_공공데이터_포털에서_받은_인증키
```

`02_implementation/`에서 실행한다.

```bash
python3 scripts/fetch_cookrcp01.py
python3 scripts/fetch_mafra_recipes.py
bash scripts/fetch_usda_fdc.sh
```

- 키가 없으면 두 파이썬 스크립트는 샘플(5건)만 받는다.
- `COOKRCP01`은 한 번에 1,000건까지 받는다. 06–19시에는 키·서비스마다 300회까지 부를 수 있다. 전체를 받는 데 2번이면 된다.
- 농정원 표도 한 번에 1,000건까지다.

## 3. 메모

- USDA Foundation Foods는 2026-10-29 CSV 묶음에 `food.csv`·`food_nutrient.csv`가 빠져 있어(12/6 확인) 같은 날짜의 JSON판을 받았다.
- 성분 DB 엑셀에는 DB 10.0–10.4 시트가 함께 들어 있다. `국가표준식품성분 Database 10.4` 시트를 쓴다.
- `COOKRCP01` 1,156개 중 1인분 무게(`INFO_WGT`)가 있는 것은 285개뿐이다. 재료 문자열은 97%(1,119개)가 g 단위로 적혀 있다.
- `COOKRCP01`은 저나트륨 취지의 DB라 1인분 나트륨 중앙값이 169 mg으로 낮다(10–90% 구간 13–519 mg). 요리종류는 반찬 574, 일품 181, 후식 142, 밥 119, 국·찌개 103, 기타 37개다. 이름에 '볶음밥'이 든 레시피는 14개, '파스타'·'스파게티'는 27개다.
- 농정원 레시피 537개는 모두 재료와 조리 과정이 있다. 한식 385, 서양 43, 퓨전 41, 중국 27, 일본 25, 이탈리아 13, 동남아 3개이고, 분량은 2인분 319, 4인분 194개처럼 여러 인분이다.
- 농정원 재료 양은 g으로 적힌 것이 17%(1,012행)뿐이다. 컵·큰술·작은술 35%, 개·모·쪽 같은 개수 29%, '약간'·'적당량'·빈칸 19%라서 `COOKRCP01`보다 g 환산이 어렵다. 이름에 '볶음밥'이 든 레시피는 6개(김치볶음밥 포함), '파스타'·'스파게티'는 8개다. `COOKRCP01`과 이름이 같은 레시피는 14개다.
- 패널 DB의 식품 코드는 NEVO 코드와 같은 체계다(12/6 확인). NEVO 2025/9.0에서 식품 627개 중 416개, 레시피 코드 72개 중 58개, 재료 코드 53개 중 45개를 찾았고, 찾은 416개는 이름도 같은 음식이었다.
- NEVO에는 유리 글루탐산이 없다. 감칠맛은 Umami Database 값을 따로 옮겨 적어야 한다.
