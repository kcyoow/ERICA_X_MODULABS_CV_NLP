# K-FlavorGraph 구현 설계서 — 맛 검증 모듈 기반 한국어 레시피 LLM

> [IDEAS.md](IDEAS.md)의 **후보 4**를 12일 일정(12/3–12/15) 안에 실제 구현·검증하기 위한 상세 설계 문서다. 핵심 설계 결정마다 근거 논문과 데이터·라이브러리 검증 사실을 함께 정리해 기술적 타당성과 구현 확신도를 높였다. 프로젝트 평가 기준(총 40점, 문제 해결 과정 및 고민 15점)은 [README.md](README.md)를 따른다.

---

## 1. 시스템 개요 및 논문 기반 설계 근거

### 1.1 핵심 목표

한국어 공공 레시피 데이터와 영문 향미 화학 그래프(`FlavorGraph`)를 접합해 **한국어 확장 맛 임베딩**(K-FlavorGraph)과 **다차원 맛·논리 검증 모듈**을 구축한다. 이 결정론적 검증 모듈을 두 곳에 동시에 활용한다.

1. **학습 신호(Training Signal)**: 한국어 소형 LLM(`Qwen3` / `EXAONE`)이 생성한 후보 레시피를 자동 채점해 온폴리시 선호 쌍(`chosen` / `rejected`)을 만들고, 4-bit QLoRA 기반 **SFT + DPO**(+NLL 보조 항)로 파인튜닝한다.
2. **추론 시 닫힌 루프(Closed-Loop Critique)**: 생성된 레시피를 검증 모듈이 정량 채점하고 구조화 비평을 돌려주면, 모델이 레시피를 수정하는 `생성 → 검증 → 수정` 루프를 실행한다.

```mermaid
flowchart LR
    A["한국어 공공 레시피 + FlavorGraph 원본"] --> B["모듈 1: 정규화 · 계량 환산 · 한영 매핑"]
    B --> C["모듈 2: K-FlavorGraph 가중 M11 학습 (300d)"]
    B --> D["국가표준식품성분 DB 10.4 + 사전"]
    C --> E["모듈 3: 다차원 맛 · 논리 검증기"]
    D --> E
    E -->|"선호 쌍 자동 생성 (On-Policy)"| F["모듈 4: 한국어 sLLM QLoRA (SFT + DPO/RPO)"]
    F -->|"JSON 레시피 초안"| E
    E -->|"구조화 피드백 (CRITIC 루프)"| F
    F -->|"검증 통과 최종 레시피"| G["평가 · 데모 · 시식"]
```

### 1.2 핵심 설계 결정을 뒷받침하는 논문 근거

후보 4의 6가지 핵심 설계는 단순 아이디어가 아니라 학술 논문에서 검증된 원리와 반례에 근거한다.

| 설계 결정 | 근거 논문 (학회/저널) | 핵심 발견 및 시사점 | 본 프로젝트 구현 반영 |
|---|---|---|---|
| **1) 공출현과 화학 유사도의 분리** | Ahn et al. (2011, *Scientific Reports*), Epicure (Radzikowski & Chen, 2026) | 서양 요리는 향미 화합물 공유(Positive Pairing)를 선호하지만, **동아시아 요리는 화합물 중복을 피하고 대비를 활용**(Negative Pairing)한다. Epicure는 공출현(`cooc`)과 화학(`chem`)을 별도 축으로 분리해 27개 감각·영양 방향을 검증했다. | "공유 화합물 많음 = 무조건 좋음"으로 채점하지 않는다. `K-FlavorGraph` 통합 임베딩 외에 **한식 공출현**(`cooc`)과 **화학 유사도**(`chem`)를 분리 계산해 관습 궁합과 퓨전 새로움을 구분한다. |
| **2) 허브 매개 이종 그래프 임베딩 (`M11`)** | FlavorGraph (Park et al., 2021, *Scientific Reports*), Metapath2Vec (Dong et al., KDD 2017), FlavorDB (Garg et al., *NAR* 2018) | 화학 DB에 없는 비허브 재료(`N`)도 공출현하는 허브 재료(`H`, 416개)를 다리 삼아 화합물(`C`, 1,561개) 정보를 전달받는 `M11` 메타패스(`CHC+CHNHC+NHCHN`)와 CACTVS 881차원 지문 예측(CSP)이 유효하다. | `고추장`·`된장`·`깻잎` 등 한식 고유 `N` 노드를 한국어 레시피 NPMI 엣지와 `H` 앵커(`마늘`·`생강`·`대두`·`쌀`·`멸치`·`참깨`)로 연결해 PyTorch 2.x에서 가중 랜덤워크로 재학습한다. |
| **3) `FartDB` 대신 성분 DB 기반 5미·염도 계산** | FART (Zimmermann et al., *npj Science of Food* 2025) & **Matters Arising 반론** (Burns et al., *npj Science of Food* 2026), Yamaguchi & Ninomiya (2000, *J. Nutr.*) | Burns et al. (2026)은 FART/FartDB의 데이터 누수·라벨 모순·향/맛 혼동을 지적했다. 또한 FartDB는 짠맛을 제외했고 `FlavorDB` 유래 분자의 감칠맛이 0건이다. 반면 감칠맛은 **글루탐산과 5'-핵산(IMP·GMP)의 승수 시너지**로 나타난다. | 짠맛·염도(%)·단맛·지방은 **국가표준식품성분 DB 10.4** 정량 함량 × 중량(g)으로 계산한다. 감칠맛은 총 글루탐산 근사 + IMP/GMP 공존 시너지 플래그를 쓰되, 총 글루탐산 ≠ 유리 글루탐산 한계를 리포트에 명시한다. |
| **4) 외부 결정론적 검증기 기반 닫힌 루프** | Huang et al. (ICLR 2024), **CRITIC** (Gou et al., ICLR 2024), Self-Refine (Madaan et al., NeurIPS 2023) | Huang et al. (2024)은 외부 피드백 없는 LLM의 **내재적 자기 교정**(Intrinsic Self-Correction)이 추론 성능을 오히려 떨어뜨릴 수 있음을 보였다. CRITIC (2024)은 **외부 도구·검증기의 객관적 비평**을 결합할 때만 안정적 자기 교정이 성립함을 입증했다. | LLM에게 스스로 "맛있니?"라고 묻지 않고, 코드·그래프·성분 DB로 결정론적 채점 후 구체적 수치 피드백(*"염도 1.6%, 볶음 기준 초과"*)을 돌려주는 CRITIC 루프를 구성한다. |
| **5) 재료–조리 단계 개체 추적 검증** | Neural Process Networks (Bosselut et al., ICLR 2018), ProPara (Dalvi et al., NAACL 2018), Recipe Flow Graph (Yamakata et al., LREC 2020) | 절차적 텍스트(레시피)는 재료의 생성·변환·소모 상태를 추적해야 조리 논리 오류를 잡을 수 있다. | 재료표와 조리 단계 텍스트 사이의 개체 매칭으로 **유령 재료**(미사용)·**미선언 재료**를 결정론적으로 검사하고, 저발연점 기름·향채 가열 시점은 공식 레시피 오탐률 검증 후 **주의(Warning)** 등급으로 적용한다. |
| **6) 온폴리시 DPO+NLL 및 보상 해킹 방어** | QLoRA (Dettmers et al., NeurIPS 2023), DPO (Rafailov et al., NeurIPS 2023), RFT (Yuan et al., 2023), RSO (Liu et al., ICLR 2024), OAIF (Guo et al., 2024), **IRPO** (Pang et al., NeurIPS 2024), Skalse et al. (NeurIPS 2022), Gao et al. (ICML 2023) | 오프라인 정적 DPO는 분포 이동에 취약하므로 현재 정책에서 직접 뽑은 온폴리시 리젝션 샘플링이 효과적이다. IRPO는 DPO에 **승자 응답 NLL 항**(`rpo_alpha`)을 더해 생성 품질·형식 붕괴를 막는다. 또한 대리 보상 과최적화는 반드시 보상 해킹을 유발한다(Goodhart's Law). | Stage 1 SFT 모델에서 조건당 6~8개 후보를 샘플링해 검증기로 선호 쌍을 구축하고, TRL `DPOConfig(rpo_alpha=1.0, beta=0.1)`으로 학습한다. 만능 재료 페널티·제약 위반 감점·2차 실패 분석 루프로 보상 해킹을 차단한다. |

> **신뢰도 구분 원칙**: 위 표의 논문은 모두 1차 출처(DOI/arXiv/학회지)로 확인했다. 반면 한국어 레시피의 **총 글루탐산 기반 감칠맛 근사**, **조리 증발 미반영 염도 추정**, **매운맛 원재료 사전 가중치**는 물리 센서나 화학 정량 분석을 대체하는 소프트웨어 근사이므로, 검증기 출력과 발표 자료에 항목별 신뢰도 등급(`높음` / `보통` / `낮음-근사`)을 함께 표기한다.

---

## 2. 저장소 구조 및 모듈 간 데이터 계약

3인 팀 병렬 개발이나 개인 단계별 개발에서 병목을 없애려면 **Day 2~3에 파일 경로와 JSON 스키마를 먼저 고정**해야 한다.

### 2.1 권장 디렉토리 구조

```text
NLP/06_FinalProject_AIProblemSolving/
├── README.md                        # 프로젝트 개요, 평가 기준, 날짜별 진행 기록
├── IDEAS.md                         # 아이디어 후보 비교 기록
├── IMPLEMENTATION_PLAN.md           # 본 구현 설계서
├── configs/
│   ├── data_sources.yaml            # API 엔드포인트, 공공누리 라이선스 구분 플래그
│   ├── graph_config.yaml            # NPMI τ, α, M11 워크 수/길이, Skip-Gram 하이퍼파라미터
│   ├── verifier_weights.yaml        # 5축 점수 가중치, 요리종류별 염도/당도 기준 구간
│   └── train_qlora.yaml             # 베이스 모델, LoRA r/α, SFT/DPO/RPO 설정
├── data/
│   ├── raw/                         # 원본 수집 파일 (Git 미추적: COOKRCP01, 농정원, 메뉴젠, FlavorGraph CSV, 성분 DB)
│   ├── dictionaries/
│   │   ├── unit_to_gram.json        # 한국어 계량 단위 → g 환산 사전
│   │   ├── ingredient_synonyms.json # 동의어·조리상태 정규화 사전
│   │   ├── ko_to_fg_mapping.csv     # 한국어 표준 재료 ↔ FlavorGraph node_id/H/N 수동 검수 매핑표
│   │   ├── composed_seasonings.json # 복합 양념 원재료 분해 가중치 (Ablation용)
│   │   ├── taste_lexicon.json       # 산미·매운맛·IMP/GMP 시너지·저발연점 기름/향채 사전
│   │   └── stop_ingredients.json    # 만능 재료(범용 조미료) 및 유령 재료 예외 목록
│   └── processed/
│       ├── recipes_normalized.jsonl # 정규화된 한국어 레시피 전체 (train / val / test 분할)
│       ├── ingredient_master.json   # 표준 재료 마스터 DB (그래프 ID + 성분 DB 코드 통합)
│       ├── k_flavorgraph_edges.csv  # 병합된 이종 그래프 엣지
│       ├── k_flavorgraph_emb.pt     # 학습된 300차원 임베딩 (cooc / full / composed)
│       ├── sft_dataset.jsonl        # Stage 1 SFT 학습 데이터
│       └── dpo_pairs_v1.jsonl       # Stage 2 온폴리시 DPO 선호 쌍
├── src/
│   ├── data/
│   │   ├── fetch_public_apis.py     # COOKRCP01, 농정원, 메뉴젠 등 수집 + totalCount/중복 로깅
│   │   ├── parse_ingredients.py     # RCP_PARTS_DTLS 파싱, 단위→g 환산, 재료명 정규화
│   │   ├── map_flavorgraph.py       # FlavorGraph CSV 조인, H/N 분류, 성분 DB 10.4 매칭
│   │   └── split_dataset.py         # 요리명 유사도 기반 누수 방지 train/val/test 분할
│   ├── graph/
│   │   ├── build_npmi_graph.py      # 한국어 NPMI 계산, 영문 엣지 병합, 복합 양념 분해 옵션
│   │   ├── metapath_walker.py       # 가중 M11 메타패스 랜덤워크 생성기 (NumPy/Alias Method)
│   │   ├── train_embeddings.py      # PyTorch 2.x Heterogeneous Skip-Gram (+ 선택적 CSP)
│   │   └── eval_embeddings.py       # Hold-out Masked Ingredient Prediction (Hit@5/10, MRR)
│   ├── verifier/
│   │   ├── pairing_scorer.py        # 축 1: K-FlavorGraph 궁합 + 관습 대비 화학 퓨전 지수
│   │   ├── taste_balance.py         # 축 2: 성분 DB 10.4 기반 5미 근사 + 요리종류별 염도(%)
│   │   ├── richness_spice.py        # 축 3: 지방 대비 산미/향신채 균형 + 매운맛(6번째 축)
│   │   ├── anti_hacking.py          # 축 4: 만능 재료 편중 페널티 + 사용자 제약 Hard Check
│   │   ├── logic_verifier.py        # 축 5: 유령/미선언 재료 + 순서 주의(Warning) 검사
│   │   ├── verifier_pipeline.py     # 종합 점수 산출 + CRITIC용 한국어 구조화 피드백 생성
│   │   └── substitute_mode.py       # 확장: 대체 재료 추천 + 저염/알레르기 맛 보완
│   ├── llm/
│   │   ├── prompts.py               # 시스템/생성/CRITIC 수정 프롬프트 및 JSON 스키마
│   │   ├── train_sft.py             # Unsloth 4-bit QLoRA SFTTrainer
│   │   ├── generate_dpo_pairs.py    # SFT 모델 다중 샘플링 → 검증기 채점 → chosen/rejected 추출
│   │   ├── train_dpo.py             # Unsloth PatchDPOTrainer + TRL DPOConfig(rpo_alpha)
│   │   └── closed_loop_infer.py     # Generate → Verify → Refine 추론 루프 (Best-of-Trajectory)
│   └── eval/
│       ├── sanity_check_verifier.py # 평가 0: 정상 vs 인위적 결함 레시피 AUROC·오탐률 검증
│       └── run_benchmark.py         # 평가 2: 5종 모델/루프 조건 정량 비교표 자동 생성
├── notebooks/                       # Colab 실행용 얇은 래퍼 노트북 (src/ 모듈 호출)
└── app/
    └── demo_gradio.py               # 시연용 UI (조건 입력 → 초안/검증 레이더차트/수정본 비교)
```

### 2.2 핵심 JSON 데이터 계약 (4종)

#### (1) `NormalizedRecipe` (모듈 1 출력 → 모듈 2·3·4 공통 입력)

```json
{
  "recipe_id": "COOKRCP01_0123",
  "source": "COOKRCP01",
  "license_tag": "OPEN_UNRESTRICTED",
  "title": "돼지고기 김치찌개",
  "dish_category": "국&찌개",
  "cook_method": "끓이기",
  "servings": 2,
  "ingredients": [
    {
      "raw_text": "배추김치 200g",
      "canonical_name": "김치",
      "role": "main",
      "amount_g": 200.0,
      "amount_estimated": false,
      "fg_node_id": "cabbage_kimchi",
      "fct_food_code": "D000123"
    },
    {
      "raw_text": "다진 마늘 1큰술",
      "canonical_name": "마늘",
      "role": "seasoning",
      "amount_g": 15.0,
      "amount_estimated": true,
      "fg_node_id": "garlic",
      "fct_food_code": "D000456"
    }
  ],
  "steps": [
    "냄비에 참기름을 두르고 돼지고기와 김치를 중불에서 3분간 볶는다.",
    "물 400ml를 붓고 끓어오르면 두부와 다진 마늘을 넣어 10분간 더 끓인다."
  ],
  "official_nutrition": {
    "weight_g": 450.0,
    "sodium_mg": 720.0,
    "fat_g": 11.2,
    "carb_g": 14.5,
    "protein_g": 18.0
  }
}
```

#### (2) `IngredientMaster` (모듈 1 → 모듈 2·3 공통 재료 마스터)

```json
{
  "canonical_name": "국간장",
  "synonyms": ["조선간장", "집간장", "재래간장"],
  "fg_node_id": "soy_sauce",
  "fg_node_type": "N",
  "composed_of_hubs": [{"fg_node_id": "soybean", "weight": 0.7}],
  "fct_food_code": "D000789",
  "nutrition_per_100g": {
    "water_g": 62.5,
    "sodium_mg": 8500.0,
    "sugar_g": 1.2,
    "fat_g": 0.1,
    "glutamic_acid_mg": 1450.0
  },
  "taste_flags": {
    "umami_source": "free_glutamate_fermented",
    "acidity_weight": 0.0,
    "spiciness_weight": 0.0,
    "low_smoke_point": false,
    "delicate_herb": false,
    "allergens": ["soybean", "wheat"]
  }
}
```

#### (3) `GeneratedRecipe` (LLM JSON 출력 스키마 — 제약된 파싱 보장)

LLM이 자유 산문으로 출력하면 재료 중량 파싱 실패가 누적되어 검증기와 DPO 신호가 오염된다. 따라서 SFT 단계부터 아래 **고정 JSON 스키마**를 출력하도록 학습한다.

```json
{
  "title": "저염 깻잎 들기름 버섯볶음",
  "dish_category": "반찬",
  "cook_method": "볶기",
  "servings": 2,
  "ingredients": [
    {"name": "표고버섯", "amount_g": 120, "unit_display": "120g", "role": "main"},
    {"name": "깻잎", "amount_g": 30, "unit_display": "15장", "role": "main"},
    {"name": "들기름", "amount_g": 10, "unit_display": "2작은술", "role": "seasoning"},
    {"name": "국간장", "amount_g": 8, "unit_display": "1.5작은술", "role": "seasoning"},
    {"name": "마늘", "amount_g": 10, "unit_display": "다진 마늘 2작은술", "role": "seasoning"},
    {"name": "레몬즙", "amount_g": 5, "unit_display": "1작은술", "role": "seasoning"}
  ],
  "steps": [
    "표고버섯은 밑동을 제거하고 0.5cm 두께로 썰고, 깻잎은 굵게 채 썬다.",
    "팬을 중불로 달군 뒤 물 2큰술과 마늘, 표고버섯을 넣어 숨이 죽을 때까지 3분간 볶는다.",
    "국간장을 넣어 간을 맞춘 뒤 불을 끄고 깻잎, 들기름, 레몬즙을 넣어 잔열로 버무린다."
  ]
}
```

#### (4) `VerifierReport` (모듈 3 출력 → DPO 채점 & CRITIC 수정 입력)

```json
{
  "parse_valid": true,
  "total_score": 0.84,
  "subscores": {
    "flavor_pairing": {"score": 0.86, "fusion_index": 0.24, "confidence": "medium"},
    "taste_balance": {
      "score": 0.82,
      "est_salinity_pct": 0.78,
      "target_salinity_range": [0.7, 1.3],
      "sugar_g": 2.4,
      "umami_synergy": true,
      "confidence": "high_for_salt_sugar_low_for_umami_sour_bitter"
    },
    "richness_spice": {"score": 0.88, "fat_pct": 5.9, "spice_index": 0.12, "confidence": "medium"},
    "anti_hacking": {"score": 0.90, "stop_ingredient_ratio": 0.33, "constraint_pass": true},
    "recipe_logic": {"score": 1.00, "ghost_ingredients": [], "undeclared_ingredients": [], "warnings": []}
  },
  "hard_errors": [],
  "warnings": [],
  "critique_text": "모든 핵심 제약과 맛 균형 기준을 충족합니다. 감칠맛(표고버섯 GMP + 간장 글루탐산)과 들기름·깻잎 마무리 시점이 적절합니다."
}
```

---

## 3. 모듈별 상세 구현 설계

### 모듈 1. 한국어 레시피·성분 데이터 수집 및 정규화 (`src/data/`)

#### 1) 수집 우선순위와 라이선스 분리

`IDEAS.md`에서 확인된 무료 공공 데이터를 **신뢰도·정형성·공공누리 유형**에 따라 2개 계층으로 분리 관리한다.

| 계층 | 데이터셋 | 추정 규모 | 핵심 장점 | 이용 조건 및 취급 주의 |
|---|---|---|---|---|
| **Core (필수)** | 식약처 `COOKRCP01` | 1,156건 (확인됨) | `RCP_PAT2`, `RCP_WAY2`, `INFO_NA`·`INFO_FAT` 등 영양 5종, `MANUAL01`~`MANUAL20` 완비 | **제한 없음** (공개 배포 가능). 단, '삼삼한 밥상' 저나트륨 편향 존재 |
| **Core (필수)** | 농림수산식품교육문화정보원 레시피 | 537건 / 재료 6,104행 (확인됨) | 재료명·용량·주/부재료가 이미 분리됨 | 무료 오픈 API (이용허락범위 칸 공란 → 상세 조건 확인 기록) |
| **Core (필수)** | 농촌진흥청 국가표준식품성분 DB 10.4 | 식품 3,366점 × 성분 130종 | 수분·지방·당류·나트륨·식염상당량·아미노산(글루탐산) 완비 | 엑셀 파일은 **공공누리 제1유형(출처표시)** → 출처 표기 시 자유 활용 |
| **Core (우선 확인)** | 농촌진흥청 식단관리(메뉴젠) API | 약 3,100건 (API `totalCount` 실측 필수) | 재료마다 **국가표준식품성분 식품코드와 중량(g)이 사전 매핑**되어 있어 성분 계산 오차가 가장 작음 | **공공누리 제4유형**(출처표시·상업적 이용금지·변경금지) → 수업·연구 내부 실험에 사용하되, 원문/파생물 공개 배포 전 조건 확인 및 `license_tag` 분리 필수 |
| **확장 (여유 시)** | 국민건강영양조사 식품재료량 / 농촌진흥청 고조리서·한식요리정보 / `AI Hub` 메뉴판(100,113건) | 613건~수만 건 | 일반 가정·외식 한식의 실제 염도 분포 보정, 그래프 공출현 엣지 밀도 보강 | `AI Hub`는 공출현 보조 및 맵기 캘리브레이션 전용(조리법 없음). 제4유형·신청제 구분 유지 |

> **Day 1 체크포인트**: 수집 스크립트(`fetch_public_apis.py`) 실행 직후 데이터셋별 실제 `totalCount`, 빈 레시피 제외 건수, 요리명+재료 집합 기준 중복 제거 건수를 로그에 기록한다. 이 실측 결과가 6-pager와 최종 발표의 "문제 해결 과정(15점)" 핵심 근거가 된다.

#### 2) 비정형 재료 파싱 및 한국어 계량 → g 환산 (`parse_ingredients.py`)

`COOKRCP01`의 `RCP_PARTS_DTLS`는 `"●주재료 : 배추김치 200g, 돼지고기(목살) 150g\n●양념 : 다진 마늘 1큰술, 국간장 1작은술, 참기름 약간"`처럼 비정형 문자열이다. 다음 5단계 결정론적 파이프라인으로 파싱한다.

1. **섹션 분리**: `●`, `[...]`, `재료 :`, `양념 :`, `육수 :`, `\n` 기준으로 블록을 나누어 `role`(`main` / `seasoning` / `broth`) 초기 태깅.
2. **괄호·부가설명 제거**: `(...)` 내부의 부위·손질 메모(`(목살)`, `(다진 것)`, `(송송 썬 것)`)는 별도 메타데이터로 빼고 본 재료명만 남긴다. 단, `(15g)`처럼 괄호 안에 중량(`g`/`ml`)이 있으면 이를 우선 추출한다.
3. **분량·단위 추출 및 g 환산**:
   - 정규표현식으로 숫자(분수 `1/2`, 소수 `1.5`, 범위 `2~3`은 중앙값 `2.5`)와 단위 추출.
   - `unit_to_gram.json` 적용: `g`/`ml`는 1:1(밀도 근사), `큰술`/`T`/`Tbsp`는 액체 15g·분말(고춧가루/설탕/밀가루) 10~12g, `작은술`/`t`/`tsp`는 5g, `컵`은 200g, `꼬집`은 0.5g.
   - 개체 단위(`개`, `쪽`, `대`, `장`, `모`, `봉`)는 상위 150개 빈도 재료에 대해 표준 1개당 중량 사전 적용(예: `달걀 1개=55g`, `마늘 1쪽=5g`, `대파 1대=70g`, `두부 1모=300g`, `깻잎 1장=2g`).
   - `약간`/`적당량`/`조금`은 조미료 소량 기본값(소금 1g, 후추 0.3g, 참기름 3g 등)으로 채우고 `amount_estimated: true` 플래그를 남겨 염도 불확실성 추적에 쓴다.
4. **재료명 정규화 & 염도-민감 구분 유지**:
   - 조리 상태 접두사 제거: `다진 `, `간 `, `썬 `, `채썬 `, `삶은 `, `불린 `, `데친 `, `구운 ` 등 제거 → `다진 마늘` / `간마늘` → `마늘`.
   - **주의할 예외 (성분 차이 보존)**: 그래프 노드에서는 `진간장`·`양조간장`·`국간장`을 모두 `간장`으로 묶을 수 있으나, **성분 DB 매핑에서는 `국간장`(나트륨 매우 높음)과 `양조간장`/`저염간장`을 분리 유지**해 염도 계산 오차를 줄인다.
5. **빈도 컷오프 및 검증**: 전체 코퍼스 등장 빈도 `min_count ≥ 5`(데이터 규모에 따라 3~5 조정) 미만인 오타·희귀 항목을 제외하고, 파싱 실패율과 상위 200개 재료의 커버리지(목표: 전체 재료 토큰의 85% 이상)를 리포트한다.

#### 3) FlavorGraph 한↔영 매핑 및 복합 양념 원재료 분해 (`map_flavorgraph.py`)

`lamypark/FlavorGraph`의 `input/nodes_191120.csv`(총 8,298개 노드: 재료 6,653 = `hub` 416 + `no_hub` 6,237 / 화합물 1,645 = `food` 1,561 + `drug` 84)와 한국어 표준 재료를 다음 규칙으로 접합한다.

1. **자동 후보 생성 → 상위 빈도 전수 검수**: 한영 식품 사전 + 영어 번역 매칭으로 1차 후보를 생성하되, **상위 빈도 250~300개 한국어 재료는 반드시 사람이 직접 검수**해 `ko_to_fg_mapping.csv`를 확정한다(416개 `H` 허브와의 오매핑은 그래프 전체 화학 전파를 망가뜨린다).
2. **4종 노드 분류 규칙 (`IDEAS.md` 실측 사실 반영)**:
   - **기존 `H` 허브 병합 (화학 앵커)**: `마늘→garlic`, `생강→ginger`, `대두→soybean`, `쌀→rice`, `멸치→anchovy`, `참깨→sesame`, `양파→onion`, `소고기→beef`, `돼지고기→pork`, `닭고기→chicken`, `무→radish`, `배추→cabbage` 등.
   - **기존 `N` 비허브 병합**: 원본 CSV에 이미 `N`으로 존재하는 한식 재료(`고추장→gochujang` / `korean_red_pepper_paste` 통합, `고춧가루→korean_red_pepper_powder`, `된장→soybean_paste`, `김치→cabbage_kimchi`, `간장→soy_sauce`, `참기름→sesame_oil`, `표고버섯→shiitake_mushroom`, `멸치액젓→fish_sauce` 근사).
   - **신규 `N` 노드 추가 (또는 `H` 승격)**: 원본에 없는 한식 고유 재료(`쌈장`, `들기름`, `깻잎`, `새우젓`, `청국장`, `매실청`, `미역`, `고사리`, `도라지`, `콩나물` 등)는 새 `N` 노드로 추가한다. `FlavorDB`(제3자 파싱본)에서 들깨(`perilla`)·표고버섯 등 기존 화합물 ID(`C`)와 매칭되는 항목은 `C–H` 엣지를 붙여 `H`로 승격하는 실험 분기를 둔다.
   - **복합 양념 원재료 분해(`composed-of`) 엣지 (Ablation 실험축)**: `고추장`·`된장`·`쌈장`·`김치`처럼 한식 핵심 복합 양념이 `N`에만 머물면 적은 레시피 수에서 화학 공간과 멀어진다. 별도 그래프 버전(`K-FG-Composed`)에서는 표준 원재료 비율에 따라 **기존 `H` 허브 중심의 가중 엣지**를 추가한다. 단, `IDEAS.md`에서 확인했듯 `고춧가루`·`고추`·`참기름`·`간장`은 `H`가 아니라 `N`이므로, 허브 다리 역할을 하려면 `고추장 → 대두(H), 쌀(H)`, `된장 → miso(H), 대두(H)`, `참기름 → 참깨(sesame, H)`, `쌈장 → miso(H), 마늘(H), 참깨(H)`처럼 실제 `H` 노드를 명시적으로 연결한다.

---

### 모듈 2. K-FlavorGraph 이종 그래프 확장 및 PyTorch 2.x 학습 (`src/graph/`)

#### 1) 한국어 NPMI 공출현 엣지 및 한·영 병합 (`build_npmi_graph.py`)

FlavorGraph 원 논문(Park et al., 2021)과 동일한 정규화 점별 상호정보량(NPMI) 공식을 사용한다.

$$\text{NPMI}(x, y) = \frac{\ln \left( \frac{P(x, y)}{P(x)P(y)} \right)}{-\ln P(x, y)} \in [-1, 1]$$

- **스케일 보정(Recipe1M vs 한국어 수천 건)**: 원 논문은 100만 건 기준으로 개별 빈도 > 20, 공출현 > 5, `NPMI ≥ 0.25`(미달 시 상위 20개 보완)를 썼다. 한국어 코퍼스는 2,000~5,500건 규모이므로 개별 빈도 `≥ 5`, 공출현 `≥ 3`, 임계값 `τ ∈ {0.10, 0.15, 0.20}`을 검증셋(Val)에서 튜닝한다(참고: 관련 식문화 네트워크 연구에서 중앙값 수준인 `0.10` 임계값이 자주 쓰인다). 또한 한 재료가 과도하게 많은 엣지를 갖지 않도록 노드당 상위 `K=30` 엣지로 정규화한다.
- **한·영 엣지 병합**:
  - `C–H` (화합물–허브) 엣지는 `edges_191120.csv`의 원본 구조를 100% 보존한다(+ `FlavorDB` 승격 엣지 옵션).
  - `ingr–ingr` 엣지는 한식 전용 쌍을 추가하고, 영문과 겹치는 쌍은 아래 식으로 병합한다.
    $$w_{\text{merged}}(x, y) = \alpha \cdot w_{\text{ko}}(x, y) + (1 - \alpha) \cdot w_{\text{en}}(x, y)$$
  - 영문 엣지 수가 훨씬 많으므로 `α ∈ {0.5, 0.7}`을 검증셋에서 비교해 한식 공출현 신호가 묻히지 않게 조정한다.

#### 2) 왜 PyG `MetaPath2Vec` 대신 직접 구현하는가?

검증 결과 두 가지 구현 제약이 확인되었다.
1. `lamypark/FlavorGraph` 공식 저장소는 PyTorch 1.0 시절 코드로 현대 Python/CUDA 환경에서 바로 실행하기 어렵다.
2. `PyTorch Geometric`(PyG)의 내장 `MetaPath2Vec` 모듈은 `edge_index_dict`만 받으며 **`edge_weight` 기반 가중 랜덤워크를 지원하지 않는다**(균일 확률 워크만 수행하므로 NPMI 가중치가 소실된다).

따라서 **① NumPy 기반 가중 `M11` 메타패스 랜덤워크 생성기**와 **② PyTorch 2.x Heterogeneous Skip-Gram (+ 선택적 CSP) 트레이너**를 각각 ~120줄 수준으로 깔끔하게 직접 구현한다.

#### 3) 가중 `M11` 랜덤워크 및 2종 임베딩 분리 학습 (`metapath_walker.py`, `train_embeddings.py`)

Ahn et al. (2011)과 Epicure (2026)의 근거에 따라, **두 가지 뷰(View)의 임베딩**을 동시에 산출한다.

| 임베딩 모델 | 워크 패턴 (Metapath) | 포착하는 정보 | 맛 검증 모듈 활용처 |
|---|---|---|---|
| **`K-FG-Full` (메인)** | `M11`: `C-H-C`, `C-H-N-H-C`, `N-H-C-H-N` + 한국어 `ingr-ingr` 가중 워크 혼합 | 한식 관습 + 향미 화학 통합 공간 | 전반적 향미 궁합 채점, 대체 재료 추천 |
| **`K-FG-Cooc` (관습)** | 한국어 `ingr-ingr` NPMI 가중 워크 전용 | 순수 한식 조리 관습(동아시아 대비 페어링 포함) | 퓨전 지수 계산 시 "관습 축", Ablation 베이스라인 |
| **`K-FG-Chem` (화학)** | `C-H-C` (+ 공유 화합물 Jaccard/코사인) | 순수 분자 공유도 | 퓨전 지수 계산 시 "화학 축" (`Chem 높음 & Cooc 낮음` = 의외의 퓨전) |

- **워크 생성 최적화**: 각 노드 $u$와 다음 타입 $T$에 대해 가중치 정규화 전이 확률 $P(v \mid u, T) = \frac{w(u,v)}{\sum_{v' \in \mathcal{N}_T(u)} w(u, v')}$을 사전 계산하고 **Walker's Alias Table**로 $O(1)$ 샘플링한다.
- **권장 하이퍼파라미터** (원 논문 `lamypark/FlavorGraph` 기준을 1만 노드·Colab 환경에 최적화):
  - `embedding_dim = 300`, `num_walks = 50~100`, `walk_length = 40~50`, `window_size = 3`, `negative_samples = 5`
  - **네거티브 샘플링**: `metapath2vec++` (Dong et al., KDD 2017) 원리에 따라 문맥 노드와 **동일 타입(`C` / `H` / `N`)** 내에서 $P(v)^{0.75}$ 분포로 음성 샘플링(일반 네거티브 샘플링과 Val셋 비교).
  - **선택적 CSP 보조 손실** (Park et al., 2021): `input/node2fp_revised_1120.pickle`의 881차원 CACTVS 이진 지문을 화합물 노드 `C` 임베딩에서 예측하는 선형 헤드 + `BCEWithLogitsLoss`를 결합한다.
    $$\mathcal{L}_{\text{graph}} = \mathcal{L}_{\text{SkipGram}} + \lambda_{\text{csp}} \cdot \mathcal{L}_{\text{CSP}}$$
  - 옵티마이저: `SparseAdam` 또는 `AdamW(lr=0.005~0.01)`, 코사인 감쇠, 5~10 에폭. 노드 ~9,000개 규모이므로 Colab T4/L4 GPU에서 15~45분 내 학습이 완료된다.

#### 4) 임베딩 정량 검증 프로토콜 (`eval_embeddings.py`)

- **누수 방지 Hold-out 분할**: 한국어 레시피의 15~20%를 테스트셋으로 분리하되, 동일 요리명 변형(예: `돼지고기 김치찌개`와 `목살 김치찌개`)이 train/test에 갈라지지 않도록 요리명 토큰 자카드 유사도 기반 그룹 분할을 적용한다.
- **Masked Ingredient Prediction**: 테스트 레시피 $R = \{i_1, \dots, i_m\}$에서 재료 $i_k$ 하나를 가리고, 나머지 재료 집합 $R \setminus \{i_k\}$의 임베딩 평균(또는 역빈도 가중 평균) 벡터와 전체 후보 재료 임베딩의 코사인 유사도를 정렬해 `Hit@5`, `Hit@10`, `MRR`을 계산한다.
- **4종 + 보조 Ablation 비교**: ① 원본 영문 `FlavorGraph` ② 한식 `NPMI(K-FG-Cooc)`만 ③ `K-FlavorGraph`(단순 `N`) ④ `K-FlavorGraph`(`composed-of` 분해 엣지 추가) (+ ⑤ `Epicure-core`/`cooc` 영문 매핑 보조 비교).

---

### 모듈 3. 다차원 맛·논리 검증 모듈 (`src/verifier/`)

검증 모듈은 **단일 점수가 아니라 5개 축의 분해 점수 + Hard Error / Warning + 구조화 비평 텍스트**를 반환한다. 모든 계산은 100% 결정론적 Python 코드로 실행되며 레시피 1건당 수 밀리초(ms) 안에 끝난다.

#### 축 1. 향미 궁합 & 관습 대비 퓨전 지수 (`pairing_scorer.py`)

- **만능 재료 제외 필터**: `물`, `소금`, `설탕`, `식용유`, `후추` 등 보편 재료(`stop_ingredients.json`)를 제외한 주·핵심 부재료 집합 $I_{\text{core}}$에 대해서만 쌍별 궁합을 계산한다(소금·마늘만 잔뜩 넣어 점수를 올리는 해킹 방지).
- **궁합 점수**:
  $$S_{\text{pair}} = 0.7 \cdot \text{mean}_{i < j \in I_{\text{core}}} \hat{s}(i, j) + 0.3 \cdot \min_{i < j \in I_{\text{core}}} \hat{s}(i, j)$$
  여기서 $\hat{s}(i, j) = \frac{\cos(e_i, e_j) + 1}{2}$ (`K-FG-Full` 임베딩 기반). 최솟값 항(30%)을 넣어 전체 평균이 높아도 **치명적 충돌 쌍**($\cos(e_i, e_j) < \theta_{\text{clash}}$)이 있으면 점수가 깎이고 *"재료 A–B 향미 충돌"* 피드백이 생성되도록 한다.
- **관습 vs 화학 퓨전 지수** (Ahn et al., 2011; Epicure, 2026):
  $$\text{Fusion}(i, j) = \max\left(0,\ \hat{s}_{\text{chem}}(i, j) - \hat{s}_{\text{cooc}}(i, j)\right)$$
  전통 한식 모드에서는 `K-FG-Cooc`과 `K-FG-Full` 조화를 중시하고, 퓨전 모드에서는 `Fusion`이 적정 범위(예: 0.15~0.40)에 들어오면 가점을 준다.

#### 축 2. 성분 DB 10.4 기반 맛 균형(5미 근사) 및 실제 염도(%) (`taste_balance.py`)

`FartDB`의 치명적 한계(짠맛 제외, `FlavorDB` 유래 감칠맛 0건, Burns et al. 2026 반론)를 피하기 위해 **국가표준식품성분 DB 10.4**의 100g당 함량과 레시피 중량(g)을 주 근거로 쓴다.

1. **짠맛 및 실제 염분 농도(%)** `[신뢰도: 높음]`
   $$\text{식염상당량(g)} = \frac{\sum_{i} \text{Na}_i(\text{mg/100g}) \times \frac{g_i}{100} \times 2.54}{1000}$$
   $$\text{추정 염도(\%)} = \frac{\text{식염상당량(g)}}{\sum_i g_i \times \text{수분율}_i + W_{\text{물/육수}}(\text{g})} \times 100$$
   - **요리종류별 기준 구간과 `COOKRCP01` 편향 보정**: 식약처 나트륨 저감화 지침(국·찌개 권장 염도 **0.6~0.8%**, 일반 외식 평균 약 1.0~1.3%)을 기준으로 삼고, 수집한 `COOKRCP01`(저염 편향)과 메뉴젠·농정원(일반 한식)의 요리종류(`RCP_PAT2`) × 조리방법(`RCP_WAY2`)별 25~75 백분위(IQR)를 실측해 기준 구간 `[low, high]`를 확정한다.
     - 초기 기준 예시(실측 후 `verifier_weights.yaml`로 보정): 국·찌개 `0.6~1.0%` (저염 모드 `0.5~0.8%`), 볶음·조림·반찬 `0.8~1.6%` (저염 모드 `0.6~1.1%`), 일품·밥/면 `0.6~1.2%`.
   - **한계 명시**: 조리 중 수분 증발량을 물리 시뮬레이션하지 않으므로, 오래 졸이는 찌개·조림일수록 실제 염도가 추정치보다 높아질 수 있음을 리포트 메타데이터에 명시한다.

2. **단맛 및 단/짠 비율** `[신뢰도: 높음]`
   - 총 당류(g) = $\sum_i \text{Sugar}_i(\text{g/100g}) \times \frac{g_i}{100}$ 및 총중량 대비 당 농도(%), 그리고 `당류 / 식염상당량` 비율을 요리종류별 기준 구간과 대조한다(예: 국·찌개에서 당류가 과도하거나 조림·볶음에서 단짠 균형이 극단적으로 깨진 경우 피드백).

3. **감칠맛 (총 글루탐산 근사 + 핵산 시너지 플래그)** `[신뢰도: 낮음 — 근사 명시]`
   - 국가표준식품성분 DB의 아미노산 중 **글루탐산(mg/100g)** × 중량 합산으로 기본 지표를 계산한다.
   - **Yamaguchi & Ninomiya** (2000, *J. Nutr.*)의 글루탐산 + 5'-핵산(IMP/GMP) 승수 시너지 원리를 반영해, 발효 장류·젓갈·다시마(유리 글루탐산 풍부군)와 멸치·육류·어패류(IMP 보유군) 또는 표고버섯(GMP 보유군)이 함께 쓰이면 `umami_synergy = True` 보정 가점을 준다.
   - 국가표준식품성분 DB 값은 단백질 결합분까지 포함한 **총 글루탐산**이므로, 유리 글루탐산과 다르다는 한계와 결측치 여부를 리포트에 표기한다.

4. **신맛·쓴맛** `[신뢰도: 낮음 — 사전/보조]`
   - 식초·레몬즙·유자청·매실청·묵은지·김치 등 **산미 원재료 사전**(`taste_lexicon.json`, 산도 등급 × 중량)으로 산미 지수를 산출한다.
   - 쓴맛은 `FartDB`에서 `FlavorDB` 유래 편향을 제외한 보조 플래그 및 씀바귀·도라지·더덕·카카오 등 한식 쓴맛 원재료 사전으로만 약하게 참조하며, 메인 점수 가중치를 최소화한다.

#### 축 3. 지방(기름기) ↔ 산미/알싸함 균형 & 매운맛 6번째 축 (`richness_spice.py`)

- **느끼함 위험 탐지**: 국가표준식품성분 DB의 총 **지방**(g)이 총중량의 임계치(예: 10~12% 이상, 삼겹살·튀김·크림류)를 넘는데 산미 지수와 알싸한 향신채(마늘·생강·파·청양고추·후추·겨자·와사비) 합계가 기준 미만이면 *"지방 대비 산미·향신채 부족 — 식초·김치·대파·청양고추 등 추가 권장"* 피드백을 반환한다.
- **매운맛(Chemesthesis) 6번째 축**: `고춧가루`, `청양고추`, `고추장`, `생강`, `후추`, `마늘(생)`의 강도 가중치 × 중량 비율로 매운맛 지수(0~3 스케일)를 추정한다(`AI Hub` 메뉴판 맵기 1~3 확보 시 교차 캘리브레이션). 완충재(당류·유제품·육수/수분) 없이 매운맛만 극단적으로 높거나, 사용자가 "맵지 않게" 제약을 걸었는데 초과한 경우 감점한다.

#### 축 4. 보상 해킹 방지 & 사용자 제약 준수 (`anti_hacking.py`)

Skalse et al. (2022)과 Gao et al. (2023)의 분석처럼 대리 점수(궁합·염도)만 최적화하면 모델이 **① 마늘·양파·소금·간장만 반복하거나, ② 염도를 낮추려고 물만 2,000ml 붓는 꼼수**를 쓴다. 이를 차단하기 위해 아래 4개 규칙을 하드/소프트 페널티로 고정한다.

1. **만능 재료 편중 페널티**: 전체 재료 중 `stop_ingredients` 비율이 `> 0.65`이거나, 주재료(`role == "main"`) 개수가 1개 미만 또는 전체 재료 수가 16개 초과 시 감점.
2. **물 희석 꼼수 방지**: 요리종류별 수분 비율 상한(예: 볶음·무침에서 물/육수 비율이 총중량의 35% 초과 시 감점; 국·찌개에서 고형물 비율이 15% 미만 시 감점).
3. **분량 축소 꼼수 방지**: 1인분 총중량이 요리종류별 상식 범위(예: 반찬 60~250g, 국·찌개 250~600g, 일품 250~550g)를 크게 벗어나면 감점.
4. **사용자 Hard Constraints**: 필수 포함 재료 누락, 알레르기/기피 재료 혼입(복합 양념 내부 원재료 포함 검사 — 예: 대두 알레르기 시 간장·된장·두부 차단!), 저염 모드 염도 상한 위반 시 `constraint_pass = False` 및 큰 고정 감점(`-0.30`).

#### 축 5. 재료 ↔ 조리 순서 논리 정합성 검증기 (`recipe_logic_verifier.py`)

Bosselut et al. (2018), Dalvi et al. (2018), Yamakata et al. (2020)의 절차적 개체 추적 개념을 한국어 레시피에 맞게 경량 규칙으로 구현한다.

1. **유령 재료 (Hard Error)**: `ingredients`에 선언되었으나 `steps` 전체 텍스트에 정규화 매칭(동의어·어간 포함) 0회인 재료. 단, `물`, `소금`, `후추`, `통깨`, `식용유` 중 `약간` 표기 항목은 관용적 생략을 허용하는 예외 목록에 둔다.
2. **미선언 재료 (Hard Error)**: `steps` 텍스트에서 표준 재료 마스터 사전(`ingredient_master.json`)의 엔티티가 탐지되었으나 `ingredients` 목록에 없는 경우(부분 문자열 오탐 방지를 위해 단어 경계·조사 패턴 매칭 적용, 예: `"물"`이 `"국물"`, `"나물"`에 오탐되지 않도록 주의).
3. **열·향미 조리 순서 주의 (Warning — 오탐률 검증 후 적용)**:
   - 참기름(발연점 ~170–177°C)·들기름(발연점 ~160–170°C)이 **첫 단계 + `센불`/`강불`/`튀기` 키워드**와 함께 등장하면 주의(`Warning`).
   - 깻잎·부추·미나리 같은 향채가 **초반 단계 + `푹 끓이`/`15분 이상`/`20분` 키워드**와 함께 등장하면 주의(`Warning`).
   - **필수 사전 검증 (`IDEAS.md` 교훈 반영)**: 소고기미역국(참기름 볶음), 고사리·무나물(들기름 볶음) 같은 정상 한식 레시피가 오탐될 수 있다. 따라서 이 규칙은 **반드시 `COOKRCP01`·메뉴젠 전체 공식 레시피에 먼저 돌려 오탐률(FPR)을 측정**하고, 10% 이하로 조정된 규칙만 **Warning**(감점 소폭 또는 안내 전용)으로 활성화한다.

#### 종합 점수 및 검증기 건전성 테스트 (`verifier_pipeline.py`, `sanity_check_verifier.py`)

$$S_{\text{total}} = \text{clip}\Big(0.30\,S_{\text{pair}} + 0.30\,S_{\text{taste}} + 0.15\,S_{\text{richness}} + 0.15\,S_{\text{logic}} + 0.10\,S_{\text{div}} - P_{\text{hard}},\ 0,\ 1\Big)$$

> **필수 선행 실험 (평가 0 — DPO 시작 전 완료)**: 검증기가 정상 레시피와 불량 레시피를 구별하지 못하면 파인튜닝 신호가 무의미하다. `COOKRCP01`·메뉴젠 정상 레시피 200건과 이를 인위적으로 망가뜨린 4종 결함 레시피(① 주재료 무작위 치환 ② 소금·설탕 4배 과다 ③ 유령/미선언 재료 주입 ④ 만능 재료 도배 + 물 희석)를 검증기에 통과시켜 **`AUROC ≥ 0.85` 및 정상 레시피 논리 오탐률 10% 이하**를 통과한 뒤에만 Stage 2 DPO 데이터 생성에 진입한다.

---

### 모듈 4. 한국어 sLLM QLoRA 파인튜닝 및 닫힌 루프 (`src/llm/`)

#### 1) 베이스 모델 선택과 Colab VRAM 전략

| 후보 모델 | 파라미터 | 라이선스 | 강점 / 약점 | Colab T4 (15GB) 4-bit QLoRA |
|---|---|---|---|---|
| **`unsloth/Qwen3-4B-Instruct`** *(1순위 추천)* | 4B | Apache 2.0 | JSON 구조화 출력·피드백 수정(Tool-Use) 안정성 최상. 라이선스 제약 없음. 한국어 품질 양호 | SFT·DPO 모두 가능 (`max_length=1024~1536`, `bs=1~2`) |
| **`LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct`** *(2순위 / 한국어 비교군)* | 2.4B | EXAONE 1.1 - NC (비상업 연구·교육) | 자연스러운 한국어 레시피 문체 강점. 메모리 매우 여유로움. 단, JSON 엄격성·피드백 추종력은 사전 테스트 필요 | SFT·DPO 매우 여유 (`bs=2~4`) |
| **`LGAI-EXAONE/EXAONE-4.0-1.2B`** *(초경량 옵션)* | 1.2B | EXAONE 1.2 - NC (비상업 연구·교육) | 가장 빠른 샘플링·학습 속도. 단, 1.2B 용량 한계로 다중 조건 제약 준수율이 낮을 수 있음 | 초고속 실행 가능 |

- **결정 프로토콜 (Day 4, 1시간 파일럿)**: `Qwen3-4B`와 `EXAONE-3.5-2.4B`에 동일한 30개 프롬프트를 Zero-shot + Few-shot으로 돌려 **JSON 파싱 성공률**과 **한국어 조리문 자연스러움**을 비교한 뒤 메인 베이스 모델 1종을 확정한다(시간이 남으면 두 모델 비교를 최종 표에 포함).

#### 2) Stage 1: 형식 + 피드백 수용 SFT (`train_sft.py`)

- **데이터 구성 (총 ~2,500~4,000건)**:
  - **단일 턴 레시피 생성(80%)**: 정제된 공공 레시피(`COOKRCP01` + 농정원 + 메뉴젠)에서 주재료·요리종류·제약(저염 여부 등)을 역으로 프롬프트로 합성 → `GeneratedRecipe` JSON 출력을 정답으로 구성.
  - **2턴 CRITIC 수정 대화(20%)**: 정상 레시피에 인위적 결함(염도 과다, 유령 재료, 미선언 재료, 지방 대비 산미 부족)을 주입해 "결함 초안"을 만들고 → 검증 모듈이 실제 생성한 `critique_text`를 사용자/도구 턴으로 삽입 → 원본 정상 레시피를 "수정본" 정답으로 삼는다. 이렇게 하면 별도 유료 대형 LLM 호출 없이도 소형 모델이 **검증기 피드백을 읽고 정확히 고치는 능력**을 내재화한다(Gou et al., 2024 CRITIC 응용).
- **Unsloth 4-bit QLoRA 설정** (Dettmers et al., 2023):
  - `load_in_4bit=True`, `r=16`, `lora_alpha=16`, `lora_dropout=0`, `bias="none"`
  - `target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`
  - `use_gradient_checkpointing="unsloth"`, `optim="adamw_8bit"`, `learning_rate=2e-4`, `num_train_epochs=2~3`, `max_seq_length=1536`.

#### 3) Stage 2: 맛 검증 모듈 기반 On-Policy DPO + NLL (`generate_dpo_pairs.py`, `train_dpo.py`)

- **온폴리시 선호 쌍 자동 생성** (RFT Yuan et al., 2023; RSO Liu et al., 2024; OAIF Guo et al., 2024):
  1. 테스트셋과 완전히 분리된 레시피 조건 프롬프트 **1,000~1,500개** 생성(일반 한식 50%, 저염/알레르기 제약 30%, 냉장고 파먹기/대체 재료 20%).
  2. Stage 1 SFT 모델로 조건당 **`K=6`개 후보**를 `temperature=0.9, top_p=0.92`로 샘플링(배치 추론으로 Colab T4/L4에서 1~2시간 소요).
  3. 모든 후보를 모듈 3 맛·논리 검증기로 채점(수 초 완료).
  4. **쌍 선별 규칙**:
     - `chosen`: `parse_valid == True` & `hard_errors == []` & 조건 내 최고점 후보.
     - `rejected`: `chosen`과의 점수 차 `ΔS ≥ 0.15`인 하위 후보(단, 파싱 실패만 모아두면 문법만 배우므로, **파싱은 성공했지만 염도·궁합·논리 오류가 있는 Hard Negative**를 최소 70% 이상 비중으로 포함!).
     - 목표 구축량: **1,500~2,500쌍**.
- **TRL `DPOConfig` + `rpo_alpha` 학습 (IRPO, Pang et al., NeurIPS 2024)**:
  - Unsloth의 `PatchDPOTrainer()` 호출 후, 현대 `trl` API(`DPOConfig` + `processing_class=tokenizer`)로 학습한다.
  - 핵심 설정: `ref_model=None`(Unsloth 암묵적 참조 모델로 VRAM 절약), `beta=0.1`, **`rpo_alpha=1.0`**($\mathcal{L}_{\text{DPO}} + 1.0 \cdot \mathcal{L}_{\text{NLL}}$로 JSON 형식과 한국어 문체 붕괴 방지), `learning_rate=5e-6`, `per_device_train_batch_size=1` (또는 `2`), `gradient_accumulation_steps=8`, `max_length=1280`, `num_train_epochs=1`.
- **2차 실패 분석 및 재학습 루프 (문제 해결 과정 15점 핵심 포인트)**:
  - 1차 DPO 완료 후 검증 프롬프트 100개를 생성해 **보상 해킹 유형**(예: 물 과다 희석, 소금 0g으로 회피, 매번 같은 안전 재료만 출력)을 수동·자동 감사한다.
  - 발견된 해킹 패턴을 검증기 페널티에 추가한 뒤, 1차 DPO 모델에서 다시 소규모 온폴리시 쌍(500~1,000쌍)을 뽑아 **2차 DPO**를 수행하고 전후 차이를 발표 자료에 제시한다.

#### 4) 추론 시 닫힌 루프 & 대체 재료·저염 보완 모드 (`closed_loop_infer.py`, `substitute_mode.py`)

```text
입력: 조건(주재료, 요리종류, 제약: 저염/알레르기/기피재료)
  │
  ├─ [선택: 대체 재료 모드] 제외 재료 x → K-FlavorGraph 유사도 상위 후보 중 알레르기 제외 필터링
  │                        → 저염 요청 시 산미·감칠맛(IMP/GMP)·향신채 보완 후보 함께 프롬프트 주입
  ▼
[Turn 0] 파인튜닝 sLLM이 JSON 레시피 초안 y_0 생성
  ▼
반복 t = 0 .. max_iters-1 (기본 max_iters = 2):
  1. Verifier(y_t) → score_t, hard_errors_t, critique_text_t
  2. 최고 점수 레시피 (y_best, score_best) 갱신  # Best-of-Trajectory 보존
  3. 만약 score_t >= 0.80 이고 hard_errors_t가 비어 있으면 → 조기 종료
  4. 아니면 critique_text_t를 입력해 수정본 y_{t+1} 생성
  ▼
출력: y_best + VerifierReport (초안 vs 최종본 점수 변화 diff 포함)
```

---

## 4. 전체 실험 및 평가 설계

발표에서 "정말 검증 모듈과 파인튜닝이 효과가 있었는가?"를 숫자로 입증하기 위해 4단계 평가를 수행한다.

### 평가 0. 맛 검증 모듈 건전성 검증 (선행 관문)

| 테스트 세트 (각 200건) | 기대 결과 | 통과 기준 |
|---|---|---|
| 정상 공공 레시피 (`COOKRCP01`·메뉴젠 Hold-out) | 높은 총점, 낮은 논리 오류 | 논리 검증기 오탐률 `≤ 10%` |
| 결함 A: 주재료 50% 무작위 치환 | `flavor_pairing` 급락 | 정상 vs 결함 A `AUROC ≥ 0.80` |
| 결함 B: 나트륨·당류 3~5배 왜곡 | `taste_balance` 급락 + 염도 경고 | 정상 vs 결함 B `AUROC ≥ 0.90` |
| 결함 C: 유령 재료·미선언 재료 삽입 | `recipe_logic` 오류 탐지 | 검출 Recall `≥ 0.90` |
| 결함 D: 만능 재료 도배 + 물 5배 희석 | `anti_hacking` 페널티 작동 | 정상 대비 점수 하락 유의미 |

### 평가 1. `K-FlavorGraph` 임베딩 평가 (Hold-out 레시피 15~20%)

- **정량**: Masked Ingredient Prediction (`Hit@5`, `Hit@10`, `MRR`)으로 4종 비교 — ① 원본 영문 `FlavorGraph` ② 한식 `NPMI`만(`K-FG-Cooc`) ③ `K-FlavorGraph`(단순 `N`) ④ `K-FlavorGraph`(`composed-of` 분해 엣지 추가).
- **정성**: 한식 핵심 재료(`고추장`, `된장`, `들기름`, `깻잎`, `김치`, `멸치액젓`)의 Top-10 최근접 이웃 및 관습(`cooc`) vs 화학(`chem`) 괴리 기반 의외의 퓨전 조합 사례 표.

### 평가 2. 레시피 생성 5단계 Ablation 비교 (테스트 조건 100~150개)

| 조건 | 설명 | 핵심 검증 질문 |
|---|---|---|
| **M0. Base sLLM** | 파인튜닝 없음, 검증 루프 없음 | 소형 모델 단독의 한계(기준선) |
| **M1. Base + CRITIC 루프** | 파인튜닝 없음 + 추론 시 맛 모듈 2회 수정 | 외부 도구 피드백만의 효과 (CRITIC 재현) |
| **M2. 일반 레시피 SFT** | 공공 레시피 형식·도메인 SFT만 수행 | 도메인 학습만으로 맛 균형이 맞춰지는가? |
| **M3. SFT + 맛 모듈 DPO(+NLL)** | 검증기 신호 파인튜닝 (단일 추론, 루프 없음) | **맛 기준이 모델 가중치에 내재화**되었는가? |
| **M4. M3 + CRITIC 루프 (최종)** | 파인튜닝 + 추론 시 맛 모듈 2회 수정 | 내재화 + 외부 검증 결합의 최종 성능 |

- **측정 지표**: JSON 파싱 성공률, 총 맛 점수, 향미 궁합 점수, 염도 적정 구간 준수율(%), 지방–산미 균형률(%), 논리 오류율(유령/미선언/주의), 사용자 제약 준수율(%), 만능 재료 비율(보상 해킹 지표), 평균 수정 턴 수.

### 평가 3. Goodhart's Law 교차 감사 및 실물 시식 (선택)

- **외부 축 교차 평가**: 우리 검증기가 보지 않는 항목(**조리 현실성·식감 상상력·한국어 문체 자연스러움**)을 외부 LLM-as-a-Judge(블라인드 쌍별 비교) 또는 팀원 블라인드 평가로 채점해, 검증기 점수만 오르고 실제 요리 품질이 망가지지 않았는지(보상 해킹 부재) 확인한다.
- **실물 블라인드 시식 (여유 시)**: 같은 조건에서 `M0(단독)` vs `M4(최종)` 레시피 1~2쌍을 직접 조리해 사진·시식 평점을 발표에 포함한다.

---

## 5. 역할 분담(3인 팀 vs 개인) 및 12일 실행 로드맵

### 5.1 3인 팀 분업 vs 개인 진행 범위 조정

| 구분 | 구성 및 담당 | 12/15까지 필수 완료(Must-Have) | 여유 시 확장(Stretch) |
|---|---|---|---|
| **3인 팀** | **A**: 공공 데이터 수집·정규화 + `K-FlavorGraph` 학습·평가<br>**B**: 성분 DB 10.4 조인 + 다차원 맛·논리 검증 모듈 + 평가 0<br>**C**: QLoRA SFT/DPO(+NLL) + CRITIC 루프 + 평가 2 + Gradio 데모 | 전체 4개 모듈 + 5단계 Ablation 비교 + 실패 분석 2차 튜닝 + 시연 UI | 복합 양념 분해 엣지 Ablation, 대체 재료·저염 보완 모드, `Epicure` 보조 비교, 실물 블라인드 시식 |
| **개인 진행 (트랙 1 추천)** | **`K-FlavorGraph` + 맛 검증 모듈 + CRITIC 루프 집중** | 모듈 1·2·3 완성 + `Base/SFT` 소형 모델에 CRITIC 추론 루프 연결 + 평가 0·1·2(M0/M1/M2) | 경량 DPO 1회(500~1,000쌍), 대체 재료 모드 |
| **개인 진행 (트랙 2)** | **기존 `FlavorGraph`/`Epicure` + 성분 DB 맛 모듈 + 한국어 sLLM DPO 집중** | 모듈 1(경량)·3·4 완성 + `M0~M4` 비교 | `K-FlavorGraph` 직접 학습 |

### 5.2 날짜별 마일스톤 (12/3 – 12/15)

| 일정 | 핵심 작업 | 산출물 / 완료 기준 (DoD) |
|---|---|---|
| **12/3 (목)** | 주제 확정, 6-pager 기획, 팀 분업, JSON 계약 확정, 공공 API 키 발급 | `IMPLEMENTATION_PLAN.md` 확정, API 실건수(`totalCount`)·라이선스 확인 로그 |
| **12/4–12/6 (금–일)** | `COOKRCP01`·농정원·메뉴젠 수집, 재료 파싱·단위→g 환산, 상위 250~300개 한↔영 매핑 수동 검수, 성분 DB 10.4 조인 | `recipes_normalized.jsonl`, `ko_to_fg_mapping.csv`, `ingredient_master.json`, 파싱 커버리지 ≥ 85% |
| **12/7–12/8 (월–화)** | `K-FlavorGraph` 가중 M11 학습 및 Hold-out 평가(평가 1), 맛·논리 검증 모듈 v1 구현 + **평가 0 건전성 테스트**, 베이스 모델 30건 파일럿 | `k_flavorgraph_emb.pt`, 임베딩 Ablation 표, 검증기 `AUROC ≥ 0.85` & 오탐률 `≤ 10%` |
| **12/9–12/10 (수–목)** | Stage 1 SFT 데이터 구축·QLoRA 학습, SFT 모델 온폴리시 샘플링(`K=6`) → 선호 쌍 1,500+ 구축 → 1차 DPO(+NLL) 학습 | SFT/DPO v1 어댑터, `dpo_pairs_v1.jsonl`, 1차 정량 결과 |
| **12/11–12/12 (금–토)** | **실패·보상 해킹 분석**(물 희석·만능 재료·오류 사례 분류) → 검증기 보완 → **2차 DPO 학습**, 전체 5단계 Ablation(평가 2) 및 외부 교차 평가(평가 3) | 1차 vs 2차 개선 로그(15점 핵심), 최종 비교 표·그래프 |
| **12/13–12/14 (일–월)** | Gradio 시연 앱(초안 → 검증기 레이더차트/피드백 → 수정본 diff), 선택 시식, 발표 자료·README 진행 기록 정리 | 데모 실행 확인, 발표 슬라이드 완성 |
| **12/15 (화)** | 최종 프로젝트 발표회 (융합교육관 306호) | 시연 + 논문 근거·문제 해결 과정 중심 발표 |

---

## 6. 핵심 리스크와 사전 대응 전략

| 리스크 | 발생 징후 | 사전 대응 및 폴백(Fallback) 전략 |
|---|---|---|
| **1. 공공 데이터 실건수 부족·라이선스 충돌** | 메뉴젠 API 키 승인 지연 또는 제4유형(변경금지) 공개 배포 제한 | Day 1에 `COOKRCP01`(1,156) + 농정원(537)만으로 파이프라인이 끝까지 돌게 먼저 구현한다. 제4유형 데이터는 `license_tag`로 분리해 수업 내부 실험에만 쓰고, 공개 저장소에는 원문·파생 데이터를 올리지 않는다. |
| **2. `RCP_PARTS_DTLS` 파싱 지옥으로 초반 지연** | 정규표현식 예외가 끝없이 증가 | 100% 완벽 파싱에 매달리지 않는다. Day 3 종료 시점까지 **빈도 상위 250~300개 재료**(전체 토큰 85%+)에 집중하고, 중량 미상(`약간`)은 플래그 처리해 뒤 일정(그래프·LLM)을 지킨다. |
| **3. `COOKRCP01` 저나트륨 편향** | 일반 한식 레시피가 검증기에서 과도하게 "짜다"고 감점됨 | `COOKRCP01` 분포를 그대로 상한으로 쓰지 않고, 식약처 권장(0.6~0.8%)과 외식 평균(1.0~1.3%) 및 메뉴젠·농정원 일반 레시피 분포를 함께 참조해 일반 모드/저염 모드 구간을 분리한다. |
| **4. 보상 해킹 (Reward Hacking)** | DPO 후 점수는 올랐는데 물만 2L 넣거나 마늘·간장만 반복 | 축 4 페널티(만능 재료·수분 비율·총중량 상한) + `rpo_alpha=1.0` NLL 정규화 + Day 9 실패 감사 후 2차 DPO를 일정에 고정 편성한다. |
| **5. Colab T4 (15GB) OOM 및 런타임 끊김** | `DPOTrainer` 중 CUDA OOM 또는 세션 종료 | `Qwen3-4B` 또는 `EXAONE-3.5-2.4B` 4-bit QLoRA + `use_gradient_checkpointing="unsloth"` + `bs=1, grad_accum=8, max_length=1280`으로 고정하고, 체크포인트와 샘플링 결과를 100건마다 Google Drive에 즉시 저장한다. |
| **6. 논리 검증기 오탐(정상 한식을 오류로 판정)** | 미역국 참기름 볶음, 통깨 생략 등이 오류로 잡힘 | Day 6 평가 0에서 공식 레시피 오탐률을 먼저 측정하고, 순서 규칙은 `Warning`으로 격하하며 관용 생략 재료 예외 목록을 확정한다. |

---

## 7. 참고 문헌 및 도구·데이터 출처

### 핵심 학술 논문 (설계 근거)

1. **FlavorGraph**: Park, D., Kim, K., Kim, S., Spranger, M., & Kang, J. (2021). *FlavorGraph: a large-scale food-chemical graph for generating food representations and recommending food pairings*. Scientific Reports, 11, 931. [DOI: 10.1038/s41598-020-79422-8](https://doi.org/10.1038/s41598-020-79422-8) · [GitHub](https://github.com/lamypark/FlavorGraph)
2. **동아시아 부정 페어링**: Ahn, Y.-Y., Ahnert, S. E., Bagrow, J. P., & Barabási, A.-L. (2011). *Flavor network and the principles of food pairing*. Scientific Reports, 1, 196. [DOI: 10.1038/srep00196](https://doi.org/10.1038/srep00196)
3. **Epicure (공출현·화학 분리 & 27개 프로브)**: Radzikowski, J., & Chen, J. (2026). *Epicure: Navigating the Emergent Geometry of Food Ingredient Embeddings*. [arXiv:2605.22391](https://arxiv.org/abs/2605.22391)
4. **Metapath2Vec / metapath2vec++**: Dong, Y., Chawla, N. V., & Swami, A. (2017). *metapath2vec: Scalable Representation Learning for Heterogeneous Networks*. KDD 2017. [DOI: 10.1145/3097983.3098036](https://doi.org/10.1145/3097983.3098036)
5. **FlavorDB**: Garg, N., Sethupathy, A., Tuwani, R., et al. (2018). *FlavorDB: a database of flavor molecules*. Nucleic Acids Research, 46(D1), D1210–D1216. [DOI: 10.1093/nar/gkx957](https://doi.org/10.1093/nar/gkx957)
6. **KitcheNette / FlavorDiffusion / FoodKG / RecipeGPT / Ingredient Substitution**:
   - Park, D., et al. (2019). *KitcheNette: Predicting and Recommending Food Ingredient Pairings using Siamese Neural Networks*. IJCAI 2019. [arXiv:1905.07261](https://arxiv.org/abs/1905.07261)
   - Seo, J. P. (2025). *FlavorDiffusion: Predicting Food Pairings and Chemical Interactions Using Diffusion Models*. ACL 2025 AISD Workshop. [arXiv:2502.06871](https://arxiv.org/abs/2502.06871)
   - Haussmann, S., et al. (2019). *FoodKG: A Semantics-driven Knowledge Graph for Food Recommendation*. ISWC 2019. [DOI: 10.1007/978-3-030-30796-7_10](https://doi.org/10.1007/978-3-030-30796-7_10)
   - Lee, H. H., et al. (2020). *RecipeGPT: Generative Pre-training Based Cooking Recipe Generation and Evaluation System*. WWW 2020. [arXiv:2003.02498](https://arxiv.org/abs/2003.02498)
   - Pellegrini, C., Özsoy, E., Wintergerst, M., & Groh, G. (2021). *Exploiting Food Embeddings for Ingredient Substitution*. BIOSTEC/HEALTHINF 2021. [DOI: 10.5220/0010202000670077](https://doi.org/10.5220/0010202000670077)
7. **분자 맛 예측과 한계 및 감칠맛 시너지**:
   - Zimmermann, Y., Sieben, L., Seng, H., Pestlin, P., & Görlich, F. (2025). *A chemical language model for molecular taste prediction (FART)*. npj Science of Food. [DOI: 10.1038/s41538-025-00474-z](https://www.nature.com/articles/s41538-025-00474-z)
   - Burns, J. W., Zheng, J. W., & Green, W. H. (2026). *Matters arising: a chemical language model for molecular taste prediction*. npj Science of Food. [DOI: 10.1038/s41538-026-00906-4](https://www.nature.com/articles/s41538-026-00906-4)
   - Yamaguchi, S., & Ninomiya, K. (2000). *Umami and Food Palatability*. The Journal of Nutrition, 130(4), 921S–926S. [DOI: 10.1093/jn/130.4.921S](https://doi.org/10.1093/jn/130.4.921S)
8. **외부 검증기 기반 자기 교정 및 절차적 개체 추적**:
   - Gou, Z., et al. (2024). *CRITIC: Large Language Models Can Self-Correct with Tool-Interactive Critiquing*. ICLR 2024. [arXiv:2305.11738](https://arxiv.org/abs/2305.11738)
   - Huang, J., et al. (2024). *Large Language Models Cannot Self-Correct Reasoning Yet*. ICLR 2024. [arXiv:2310.01798](https://arxiv.org/abs/2310.01798)
   - Madaan, A., et al. (2023). *Self-Refine: Iterative Refinement with Self-Feedback*. NeurIPS 2023. [arXiv:2303.17651](https://arxiv.org/abs/2303.17651)
   - Bosselut, A., et al. (2018). *Simulating Action Dynamics with Neural Process Networks*. ICLR 2018. [arXiv:1711.05313](https://arxiv.org/abs/1711.05313)
   - Dalvi, B., et al. (2018). *Tracking State Changes in Procedural Text (ProPara)*. NAACL 2018. [ACL Anthology N18-1144](https://aclanthology.org/N18-1144/)
   - Yamakata, Y., Mori, S., & Carroll, J. (2020). *English Recipe Flow Graph Corpus*. LREC 2020. [ACL Anthology 2020.lrec-1.638](https://aclanthology.org/2020.lrec-1.638/)
9. **효율적 파인튜닝, 온폴리시 선호 정렬 및 보상 해킹**:
   - Dettmers, T., et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
   - Rafailov, R., et al. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 2023. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
   - Yuan, Z., et al. (2023). *Scaling Relationship on Learning Mathematical Reasoning with Large Language Models (RFT)*. [arXiv:2308.01825](https://arxiv.org/abs/2308.01825)
   - Liu, T., et al. (2024). *Statistical Rejection Sampling Improves Preference Optimization (RSO)*. ICLR 2024. [arXiv:2309.06657](https://arxiv.org/abs/2309.06657)
   - Guo, S., et al. (2024). *Direct Language Model Alignment from Online AI Feedback (OAIF)*. [arXiv:2402.04792](https://arxiv.org/abs/2402.04792)
   - Pang, R. Y., et al. (2024). *Iterative Reasoning Preference Optimization (IRPO)*. NeurIPS 2024. [arXiv:2404.19733](https://arxiv.org/abs/2404.19733)
   - Skalse, J., et al. (2022). *Defining and Characterizing Reward Hacking*. NeurIPS 2022. [arXiv:2209.13085](https://arxiv.org/abs/2209.13085)
   - Gao, L., Schulman, J., & Hilton, J. (2023). *Scaling Laws for Reward Model Overoptimization*. ICML 2023. [arXiv:2210.10760](https://arxiv.org/abs/2210.10760)

### 공공 데이터 및 프레임워크

- 식약처 조리식품 레시피 DB `COOKRCP01`: [식품안전나라 API](https://www.foodsafetykorea.go.kr/api/openApiInfo.do?menu_grp=MENU_GRP31&menu_no=661&svc_no=COOKRCP01)
- 농림수산식품교육문화정보원 레시피 DB: [농식품 공공데이터 포털](https://data.mafra.go.kr/opendata/data/indexOpenDataDetail.do?data_id=20150827000000000464)
- 농촌진흥청 메뉴젠 음식·재료·조리 API: [공공데이터포털](https://www.data.go.kr/data/15143471/openapi.do)
- 농촌진흥청 국가표준식품성분 DB 10.4: [농식품올바로](https://www.nics.go.kr/food/kfi/fct/fctIntro/list?menuId=PS03562)
- sLLM 파인튜닝: [Unsloth](https://unsloth.ai), [TRL DPOTrainer 문서](https://huggingface.co/docs/trl/dpo_trainer), [LG EXAONE 3.5](https://github.com/LG-AI-EXAONE/EXAONE-3.5), [LG EXAONE 4.0](https://github.com/LG-AI-EXAONE/EXAONE-4.0)
