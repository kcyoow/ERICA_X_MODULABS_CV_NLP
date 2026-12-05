# K-FlavorGraph 구현 설계서 — 맛 검증 모듈 기반 한국어 레시피 LLM

> **이전 방향 문서 (12/3, 지금은 쓰지 않음)**: 최종 주제는 12/6에 [FIVE_TASTE_PLAN.md](FIVE_TASTE_PLAN.md)로 정했다. 궁합 임베딩(`Epicure`·`K-FlavorGraph`), 파인튜닝(SFT·DPO), 다차원 검증 모듈은 쓰지 않는다. 모듈 1의 계량 환산표(국립식량과학원 값)만 최종 계획서에서 가져다 쓴다.

> [IDEAS.md](IDEAS.md)의 **후보 4**를 12일 일정(12/3–12/15) 안에 실제 구현·검증하기 위한 상세 설계 문서다. 핵심 설계 결정마다 근거 논문과 데이터·라이브러리 검증 사실을 함께 정리해 기술적 타당성과 구현 확신도를 높였다. 프로젝트 평가 기준(총 40점, 문제 해결 과정 및 고민 15점)은 [README.md](../README.md)를 따른다.
>
> **12/3 잠정 결정 — 궁합 임베딩은 `Epicure` 기본**: 향미 궁합은 공개된 `Epicure` 임베딩(CC BY 4.0)을 기본으로 쓰고, 한국 공공 레시피로 만든 NPMI를 비교 기준선으로 둔다. `K-FlavorGraph` 직접 학습은 12/8 평가 1에서 Epicure가 한식 레시피에 맞지 않을 때만 한다. 이 결정은 평가 1 결과를 보고 다시 정하며, 학습 경로(모듈 2의 1–4절)는 지우지 않고 조건부로 남겨 둔다.

---

## 1. 시스템 개요 및 논문 기반 설계 근거

### 1.1 핵심 목표

한국어 공공 레시피 데이터와 공개 향미 임베딩(기본 `Epicure`, 조건부로 `FlavorGraph`를 한국어로 확장한 `K-FlavorGraph`)으로 **향미 궁합 점수**를 만들고, 성분 DB 기반 **다차원 맛·논리 검증 모듈**을 구축한다. 이 결정론적 검증 모듈을 두 곳에 동시에 활용한다.

1. **학습 신호(Training Signal)**: 한국어 소형 LLM(`Qwen3` / `EXAONE`)이 생성한 후보 레시피를 자동 채점해 온폴리시 선호 쌍(`chosen` / `rejected`)을 만들고, 4-bit QLoRA 기반 **SFT + DPO**(+NLL 보조 항)로 파인튜닝한다.
2. **추론 시 닫힌 루프(Closed-Loop Critique)**: 생성된 레시피를 검증 모듈이 정량 채점하고 구조화 비평을 돌려주면, 모델이 레시피를 수정하는 `생성 → 검증 → 수정` 루프를 실행한다.

```mermaid
flowchart LR
    A["한국어 공공 레시피 + Epicure · FlavorGraph"] --> B["모듈 1: 정규화 · 계량 환산 · 한영 매핑"]
    B --> C["모듈 2: 궁합 임베딩 (Epicure 기본 + 한국어 NPMI, K-FlavorGraph는 조건부)"]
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
| **1) 공출현과 화학 유사도의 분리** | Ahn et al. (2011, *Scientific Reports*), Epicure (Radzikowski & Chen, 2026) | 북미·서유럽 레시피는 향미 화합물을 많이 공유하는 재료 쌍을 쓰는 경향(Positive Pairing)이 있고, **동아시아 레시피는 반대로 공유가 적은 쌍을 쓰는 경향**(Negative Pairing)이 있다. 이 분석의 동아시아 데이터에는 한국 레시피 사이트(menupan.com)가 들어 있다. 다만 이 경향은 자주 쓰는 소수 재료(소고기·생강·돼지고기·고추·닭고기·양파 등)가 만든 것이라, 동아시아는 5개 재료만 빼도 유의성이 사라진다. Epicure는 공출현(`cooc`)과 화학(`chem`)을 별도 모델로 분리해 27개 감각·영양 방향을 검증했다. | "공유 화합물 많음 = 무조건 좋음"으로 채점하지 않는다. 위 경향은 채점 규칙이 아니라 **한식 공출현**(`cooc`)과 **화학 유사도**(`chem`)를 따로 계산하는 근거로만 쓰고, 두 값의 차이로 관습 궁합과 퓨전 새로움을 구분한다. 기본 구현은 `Epicure-Chem`(화학)과 한국어 NPMI·`Epicure-Cooc`(관습)을 쓴다. |
| **2) 허브 매개 이종 그래프 임베딩 (`M11`)** | FlavorGraph (Park et al., 2021, *Scientific Reports*), Metapath2Vec (Dong et al., KDD 2017), FlavorDB (Garg et al., *NAR* 2018) | 화학 DB에 없는 비허브 재료(`N`)도 공출현하는 허브 재료(`H`, 416개)를 다리 삼아 화합물(`C`, 향미 1,561개 + 약물 84개) 정보를 전달받는 `M11` 메타패스(`CHC+CHNHC+NHCHN`)와 CACTVS 881차원 지문 예측(CSP)이 유효하다. 원본 구현의 메타패스 워크는 이웃을 균일하게 고른다(NPMI는 엣지를 고르는 기준으로만 쓰인다). | (조건부: 평가 1에서 Epicure가 한식에 맞지 않을 때) `고추장`·`된장`·`깻잎` 등 한식 고유 `N` 노드를 한국어 레시피 NPMI 엣지와 `H` 앵커(`마늘`·`생강`·`대두`·`쌀`·`멸치`·`참깨`·`다시마`)로 연결해 PyTorch 2.x에서 재학습한다. 원본과 같은 균일 워크와 NPMI 가중 워크(Epicure-Cooc 방식)를 둘 다 돌려 비교한다. |
| **3) `FartDB` 대신 성분 DB 기반 5미·염도 계산** | FART (Zimmermann et al., *npj Science of Food* 2025) & **Matters Arising 반론** (Burns et al., *npj Science of Food* 2026)과 원저자 답변 (Zimmermann et al., 2026), Yamaguchi & Ninomiya (2000, *J. Nutr.*) | Burns et al. (2026)은 FART/FartDB의 학습·평가 데이터 누수, 데이터 정리·라벨 선택 문제를 지적하고 단순 기준선이 FART보다 낫다고 보고했다. 원저자는 같은 날 답변에서 pKa 기반 신맛 분자가 잡음원 중 하나임을 인정하면서도, 표준화를 고쳐도 성능 변화는 작다고 반박했다. 또한 FartDB는 짠맛을 제외했고 `FlavorDB` 유래 분자의 감칠맛이 0건이다. 반면 감칠맛은 **글루탐산과 5'-핵산(IMP·GMP)의 승수 시너지**로 나타난다. | 짠맛·염도(%)·단맛·지방은 **국가표준식품성분 DB 10.4** 정량 함량 × 중량(g)으로 계산한다. 감칠맛은 총 글루탐산 근사 + IMP/GMP 공존 시너지 플래그를 쓰되, 총 글루탐산 ≠ 유리 글루탐산 한계를 리포트에 명시한다. |
| **4) 외부 결정론적 검증기 기반 닫힌 루프** | Huang et al. (ICLR 2024), **CRITIC** (Gou et al., ICLR 2024), Self-Refine (Madaan et al., NeurIPS 2023, 대조 사례) | Huang et al. (2024)은 외부 피드백 없는 LLM의 **내재적 자기 교정**(Intrinsic Self-Correction)이 추론 성능을 오히려 떨어뜨릴 수 있음을 보였다. CRITIC (2024)은 검색·코드 실행 같은 **외부 도구로 확인한 비평**을 주면 여러 과제에서 성능이 꾸준히 오른다고 보고하며 외부 피드백의 중요성을 강조했다. Self-Refine (2023)은 외부 도구 없이 자기 피드백만으로도 나아지는 과제가 있음을 보인 대조 사례다. | LLM에게 스스로 "맛있니?"라고 묻지 않고, 코드·그래프·성분 DB로 결정론적 채점 후 구체적 수치 피드백(*"염도 1.6%, 볶음 기준 초과"*)을 돌려주는 CRITIC 루프를 구성한다. |
| **5) 재료–조리 단계 개체 추적 검증** | Neural Process Networks (Bosselut et al., ICLR 2018), ProPara (Dalvi et al., NAACL 2018), Recipe Flow Graph (Yamakata et al., LREC 2020) | 절차적 텍스트(레시피)는 재료의 생성·변환·소모 상태를 추적해야 조리 논리 오류를 잡을 수 있다. | 재료표와 조리 단계 텍스트 사이의 개체 매칭으로 **유령 재료**(미사용)·**미선언 재료**를 결정론적으로 검사한다. 모든 규칙은 공식 레시피에서 오탐률을 먼저 재고 적용하며, 저발연점 기름·향채 가열 시점 규칙은 **주의(Warning)** 등급으로만 쓴다. |
| **6) 온폴리시 DPO+NLL 및 보상 해킹 방어** | QLoRA (Dettmers et al., NeurIPS 2023), DPO (Rafailov et al., NeurIPS 2023), RFT (Yuan et al., 2023), RSO (Liu et al., ICLR 2024), OAIF (Guo et al., 2024), **IRPO** (Pang et al., NeurIPS 2024), Skalse et al. (NeurIPS 2022), Gao et al. (ICML 2023) | 오프라인 정적 DPO는 분포 이동에 취약하므로 현재 정책에서 직접 뽑은 온폴리시 리젝션 샘플링이 효과적이다. IRPO는 DPO 손실에 **승자 응답 NLL 항**을 더하는 것이 결정적이었다고 보고했다(추론 과제). 또한 대리 보상을 지나치게 최적화하면 실제 품질이 떨어질 수 있고(Gao et al., Goodhart's Law), 일반적인 정책 집합에서는 해킹이 불가능한 대리 보상이 사실상 상수뿐이다(Skalse et al.). | Stage 1 SFT 모델에서 조건당 후보 6개를 샘플링해 검증기로 선호 쌍을 구축하고, TRL `DPOConfig(loss_type=["sigmoid", "sft"], loss_weights=[1.0, 1.0], beta=0.1)`로 학습한다(NLL 항 포함. 예전 `rpo_alpha`는 TRL에서 폐기됨). 만능 재료 페널티·제약 위반 감점·실패 분석으로 보상 해킹을 줄이고, 검증기가 보지 않는 축은 블라인드 비교로 따로 확인한다. |

> **신뢰도 구분 원칙**: 위 표의 논문은 모두 1차 출처(DOI/arXiv/학회지)로 확인했다. 반면 한국어 레시피의 **총 글루탐산 기반 감칠맛 근사**, **조리 증발 미반영 염도 추정**, **매운맛 원재료 사전 가중치**는 물리 센서나 화학 정량 분석을 대체하는 소프트웨어 근사이므로, 검증기 출력과 발표 자료에 항목별 신뢰도 등급(`높음` / `보통` / `낮음-근사`)을 함께 표기한다.

---

## 2. 저장소 구조 및 모듈 간 데이터 계약

3인 팀 병렬 개발이나 개인 단계별 개발에서 병목을 없애려면 **12/4까지 파일 경로와 JSON 스키마를 먼저 고정**해야 한다.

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
│   ├── raw/                         # 원본 수집 파일 (Git 미추적: COOKRCP01, 농정원, 메뉴젠, Epicure 가중치, FlavorGraph CSV, 성분 DB)
│   ├── dictionaries/
│   │   ├── unit_to_gram.json        # 한국어 계량 단위 → g 환산 사전
│   │   ├── ingredient_synonyms.json # 동의어·조리상태 정규화 사전
│   │   ├── ko_to_fg_mapping.csv     # 한국어 표준 재료 ↔ Epicure 어휘 / FlavorGraph node_id·H/N 수동 검수 매핑표
│   │   ├── composed_seasonings.json # 복합 양념 원재료 분해 가중치 (Ablation용)
│   │   ├── taste_lexicon.json       # 산미·매운맛·IMP/GMP 시너지·저발연점 기름/향채 사전
│   │   └── stop_ingredients.json    # 만능 재료(범용 조미료) 및 유령 재료 예외 목록
│   └── processed/
│       ├── recipes_normalized.jsonl # 정규화된 한국어 레시피 전체 (train / val / test 분할)
│       ├── ingredient_master.json   # 표준 재료 마스터 DB (그래프 ID + 성분 DB 코드 통합)
│       ├── k_flavorgraph_edges.csv  # 병합된 이종 그래프 엣지
│       ├── k_flavorgraph_emb.pt     # (조건부) 학습된 300차원 임베딩 (입력·출력 벡터, cooc / full / composed)
│       ├── sft_dataset.jsonl        # Stage 1 SFT 학습 데이터
│       └── dpo_pairs_v1.jsonl       # Stage 2 온폴리시 DPO 선호 쌍
├── src/
│   ├── data/
│   │   ├── fetch_public_apis.py     # COOKRCP01, 농정원, 메뉴젠 등 수집 + totalCount/중복 로깅
│   │   ├── parse_ingredients.py     # RCP_PARTS_DTLS 파싱, 단위→g 환산, 재료명 정규화
│   │   ├── map_flavorgraph.py       # FlavorGraph CSV 조인, H/N 분류, 성분 DB 10.4 매칭
│   │   └── split_dataset.py         # 요리명 유사도 기반 누수 방지 train/val/test 분할
│   ├── graph/
│   │   ├── load_epicure.py          # Epicure 가중치 로드·최근접 이웃·유사도 (CC BY 4.0, 기본 경로)
│   │   ├── build_npmi_graph.py      # 한국어 NPMI 계산(기준선·보정), 영문 엣지 병합, 복합 양념 분해 옵션
│   │   ├── metapath_walker.py       # (조건부) M11 메타패스 워크 (원본 균일 / NPMI 가중 옵션, 원본 walkers.py 기반)
│   │   ├── train_embeddings.py      # (조건부) PyTorch 2.x Heterogeneous Skip-Gram (+ 선택적 CSP)
│   │   └── eval_embeddings.py       # Hold-out Masked Ingredient Prediction (Hit@5/10, MRR)
│   ├── verifier/
│   │   ├── pairing_scorer.py        # 축 1: Epicure(기본)·K-FlavorGraph 궁합 + 관습 대비 화학 퓨전 지수
│   │   ├── taste_balance.py         # 축 2: 성분 DB 10.4 기반 5미 근사 + 요리종류별 염도(%)
│   │   ├── richness_spice.py        # 축 3: 지방 대비 산미/향신채 균형 + 매운맛(6번째 축)
│   │   ├── anti_hacking.py          # 축 4: 만능 재료 편중 페널티 + 사용자 제약 Hard Check
│   │   ├── recipe_logic_verifier.py # 축 5: 유령/미선언 재료 + 순서 주의(Warning) 검사
│   │   └── verifier_pipeline.py     # 종합 점수 산출 + CRITIC용 한국어 구조화 피드백 생성
│   ├── llm/
│   │   ├── prompts.py               # 시스템/생성/CRITIC 수정 프롬프트 및 JSON 스키마
│   │   ├── train_sft.py             # Unsloth 4-bit QLoRA SFTTrainer
│   │   ├── generate_dpo_pairs.py    # SFT 모델 다중 샘플링 → 검증기 채점 → chosen/rejected 추출
│   │   ├── train_dpo.py             # TRL DPOTrainer + DPOConfig(loss_type=[sigmoid, sft])
│   │   ├── closed_loop_infer.py     # Generate → Verify → Refine 추론 루프 (Best-of-Trajectory)
│   │   └── substitute_mode.py       # 확장: 대체 재료 추천 + 저염/알레르기 맛 보완
│   └── eval/
│       ├── sanity_check_verifier.py # 평가 0: 정상 vs 인위적 결함 레시피 AUROC·오탐률 검증
│       └── run_benchmark.py         # 평가 2: 5종 모델/루프 조건 정량 비교표 자동 생성
├── notebooks/                       # Colab 실행용 얇은 래퍼 노트북 (src/ 모듈 호출)
└── app/
    └── demo_gradio.py               # 시연용 UI (조건 입력 → 초안/검증 레이더차트/수정본 비교)
```

> `data/raw/`·`data/processed/`와 학습 산출물(어댑터·체크포인트)은 모두 `.gitignore`에 넣는다. 메뉴젠(공공누리 제4유형, 변경금지)에서 나온 파생 데이터와 그 데이터로 학습한 어댑터는 공개 저장소에 올리지 않는다.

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
  "servings": null,
  "ingredients": [
    {
      "raw_text": "배추김치 200g",
      "canonical_name": "김치",
      "role": "main",
      "amount_g": 200.0,
      "amount_source": "explicit_g",
      "fg_node_id": "cabbage_kimchi",
      "epicure_name": "kimchi",
      "fct_food_code": "D000123"
    },
    {
      "raw_text": "다진 마늘 1큰술",
      "canonical_name": "마늘",
      "role": "seasoning",
      "amount_g": 11.3,
      "amount_source": "volume_converted",
      "fg_node_id": "garlic",
      "epicure_name": "garlic",
      "fct_food_code": "D000456"
    }
  ],
  "steps": [
    "냄비에 참기름을 두르고 돼지고기와 김치를 중불에서 3분간 볶는다.",
    "물 400ml를 붓고 끓어오르면 두부와 다진 마늘을 넣어 10분간 더 끓인다."
  ],
  "official_nutrition": {
    "basis": "per_serving",
    "weight_g": null,
    "sodium_mg": 720.0,
    "fat_g": 11.2,
    "carb_g": 14.5,
    "protein_g": 18.0
  }
}
```

- `amount_source`: `explicit_g`(원문에 g·ml), `volume_converted`(큰술·컵 등을 밀도표로 환산), `unit_estimated`(개·쪽 등 개체 단위 표준 중량), `default_small`(`약간`·`적당량` 기본값). 염도 불확실성은 `explicit_g`가 아닌 항목의 비중으로 추적한다.
- `COOKRCP01`에는 인분 필드가 없고 영양 값(`INFO_*`)은 1인분 기준이다. `INFO_WGT`(중량)는 비어 있는 경우가 많다. 재료 문자열에 `[1인분]`처럼 적혀 있으면 그 값을 쓰고, 없으면 `servings`를 `null`로 둔다.

#### (2) `IngredientMaster` (모듈 1 → 모듈 2·3 공통 재료 마스터)

```json
{
  "canonical_name": "국간장",
  "synonyms": ["조선간장", "집간장", "재래간장"],
  "fg_node_id": "soy_sauce",
  "fg_node_type": "N",
  "epicure_name": "soy_sauce",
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
    {"name": "국간장", "amount_g": 9, "unit_display": "1.5작은술", "role": "seasoning"},
    {"name": "마늘", "amount_g": 9, "unit_display": "다진 마늘 2작은술", "role": "seasoning"},
    {"name": "레몬즙", "amount_g": 5, "unit_display": "1작은술", "role": "seasoning"},
    {"name": "물", "amount_g": 30, "unit_display": "2큰술", "role": "broth"}
  ],
  "steps": [
    "표고버섯은 밑동을 제거하고 0.5cm 두께로 썰고, 깻잎은 굵게 채 썬다.",
    "팬을 중불로 달군 뒤 물 2큰술과 마늘, 표고버섯을 넣어 숨이 죽을 때까지 3분간 볶는다.",
    "국간장을 넣어 간을 맞춘 뒤 불을 끄고 깻잎, 들기름, 레몬즙을 넣어 잔열로 버무린다."
  ]
}
```

> 물·육수도 재료로 적는다. 염도 계산의 분모(총중량)에 들어가고, 빠지면 축 5의 미선언 재료 검사에 걸린다.

#### (4) `VerifierReport` (모듈 3 출력 → DPO 채점 & CRITIC 수정 입력)

```json
{
  "parse_valid": true,
  "total_score": 0.88,
  "subscores": {
    "flavor_pairing": {"score": 0.86, "fusion_index": 0.24, "fusion_pairs_covered": 0.07, "confidence": "medium"},
    "taste_balance": {
      "score": 0.82,
      "est_salinity_pct": 0.92,
      "salinity_basis": "total_weight",
      "target_salinity_max": 1.0,
      "sugar_g": 2.4,
      "umami_synergy": true,
      "confidence": {"salt": "medium", "sugar": "medium", "umami": "low", "sour_bitter": "low"}
    },
    "richness_spice": {"score": 0.88, "fat_pct": 5.0, "spice_index": 0.12, "confidence": "medium"},
    "anti_hacking": {"score": 0.90, "stop_ingredient_ratio": 0.43, "constraint_pass": true},
    "recipe_logic": {"score": 1.00, "ghost_ingredients": [], "undeclared_ingredients": [], "warnings": []}
  },
  "hard_errors": [],
  "warnings": [],
  "critique_text": "모든 핵심 제약과 맛 균형 기준을 충족합니다. 감칠맛(표고버섯 GMP + 간장 글루탐산)과 들기름·깻잎 마무리 시점이 적절합니다."
}
```

> 총점 예시는 아래 종합 점수 공식으로 계산한 값이다: 0.30×0.86 + 0.30×0.82 + 0.15×0.88 + 0.15×1.00 + 0.10×0.90 = 0.876 → 0.88. 염도 0.92%는 국간장 9g(나트륨 8,500mg/100g 가정)과 채소의 나트륨을 합한 식염 약 1.97g을 총중량 213g으로 나눈 값이다. 예시에서 FlavorGraph 기준으로 화학 정보가 있는 쌍은 레몬즙을 `lemon`(H)으로 근사했을 때의 마늘–레몬 1쌍(물을 뺀 15쌍 중)뿐이라 `fusion_pairs_covered`가 0.07이다(`lemon_juice`는 `N` 노드).

---

## 3. 모듈별 상세 구현 설계

### 모듈 1. 한국어 레시피·성분 데이터 수집 및 정규화 (`src/data/`)

#### 1) 수집 우선순위와 라이선스 분리

`IDEAS.md`에서 확인된 무료 공공 데이터를 **신뢰도·정형성·공공누리 유형**에 따라 2개 계층으로 분리 관리한다.

| 계층 | 데이터셋 | 추정 규모 | 핵심 장점 | 이용 조건 및 취급 주의 |
|---|---|---|---|---|
| **Core (필수)** | 식약처 `COOKRCP01` | 1,156건 (확인됨) | `RCP_PAT2`, `RCP_WAY2`, `INFO_NA`·`INFO_FAT` 등 영양 5종, `MANUAL01`~`MANUAL20` 조리 단계 칸(빈 칸이 많음) | **제한 없음** (공개 배포 가능). 단, '삼삼한 밥상' 저나트륨 편향 존재 |
| **Core (필수)** | 농림수산식품교육문화정보원 레시피 | 537건 / 재료 6,104행 (확인됨) | 재료명·용량·주/부재료가 이미 분리됨 | 무료 오픈 API (이용허락범위 칸 공란 → 상세 조건 확인 기록) |
| **Core (필수)** | 농촌진흥청 국가표준식품성분 DB 10.4 | 식품 3,366점 × 성분 130종 | 수분·지방·당류·나트륨·아미노산(글루탐산) 수록. 결측이 있다(DB 10.3 기준 결측률 32%). 식염상당량은 130종에 없어 나트륨 × 2.54로 계산 | 엑셀 파일은 **공공누리 제1유형(출처표시)** → 출처 표기 시 자유 활용 |
| **Core (우선 확인)** | 농촌진흥청 식단관리(메뉴젠) API | 약 3,100건 (API `totalCount` 실측 필수) | 재료마다 **국가표준식품성분 식품코드와 중량(g)이 사전 매핑**되어 있어 성분 계산 오차가 가장 작음. 재료별 알레르기 정보도 있어 축 4 알레르기 검사에 쓸 수 있음 | **공공누리 제4유형**(출처표시·상업적 이용금지·변경금지) → 수업·연구 내부 실험에 사용하되, 원문/파생물 공개 배포 전 조건 확인 및 `license_tag` 분리 필수. 음식명(`food_Name`)·조리법명(`ckry_Name`)이 필수 요청 변수라 전체 목록을 받는 방법을 먼저 확인 |
| **확장 (여유 시)** | 국민건강영양조사 식품재료량 / 농촌진흥청 고조리서·한식요리정보 / `AI Hub` 메뉴판(100,113건) | 613건(출처 미확인)부터 수만 건 | 일반 가정·외식 한식의 실제 염도 분포 보정, 그래프 공출현 엣지 밀도 보강 | `AI Hub`는 공출현 보조 및 맵기 캘리브레이션 전용(조리법 없음). 제4유형·신청제 구분 유지 |
| **보충 (필요 시)** | USDA FoodData Central | Foundation·SR Legacy·FNDDS | 국가표준 DB에 없는 외국 재료의 성분, 가정용 계량의 g 무게(`foodPortions`) | CC0(출처 표기 요청). 한식 장류·한국 제품은 국가표준 DB 값을 우선 |

> **수집 첫날(12/4) 체크포인트**: 수집 스크립트(`fetch_public_apis.py`) 실행 직후 데이터셋별 실제 `totalCount`, 빈 레시피 제외 건수, 요리명+재료 집합 기준 중복 제거 건수를 로그에 기록한다. 이 실측 결과가 6-pager와 최종 발표의 "문제 해결 과정(15점)" 핵심 근거가 된다.

#### 2) 비정형 재료 파싱 및 한국어 계량 → g 환산 (`parse_ingredients.py`)

`COOKRCP01`의 `RCP_PARTS_DTLS`는 `"●주재료 : 배추김치 200g, 돼지고기(목살) 150g\n●양념 : 다진 마늘 1큰술, 국간장 1작은술, 참기름 약간"`처럼 비정형 문자열이다. 다음 5단계 결정론적 파이프라인으로 파싱한다.

1. **섹션 분리**: `●`, `[...]`, `재료 :`, `양념 :`, `육수 :`, `\n` 기준으로 블록을 나누어 `role`(`main` / `seasoning` / `broth`) 초기 태깅.
2. **괄호·부가설명 제거**: `(...)` 내부의 부위·손질 메모(`(목살)`, `(다진 것)`, `(송송 썬 것)`)는 별도 메타데이터로 빼고 본 재료명만 남긴다. 단, `(15g)`처럼 괄호 안에 중량(`g`/`ml`)이 있으면 이를 우선 추출한다.
3. **분량·단위 추출 및 g 환산**:
   - 정규표현식으로 숫자(분수 `1/2`, 소수 `1.5`, 범위 `2~3`은 중앙값 `2.5`)와 단위 추출.
   - `unit_to_gram.json`: 계량 단위는 한국 기준 1큰술 15ml, 1작은술 5ml, 1컵 200ml이고, 무게는 재료별 실측값으로 바꾼다. 시작값은 농촌진흥청 국립식량과학원 「양념식재료의 무게와 부피 환산표」를 쓴다(1큰술 기준: 간장 17.7g, 국간장 17.8g, 고추장 19g, 된장 18g, 액젓 17.9g, 식초 15.3g, 설탕 12.5g, 소금 11.3g, 고운 고춧가루 7.4g, 다진 마늘 11.3g, 참기름 14.1g. 12/4에 원 표와 다시 대조). 표에 없는 재료만 물 밀도(1ml = 1g)로 두고 `amount_source`에 표시한다. 소금은 종류에 따라 1큰술 11–18g으로 차이가 커서 염도 불확실성에 넣는다. `T`(큰술)와 `t`(작은술)는 대소문자를 구분하고, `꼬집`은 0.5g으로 둔다.
   - 개체 단위(`개`, `쪽`, `대`, `장`, `모`, `봉`)는 상위 150개 빈도 재료에 대해 표준 1개당 중량 사전 적용(예: `달걀 1개=55g`, `마늘 1쪽=5g`, `대파 1대=70g`, `두부 1모=300g`, `깻잎 1장=2g`).
   - `약간`/`적당량`/`조금`은 조미료 소량 기본값(소금 1g, 후추 0.3g, 참기름 3g 등)으로 채우고 `amount_source: "default_small"`로 표시해 염도 불확실성 추적에 쓴다.
4. **재료명 정규화 & 염도-민감 구분 유지**:
   - 조리 상태 접두사 제거: `다진 `, `간 `, `썬 `, `채썬 `, `삶은 `, `불린 `, `데친 `, `구운 ` 등 제거 → `다진 마늘` / `간마늘` → `마늘`.
   - **주의할 예외 (성분 차이 보존)**: 그래프 노드에서는 `진간장`·`양조간장`·`국간장`을 모두 `간장`으로 묶을 수 있으나, **성분 DB 매핑에서는 `국간장`(나트륨 매우 높음)과 `양조간장`/`저염간장`을 분리 유지**해 염도 계산 오차를 줄인다.
5. **빈도 컷오프 및 검증**: 전체 코퍼스 등장 빈도 `min_count ≥ 5`(데이터 규모에 따라 3~5 조정) 미만인 오타·희귀 항목을 제외하고, 파싱 성공률(행 단위)과 상위 250–300개 재료가 전체 재료 토큰에서 차지하는 비율(목표 85% 이상)을 따로 리포트한다.

#### 3) Epicure·FlavorGraph 한↔영 매핑 및 복합 양념 원재료 분해 (`map_flavorgraph.py`)

**Epicure 매핑 (기본 경로)**: 상위 250–300개 한국어 재료를 Epicure의 1,790개 표준 어휘(`vocab.json`)에 먼저 매핑한다. 어휘에는 `gochujang`, `doenjang`, `ssamjang`, `kimchi`, `gochugaru`, `perilla`, `perilla_oil`, `napa_cabbage`, `soybean_sprout`, `fern`, `bellflower_root`, `korean_rice_wine`, `anchovy`, `fish_sauce`, `kombu`가 있다(12/3 확인). 깻잎 전용 항목은 없고 `perilla` 하나라 깻잎과 들깨를 구분할 수 없으며, 대추처럼 어휘에 없는 재료는 매핑 공백으로 기록한다. 간장은 `soy_sauce`·`light_soy_sauce`·`dark_soy_sauce` 등으로 나뉘어 국간장·진간장과 1:1로 맞지 않는다. FlavorGraph 매핑(아래)은 기준선 비교와 조건부 `K-FlavorGraph` 학습에 쓰므로 같은 표에 함께 적는다.

`lamypark/FlavorGraph`의 `input/nodes_191120.csv`(총 8,298개 노드: 재료 6,653 = `hub` 416 + `no_hub` 6,237 / 화합물 1,645 = `food` 1,561 + `drug` 84)와 한국어 표준 재료를 다음 규칙으로 접합한다.

1. **자동 후보 생성 → 상위 빈도 전수 검수**: 한영 식품 사전 + 영어 번역 매칭으로 1차 후보를 생성하되, **상위 빈도 250~300개 한국어 재료는 반드시 사람이 직접 검수**해 `ko_to_fg_mapping.csv`를 확정한다(416개 `H` 허브와의 오매핑은 그래프 전체 화학 전파를 망가뜨린다).
2. **4종 노드 분류 규칙 (`IDEAS.md` 실측 사실 반영)**:
   - **기존 `H` 허브 병합 (화학 앵커)**: `마늘→garlic`, `생강→ginger`, `대두→soybean`, `쌀→rice`, `멸치→anchovy`, `참깨→sesame`, `양파→onion`, `소고기→beef`, `돼지고기→pork`, `닭고기→chicken`, `무→radish`, `배추→chinese_cabbage`(`cabbage`는 양배추, `napa_cabbage`는 `N` 노드), `다시마→kombu`/`kelp` 등.
   - **기존 `N` 비허브 병합**: 원본 CSV에 이미 `N`으로 존재하는 한식 재료(`고추장→gochujang` / `korean_red_pepper_paste` 통합, `고춧가루→korean_red_pepper_powder`, `된장→soybean_paste`, `김치→cabbage_kimchi`, `간장→soy_sauce`, `참기름→sesame_oil`, `표고버섯→shiitake_mushroom`, `멸치액젓→fish_sauce` 근사, `미역→wakame_seaweed`, `콩나물→bean_sprout`, `숙주→mung_bean_sprout`). 원본 그래프에서 이 한식 `N` 노드들의 연결 수는 적다(`soybean_paste` 7, `korean_red_pepper_powder` 8, `korean_red_pepper_paste` 16, `cabbage_kimchi` 22, `gochujang` 31개. 참고로 `soy_sauce`는 576개). 한국어 NPMI 엣지가 필요한 근거다.
   - **신규 `N` 노드 추가 (또는 `H` 승격)**: 원본에 없는 한식 고유 재료(`쌈장`, `들기름`, `깻잎`, `청국장`, `도라지` 등)는 새 `N` 노드로 추가한다. 비슷한 노드가 있는 재료(`고사리→fiddlehead`, `새우젓→shrimp_paste`, `매실청→plum`/`umeboshi`)는 근사 매핑과 새 노드 중 하나를 골라 근거와 함께 `ko_to_fg_mapping.csv`에 기록한다. `FlavorDB`(제3자 파싱본)에서 들깨(`perilla`)·표고버섯 등 기존 화합물 ID(`C`)와 매칭되는 항목은 `C–H` 엣지를 붙여 `H`로 승격하는 실험 분기를 둔다.
   - **복합 양념 원재료 분해(`composed-of`) 엣지 (Ablation 실험축)**: `고추장`·`된장`·`쌈장`·`김치`처럼 한식 핵심 복합 양념이 `N`에만 머물면 적은 레시피 수에서 화학 공간과 멀어진다. 별도 그래프 버전(`K-FG-Composed`)에서는 표준 원재료 비율에 따라 **기존 `H` 허브 중심의 가중 엣지**를 추가한다. 단, `IDEAS.md`에서 확인했듯 `고춧가루`·`고추`·`참기름`·`간장`은 `H`가 아니라 `N`이므로, 허브 다리 역할을 하려면 `고추장 → 대두(H), 쌀(H)`, `된장 → miso(H), 대두(H)`, `참기름 → 참깨(sesame, H)`, `쌈장 → miso(H), 마늘(H), 참깨(H)`처럼 실제 `H` 노드를 명시적으로 연결한다.

---

### 모듈 2. 궁합 임베딩: Epicure 기본 + 한국어 NPMI, K-FlavorGraph는 조건부 (`src/graph/`)

#### 0) 기본 경로: 공개 Epicure 임베딩 사용 (12/3 잠정 결정, `load_epicure.py`)

- **무엇을 쓰나**: `Kaikaku/epicure-cooc`(레시피 관습), `epicure-chem`(화학), `epicure-core`(혼합) 가중치를 그대로 쓴다. 각각 1,790×300 행렬 하나이고 라이선스는 CC BY 4.0이라 출처를 표기한다. 임베딩 학습이 필요 없어 12/7–12/8의 학습 시간이 빠진다.
- **알고 쓸 점**:
  - 학습 레시피는 영어 약 54%, 중국어 약 37%이고 한국어 레시피는 없다. 한식 재료 이름은 어휘에 있지만 그 쓰임은 영어·중국어 레시피에서 배운 것이다.
  - 공개 파일은 행렬 하나뿐이라 IN-OUT 유사도를 쓸 수 없다. 저자는 Cooc의 이웃이 "같이 요리하는 재료"에 가깝다고 설명하지만, Core 모델 카드 예시에서는 `chicken`의 최근접이 `pork`·`beef`(바꿔 쓰는 재료)다. 축 1의 유사도 종류 확인(30쌍)을 Epicure에도 그대로 한다.
  - 화학 허브가 523개(29%)라 FlavorGraph(416개, 6%)보다 화학 정보가 직접 닿는 재료가 많다.
  - 논문에는 궁합 정확도를 숫자로 비교한 결과가 없다(4.1절은 재료 12개의 이웃을 FlavorGraph와 나란히 보인 정성 비교). 한식에서의 성능은 평가 1로 직접 잰다.
- **한국어 NPMI**: 아래 1)의 방법으로 한국 공공 레시피의 NPMI를 계산해 (a) 평가 1의 기준선, (b) Epicure가 한식 쓰임을 놓칠 때의 관습 점수로 쓴다.
- **결정 시점 (12/8)**: 평가 1에서 Epicure가 한국어 NPMI 기준선보다 낮으면, 궁합 점수를 한국어 NPMI(또는 둘의 가중 합)로 바꾸고, 시간이 있으면 아래 1)–4)의 `K-FlavorGraph` 학습으로 넘어간다.

아래 1)–4)는 조건부 경로(`K-FlavorGraph` 직접 학습)다. 1)의 한국어 NPMI 계산은 기본 경로에서도 쓴다.

#### 1) 한국어 NPMI 공출현 엣지 및 한·영 병합 (`build_npmi_graph.py`)

FlavorGraph 원 논문(Park et al., 2021)과 동일한 정규화 점별 상호정보량(NPMI) 공식을 사용한다.

$$\text{NPMI}(x, y) = \frac{\ln \left( \frac{P(x, y)}{P(x)P(y)} \right)}{-\ln P(x, y)} \in [-1, 1]$$

- **스케일 보정(Recipe1M vs 한국어 수천 건)**: 원 논문은 100만 건 기준으로 개별 빈도 > 20, 공출현 > 5, `NPMI ≥ 0.25`(미달 시 상위 20개 보완)를 썼다. 한국어 코퍼스는 2,000~5,500건 규모이므로 개별 빈도 `≥ 5`, 공출현 `≥ 3`, 임계값 `τ ∈ {0.10, 0.15, 0.20}`을 검증셋(Val)에서 튜닝한다. 또한 한 재료가 과도하게 많은 엣지를 갖지 않도록 노드당 상위 `K=30` 엣지로 정규화한다.
- **한·영 엣지 병합**:
  - `C–H` (화합물–허브) 엣지는 `edges_191120.csv`의 원본 구조를 100% 보존한다(+ `FlavorDB` 승격 엣지 옵션).
  - `ingr–ingr` 엣지는 한식 전용 쌍을 추가하고, 영문과 겹치는 쌍은 아래 식으로 병합한다.
    $$w_{\text{merged}}(x, y) = \alpha \cdot w_{\text{ko}}(x, y) + (1 - \alpha) \cdot w_{\text{en}}(x, y)$$
  - 영문 엣지 수가 훨씬 많으므로 `α ∈ {0.5, 0.7}`을 검증셋에서 비교해 한식 공출현 신호가 묻히지 않게 조정한다.

#### 2) 왜 원본 walker를 고쳐 쓰는가? (PyG `MetaPath2Vec`을 쓰지 않는 이유)

1. `lamypark/FlavorGraph` 공식 저장소는 PyTorch 1.0.0·Python 3.5 시절 코드다. 다만 라이선스가 Apache-2.0이라 `walkers.py`·`model.py`를 가져와 PyTorch 2.x에 맞게 고쳐 쓸 수 있고, 새로 짜는 것보다 빠르다.
2. 원본 `meta_walk`는 다음 노드를 `random.sample`로 **균일하게** 고른다. 즉 원본 FlavorGraph는 NPMI를 엣지를 고르는 기준으로만 쓰고 전이 확률에는 쓰지 않는다. NPMI 가중 워크는 Epicure-Cooc의 방식이다.
3. PyG `MetaPath2Vec`은 메타패스 하나와 `edge_index_dict`만 받고 `edge_weight` 인자가 없다. `M11`처럼 세 메타패스(`CHC`, `CHNHC`, `NHCHN`)를 섞거나 가중 워크를 쓰려면 직접 구현해야 한다.

따라서 **① 원본 walker를 고친 `M11` 메타패스 워크 생성기**(균일 워크로 원본 재현, NPMI 가중 워크는 옵션)와 **② PyTorch 2.x Heterogeneous Skip-Gram (+ 선택적 CSP) 트레이너**를 구현하고, 평가 1에서 균일 워크와 가중 워크를 비교한다.

#### 3) 가중 `M11` 랜덤워크 및 2종 임베딩 분리 학습 (`metapath_walker.py`, `train_embeddings.py`)

Ahn et al. (2011)과 Epicure (2026)의 근거에 따라, **세 가지 뷰(View)의 임베딩**을 산출한다.

| 임베딩 모델 | 워크 패턴 (Metapath) | 포착하는 정보 | 맛 검증 모듈 활용처 |
|---|---|---|---|
| **`K-FG-Full` (메인)** | `M11`: `C-H-C`, `C-H-N-H-C`, `N-H-C-H-N` + 한국어 `ingr-ingr` 워크 혼합(균일 / NPMI 가중 옵션) | 한식 관습 + 향미 화학 통합 공간 | 전반적 향미 궁합 채점, 대체 재료 추천 |
| **`K-FG-Cooc` (관습)** | 한국어 `ingr-ingr` NPMI 가중 워크 전용 | 순수 한식 조리 관습(동아시아 대비 페어링 포함) | 퓨전 지수 계산 시 "관습 축", Ablation 베이스라인 |
| **`K-FG-Chem` (화학)** | `C-H-C` (+ 공유 화합물 Jaccard/코사인) | 순수 분자 공유도. 허브(`H`)와 화합물만 들어가므로 한식 `N` 재료는 화학 임베딩이 없다 | 퓨전 지수 계산 시 "화학 축" (`Chem 높음 & Cooc 낮음` = 의외의 퓨전) |

- **가중 워크 옵션의 샘플링**: 각 노드 $u$와 다음 타입 $T$에 대해 가중치 정규화 전이 확률 $P(v \mid u, T) = \frac{w(u,v)}{\sum_{v' \in \mathcal{N}_T(u)} w(u, v')}$을 사전 계산하고 **Walker's Alias Table**로 $O(1)$ 샘플링한다.
- **권장 하이퍼파라미터** (원본 `parser.py` 기본값: `num_walks=100`, `len_metapath=50`, `CSP_coef=0.0001`):
  - `embedding_dim = 300`, `num_walks = 50~100`, `walk_length = 40~50`, `window_size = 3`, `negative_samples = 5`
  - **네거티브 샘플링**: `metapath2vec++` (Dong et al., KDD 2017) 원리에 따라 문맥 노드와 **동일 타입(`C` / `H` / `N`)** 내에서 $P(v)^{0.75}$ 분포로 음성 샘플링(일반 네거티브 샘플링과 Val셋 비교).
  - **선택적 CSP 보조 손실** (Park et al., 2021): `input/node2fp_revised_1120.pickle`(저장소에 없어 README의 Google Drive 링크에서 따로 받는다, 11MB)의 881차원 CACTVS 이진 지문을 화합물 노드 `C` 임베딩에서 예측하는 선형 헤드 + `BCEWithLogitsLoss`를 결합한다.
    $$\mathcal{L}_{\text{graph}} = \mathcal{L}_{\text{SkipGram}} + \lambda_{\text{csp}} \cdot \mathcal{L}_{\text{CSP}}$$
  - 옵티마이저: `SparseAdam` 또는 `AdamW(lr=0.005~0.01)`, 코사인 감쇠, 5–10 에폭. 학습 시간은 12/7에 1 에폭을 돌려 재고 에폭 수를 정한다.
  - **출력(문맥) 벡터도 저장**: 축 1에서 IN-OUT 유사도를 쓸 수 있도록 skip-gram의 입력·출력 임베딩을 모두 저장한다.

#### 4) 임베딩 정량 검증 프로토콜 (`eval_embeddings.py`)

- **누수 방지 Hold-out 분할**: 한국어 레시피의 15~20%를 테스트셋으로 분리하되, 동일 요리명 변형(예: `돼지고기 김치찌개`와 `목살 김치찌개`)이 train/test에 갈라지지 않도록 요리명 토큰 자카드 유사도 기반 그룹 분할을 적용한다.
- **Masked Ingredient Prediction**: 테스트 레시피 $R = \{i_1, \dots, i_m\}$에서 재료 $i_k$ 하나를 가리고, 나머지 재료 집합 $R \setminus \{i_k\}$의 임베딩 평균(또는 역빈도 가중 평균) 벡터와 전체 후보 재료 임베딩의 코사인 유사도를 정렬해 `Hit@5`, `Hit@10`, `MRR`을 계산한다. **기준선**으로 train 빈도 순위(가장 흔한 재료 찍기)와 NPMI 직접 점수 합을 함께 보고한다. 마늘·간장·파·참기름처럼 거의 모든 레시피에 들어가는 재료 때문에 빈도 기준선도 높게 나오므로, 기준선과의 차이로 판단한다. 원본 영문 그래프나 Epicure 어휘에 없는 재료가 정답인 문항은 따로 집계한다.
- **비교 대상**: ① `Epicure-Cooc`·`Core`·`Chem`(기본 경로) ② 한식 `NPMI`만(기준선) ③ 원본 영문 `FlavorGraph` ④ `K-FlavorGraph`(조건부, 단순 `N`, 균일 워크 vs NPMI 가중 워크) ⑤ `K-FlavorGraph`(`composed-of` 분해 엣지 추가, 여유 시). 이 비교로 12/8에 축 1의 임베딩을 확정한다.

---

### 모듈 3. 다차원 맛·논리 검증 모듈 (`src/verifier/`)

검증 모듈은 **단일 점수가 아니라 5개 축의 분해 점수 + Hard Error / Warning + 구조화 비평 텍스트**를 반환한다. 모든 계산은 100% 결정론적 Python 코드로 실행되며 레시피 1건당 수 밀리초(ms) 안에 끝난다.

#### 축 1. 향미 궁합 & 관습 대비 퓨전 지수 (`pairing_scorer.py`)

- **맛 중립 재료 제외**: `물`, `소금`, `설탕`, `식용유`, `후추` 등 맛 중립 재료(`stop_ingredients.json`의 `neutral`)를 뺀 재료 집합 $I_{\text{core}}$에서만 쌍별 궁합을 계산한다. `마늘`·`간장`·`대파`처럼 어디에나 들어가는 양념(`universal`)은 궁합 계산에 남기고, 편중은 축 4에서 따로 감점한다.
- **궁합 점수**:
  $$S_{\text{pair}} = 0.7 \cdot \text{mean}_{i < j \in I_{\text{core}}} \hat{s}(i, j) + 0.3 \cdot \min_{i < j \in I_{\text{core}}} \hat{s}(i, j)$$
  여기서 $\hat{s}(i, j)$는 아래에서 고른 유사도(기본 `Epicure`, 조건부 `K-FG-Full`)를 train 레시피 재료 쌍 분포의 백분위로 바꾼 값(0–1)이다. 최솟값 항(30%)을 넣어 전체 평균이 높아도 **치명적 충돌 쌍**($\hat{s}(i, j) < \theta_{\text{clash}}$)이 있으면 점수가 깎이고 *"재료 A–B 향미 충돌"* 피드백이 생성되도록 한다.
- **유사도 종류 확인 (12/8 이전)**: skip-gram 계열 임베딩에서 입력 벡터끼리의 코사인(IN-IN)은 바꿔 쓸 수 있는 재료(대체재)에 가깝고, 입력과 출력 벡터 사이의 유사도(IN-OUT)는 함께 쓰이는 재료(보완재)에 가깝다는 보고가 있다(DESM; Dual Embeddings, 2022). 레시피 임베딩에서는 반대 보고도 있으므로(CS224W food2vec 보고서), '함께 쓰는 쌍'과 '바꿔 쓰는 쌍'을 30개씩 골라 IN-IN·IN-OUT·NPMI 중 무엇이 궁합 점수에 맞는지 먼저 확인한다. 궁합(축 1)과 대체 재료 추천은 서로 다른 유사도를 쓸 수 있다.
- **관습 vs 화학 퓨전 지수** (Ahn et al., 2011; Epicure, 2026):
  $$\text{Fusion}(i, j) = \max\left(0,\ \hat{s}_{\text{chem}}(i, j) - \hat{s}_{\text{cooc}}(i, j)\right)$$
  기본 경로에서는 $\hat{s}_{\text{chem}}$에 `Epicure-Chem`, $\hat{s}_{\text{cooc}}$에 한국어 NPMI(없으면 `Epicure-Cooc`)를 쓴다. 두 재료가 모두 허브(`H`)인 쌍과 아닌 쌍을 나눠 보고하고(비허브의 화학 정보는 허브를 거친 간접 정보다), 계산 가능한 쌍의 비율(`fusion_pairs_covered`)을 함께 보고한다. 전통 한식 모드에서는 관습 점수(한국어 NPMI·`Epicure-Cooc`, 조건부로 `K-FG-Cooc`)를 중시하고, 퓨전 모드에서는 `Fusion`이 적정 범위(예: 0.15~0.40)에 들어오면 가점을 준다.

#### 축 2. 성분 DB 10.4 기반 맛 균형(5미 근사) 및 실제 염도(%) (`taste_balance.py`)

`FartDB`의 치명적 한계(짠맛 제외, `FlavorDB` 유래 감칠맛 0건, Burns et al. 2026 반론)를 피하기 위해 **국가표준식품성분 DB 10.4**의 100g당 함량과 레시피 중량(g)을 주 근거로 쓴다.

1. **짠맛 및 실제 염분 농도(%)** `[신뢰도: 보통 — 공식 나트륨과 대조해 오차가 작으면 높음]`
   $$\text{식염상당량(g)} = \frac{\sum_{i} \text{Na}_i(\text{mg/100g}) \times \frac{g_i}{100} \times 2.54}{1000}$$
   $$\text{추정 염도}(\%) = \frac{\text{식염상당량(g)}}{\text{가식부 총중량(g)}} \times 100$$
   - **염도 정의를 기준값과 맞춘다**: 급식·연구에서 쓰는 염도는 "식염 ÷ 가식부 전체 중량"이다(「삼삼급식소」 운영·관리 지침의 환산식: 나트륨(mg) = 염도(%) × 1인분 가식부 중량(g) × 4). 재료 수분만 분모로 쓰면 국물 요리는 비슷하지만 수분이 적은 반찬은 1.3–2배, 마른 볶음은 몇 배 높게 나와 기준과 비교할 수 없다. 국물 요리는 보조 지표로 "식염 ÷ (물·육수 + 재료 수분)"도 함께 낸다.
   - **요리종류별 기준 구간과 `COOKRCP01` 편향 보정**:
     - 국·찌개·탕은 상한을 쓴다: 국 0.6% 이하, 찌개·탕 0.8% 이하(「삼삼급식소」 지침). 국물 평균 염도는 외식 1.0%, 가정식 0.9%, 급식 0.8%로 보고됐다(Park et al., 2020).
     - 반찬은 종류별로 나눈다. Jiang et al.(2019)이 현재 수준보다 20% 안팎 낮춰 제안한 기준: 생선 찜·볶음 0.9%, 조림 1.0%, 채소 포함 조림 1.3%, 김치·장아찌 1.5%, 마른 생선 볶음 4.0%. 같은 "볶음"이라도 이렇게 다르므로 한 구간으로 묶지 않는다.
     - 수집한 `COOKRCP01`(저염 편향)과 메뉴젠·농정원의 요리종류(`RCP_PAT2`) × 조리방법(`RCP_WAY2`)별 분포를 **train 분할에서만** 재서, 위 기준과 함께 `verifier_weights.yaml`의 일반·저염 구간을 정한다.
   - **공식 나트륨 대조 (평가 0에 포함)**: `COOKRCP01`은 재료가 g 단위로 적혀 있고 1인분 나트륨(`INFO_NA`)이 있으므로, 계산한 나트륨과 공식값의 상관·오차를 먼저 잰다. 이 결과로 신뢰도 등급을 정한다.
   - **한계 명시**: 조리 중 수분 증발량을 물리 시뮬레이션하지 않으므로, 오래 졸이는 찌개·조림일수록 실제 염도가 추정치보다 높아질 수 있음을 리포트 메타데이터에 명시한다. 소금 1큰술 무게가 종류에 따라 11–18g으로 달라, 부피로 적힌 소금도 불확실성에 넣는다.

2. **단맛 및 단/짠 비율** `[신뢰도: 보통 — 당류 결측 확인 필요]`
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
- **매운맛(Chemesthesis) 6번째 축**: `고춧가루`, `청양고추`, `고추장`, `생강`, `후추`, `마늘(생)`의 강도 가중치 × 중량 비율로 매운맛 지수(0\~3 스케일)를 추정한다(`AI Hub` 메뉴판 맵기 1\~3 확보 시 교차 캘리브레이션). 완충재(당류·유제품·육수/수분) 없이 매운맛만 극단적으로 높거나, 사용자가 "맵지 않게" 제약을 걸었는데 초과한 경우 감점한다.

#### 축 4. 보상 해킹 방지 & 사용자 제약 준수 (`anti_hacking.py`)

Skalse et al. (2022)과 Gao et al. (2023)의 분석처럼 대리 점수(궁합·염도)만 최적화하면 모델이 **① 마늘·양파·소금·간장만 반복하거나, ② 염도를 낮추려고 물만 2,000ml 붓는 꼼수**를 쓴다. 이를 차단하기 위해 아래 4개 규칙을 하드/소프트 페널티로 고정한다.

1. **만능 재료 편중 페널티**: 전체 재료 중 `stop_ingredients.json`의 `neutral`·`universal` 재료 비율이 `> 0.65`이거나, 주재료(`role == "main"`) 개수가 1개 미만 또는 전체 재료 수가 16개 초과 시 감점.
2. **물 희석 꼼수 방지**: 요리종류별 수분 비율 상한(예: 볶음·무침에서 물/육수 비율이 총중량의 35% 초과 시 감점; 국·찌개에서 고형물 비율이 15% 미만 시 감점).
3. **분량 축소 꼼수 방지**: 1인분 총중량이 요리종류별 상식 범위(예: 반찬 60\~250g, 국·찌개 250\~600g, 일품 250\~550g)를 크게 벗어나면 감점.
4. **사용자 Hard Constraints**: 필수 포함 재료 누락, 알레르기/기피 재료 혼입(복합 양념 내부 원재료 포함 검사 — 예: 대두 알레르기 시 간장·된장·두부 차단. 메뉴젠 재료별 알레르기 정보를 기본값으로 쓴다), 저염 모드 염도 상한 위반 시 `constraint_pass = False` 및 큰 고정 감점(`-0.30`).

#### 축 5. 재료 ↔ 조리 순서 논리 정합성 검증기 (`recipe_logic_verifier.py`)

Bosselut et al. (2018), Dalvi et al. (2018), Yamakata et al. (2020)의 절차적 개체 추적 개념을 한국어 레시피에 맞게 경량 규칙으로 구현한다.

1. **유령 재료 (Hard Error, 오탐률 측정 후 확정)**: `ingredients`에 선언되었으나 `steps` 전체 텍스트에 정규화 매칭(동의어·어간·머리 명사 포함, 예: `칵테일새우`→`새우`, `조선부추`→`부추`) 0회인 재료. 공식 레시피는 `●양념장 :`처럼 재료를 묶음 이름 아래 적고 조리 문장에서는 묶음 이름만 쓰는 경우가 많으므로, 묶음 이름이 조리 문장에 나오면 그 아래 재료는 쓰인 것으로 본다(`COOKRCP01` 샘플 5건 중 '방울토마토 소박이'는 재료 10개 중 6개가 '양념장'으로만 나온다). `물`, `소금`, `후추`, `통깨`, `식용유` 중 `약간` 표기 항목은 관용적 생략을 허용하는 예외 목록에 둔다.
2. **미선언 재료 (Hard Error, 오탐률 측정 후 확정)**: `steps` 텍스트에서 표준 재료 마스터 사전(`ingredient_master.json`)의 엔티티가 탐지되었으나 `ingredients` 목록에 없는 경우(부분 문자열 오탐 방지를 위해 단어 경계·조사 패턴 매칭 적용, 예: `"물"`이 `"국물"`, `"나물"`에 오탐되지 않도록 주의). `물`·`육수`는 조리 문장에 양이 나오면(`물 2큰술`) 그 양을 총중량에 더하고, 재료표 누락은 Warning으로 처리한다.
3. **열·향미 조리 순서 주의 (Warning — 오탐률 검증 후 적용)**:
   - 참기름(발연점 ~170–177°C)·들기름(발연점 ~160–170°C)이 **첫 단계 + `센불`/`강불`/`튀기` 키워드**와 함께 등장하면 주의(`Warning`).
   - 깻잎·부추·미나리 같은 향채가 **초반 단계 + `푹 끓이`/`15분 이상`/`20분` 키워드**와 함께 등장하면 주의(`Warning`).
   - **필수 사전 검증 (`IDEAS.md` 교훈 반영)**: 소고기미역국(참기름 볶음), 고사리·무나물(들기름 볶음) 같은 정상 한식 레시피가 오탐될 수 있다. 따라서 이 규칙과 위 ①·② 규칙 모두 **`COOKRCP01`·메뉴젠 공식 레시피의 train 분할에서 먼저 오탐률(FPR)을 측정**하고, 10% 이하로 조정된 규칙만 켠다. ③은 **Warning**(감점 소폭 또는 안내 전용)으로만 쓰고, ①·②도 오탐률이 10%를 넘으면 Warning으로 내린다. Hold-out은 평가 0에만 쓴다.

#### 종합 점수 및 검증기 건전성 테스트 (`verifier_pipeline.py`, `src/eval/sanity_check_verifier.py`)

$$S_{\text{total}} = \text{clip}\Big(0.30\,S_{\text{pair}} + 0.30\,S_{\text{taste}} + 0.15\,S_{\text{richness}} + 0.15\,S_{\text{logic}} + 0.10\,S_{\text{anti}} - P_{\text{hard}},\ 0,\ 1\Big)$$

$S_{\text{anti}}$는 축 4 점수, $P_{\text{hard}}$는 Hard Error와 사용자 제약 위반 감점이다. 축 3·5를 구현하지 못하면 남은 축의 가중치를 같은 비율로 다시 맞춘다.

> **필수 선행 실험 (평가 0 — DPO 시작 전 완료)**: 검증기가 정상 레시피와 불량 레시피를 구별하지 못하면 파인튜닝 신호가 무의미하다. 다만 인위적 결함은 검증기 규칙을 거꾸로 만든 것이라 통과가 거의 정해져 있으므로, 이 테스트는 **구현 확인**이다. 검증기가 실제 맛·염도를 반영한다는 근거는 **공식 나트륨 대조**(`INFO_NA`)와 평가 3에서 따로 낸다. 결함 종류와 통과 기준은 §4 평가 0 표 하나로 관리하고, 이를 통과한 뒤에만 Stage 2 DPO 데이터 생성에 진입한다. 규칙 임계값과 기준 구간은 train/val에서만 정하고 Hold-out은 평가에만 쓴다.

---

### 모듈 4. 한국어 sLLM QLoRA 파인튜닝 및 닫힌 루프 (`src/llm/`)

#### 1) 베이스 모델 선택과 Colab VRAM 전략

| 후보 모델 | 파라미터 | 라이선스 | 강점 / 약점 | Colab T4 (15GB) 4-bit QLoRA |
|---|---|---|---|---|
| **`unsloth/Qwen3-4B-Instruct-2507`** *(1순위 추천)* | 4B | Apache 2.0 | 비추론(non-thinking) 전용 모델이라 `<think>` 출력 없이 JSON을 받기 쉽다. 라이선스 제약 없음. JSON 안정성·한국어 품질은 12/7 파일럿에서 확인 | SFT·DPO 모두 가능 (`max_length=1024~1536`, `bs=1~2`) |
| **`LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct`** *(2순위 / 한국어 비교군)* | 2.4B | EXAONE 1.1 - NC (비상업 연구·교육) | 자연스러운 한국어 레시피 문체 강점. 메모리 매우 여유로움. 단, JSON 엄격성·피드백 추종력은 사전 테스트 필요. Unsloth는 2026-10부터 지원하며 `trust_remote_code=True`와 별도 `target_modules`가 필요 | SFT·DPO 매우 여유 (`bs=2~4`) |
| **`LGAI-EXAONE/EXAONE-4.0-1.2B`** *(초경량 옵션)* | 1.2B | EXAONE 1.2 - NC (비상업 연구·교육) | 가장 빠른 샘플링·학습 속도. 단, 1.2B 용량 한계로 다중 조건 제약 준수율이 낮을 수 있음 | 초고속 실행 가능 |

- **결정 프로토콜 (12/7, 1시간 파일럿)**: `Qwen3-4B-Instruct-2507`과 `EXAONE-3.5-2.4B`에 동일한 30개 프롬프트를 Zero-shot + Few-shot으로 돌려 **JSON 파싱 성공률**, **한국어 조리문 자연스러움**, **생성 속도**(tok/s)를 비교한 뒤 메인 베이스 모델 1종을 확정한다(시간이 남으면 두 모델 비교를 최종 표에 포함).

#### 2) Stage 1: 형식 + 피드백 수용 SFT (`train_sft.py`)

- **데이터 구성 (메뉴젠 포함 시 2,500\~4,000건, 없으면 약 1,700건)**:
  - **단일 턴 레시피 생성(80%)**: 정제된 공공 레시피(`COOKRCP01` + 농정원 + 메뉴젠)에서 주재료·요리종류·제약(저염 여부 등)을 역으로 프롬프트로 합성 → `GeneratedRecipe` JSON 출력을 정답으로 구성.
  - **2턴 CRITIC 수정 대화(20%)**: 정상 레시피에 인위적 결함(염도 과다, 유령 재료, 미선언 재료, 지방 대비 산미 부족)을 주입해 "결함 초안"을 만들고 → 검증 모듈이 실제 생성한 `critique_text`를 사용자/도구 턴으로 삽입 → 원본 정상 레시피를 "수정본" 정답으로 삼는다. 이렇게 하면 별도 유료 대형 LLM 호출 없이도 소형 모델이 **검증기 피드백을 읽고 정확히 고치는 능력**을 내재화한다(Gou et al., 2024 CRITIC 응용).
- **Unsloth 4-bit QLoRA 설정** (Dettmers et al., 2023):
  - `load_in_4bit=True`, `r=16`, `lora_alpha=16`, `lora_dropout=0`, `bias="none"`
  - `target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]` (Qwen3 기준. EXAONE 3.5는 층 이름이 달라 `["q_proj", "k_proj", "v_proj", "out_proj", "c_fc_0", "c_fc_1", "c_proj"]`와 `trust_remote_code=True`를 쓴다)
  - `use_gradient_checkpointing="unsloth"`, `optim="adamw_8bit"`, `learning_rate=2e-4`, `num_train_epochs=2~3`, `max_seq_length=1536`.

#### 3) Stage 2: 맛 검증 모듈 기반 On-Policy DPO + NLL (`generate_dpo_pairs.py`, `train_dpo.py`)

- **온폴리시 선호 쌍 자동 생성** (RFT Yuan et al., 2023; RSO Liu et al., 2024; OAIF Guo et al., 2024):
  1. 테스트셋과 완전히 분리된 레시피 조건 프롬프트 **1,000~1,500개** 생성(일반 한식 50%, 저염/알레르기 제약 30%, 냉장고 파먹기/대체 재료 20%).
  2. Stage 1 SFT 모델로 조건당 **`K=6`개 후보**를 `temperature=0.9, top_p=0.92`로 샘플링한다. 생성량은 1,500조건 × 6개 = 9,000개이고, 레시피 하나를 500토큰으로 잡으면 약 450만 토큰이다. T4에서 보고된 Qwen3-4B 처리량(vLLM 배치 16: 약 316 tok/s, vLLM INT4 배치 48: 약 1,010 tok/s, HF `generate` 단일 요청: 약 14 tok/s)으로 계산하면 각각 약 4시간, 1.2시간, 90시간 이상이다. 따라서 생성은 vLLM(또는 Unsloth `fast_inference=True`)으로 하고, 12/7 파일럿에서 잰 tok/s로 조건 수와 K를 정한다(목표: 3시간 이내).
  3. 모든 후보를 모듈 3 맛·논리 검증기로 채점(수 초 완료).
  4. **쌍 선별 규칙**:
     - `chosen`: `parse_valid == True` & `hard_errors == []` & 조건 내 최고점 후보.
     - `rejected`: `chosen`과의 점수 차 `ΔS ≥ 0.15`인 하위 후보(단, 파싱 실패만 모아두면 문법만 배우므로, **파싱은 성공했지만 염도·궁합·논리 오류가 있는 Hard Negative**를 최소 70% 이상 비중으로 포함!).
     - 목표 구축량: **1,500~2,500쌍**.
- **TRL `DPOConfig` + NLL 항 학습 (IRPO, Pang et al., NeurIPS 2024)**:
  - 현재 `trl` API(`DPOConfig` + `processing_class=tokenizer`)로 학습한다. Unsloth의 `PatchDPOTrainer()`는 지금 빈 함수라 부를 필요가 없다. TRL·Unsloth·PEFT 버전은 `requirements.txt`에 고정한다.
  - 핵심 설정: `ref_model=None`, `beta=0.1`, **`loss_type=["sigmoid", "sft"]`, `loss_weights=[1.0, 1.0]`**($\mathcal{L}_{\text{DPO}} + 1.0 \cdot \mathcal{L}_{\text{NLL}}$로 JSON 형식과 한국어 문체 붕괴 방지. 예전 `rpo_alpha=1.0`과 같은 구성이며 `rpo_alpha`는 TRL에서 폐기됐다), `learning_rate=5e-6`, `per_device_train_batch_size=1` (또는 `2`), `gradient_accumulation_steps=8`, `max_length=1280`, `num_train_epochs=1`.
  - **참조 모델 확인**: `ref_model=None`일 때 무엇이 참조 모델이 되는지는 TRL 버전마다 다르다. 현재 TRL은 이미 학습된 어댑터가 붙은 `PeftModel`을 받으면 그 어댑터의 복사본을 참조로 쓰고, 새 어댑터를 붙이면 어댑터를 끈 base 모델을 참조로 쓴다. SFT 상태를 참조로 삼으려면 SFT 어댑터를 이어서 학습하거나, SFT 어댑터를 16-bit로 병합한 뒤 새 LoRA를 붙인다. 첫 step의 loss가 0.693(ln 2)이고 `rewards/chosen`·`rewards/rejected`가 0이면 정책과 참조가 같다는 뜻이므로 이것으로 확인한다.
- **2차 실패 분석 및 재학습 루프 (문제 해결 과정 15점 핵심 포인트)**:
  - 1차 DPO 완료 후 검증 프롬프트 100개를 생성해 **보상 해킹 유형**(예: 물 과다 희석, 소금 0g으로 회피, 매번 같은 안전 재료만 출력)을 수동·자동 감사한다.
  - 발견된 해킹 패턴을 검증기 페널티에 추가한 뒤, 1차 DPO 모델에서 다시 소규모 온폴리시 쌍(500~1,000쌍)을 뽑아 **2차 DPO**를 수행하고(여유 시, §5.2 중단 기준 참고) 전후 차이를 발표 자료에 제시한다. 2차 DPO를 못 해도 1차 감사 결과와 검증기 보완 내용은 그대로 문제 해결 과정 자료가 된다.

#### 4) 추론 시 닫힌 루프 & 대체 재료·저염 보완 모드 (`closed_loop_infer.py`, `substitute_mode.py`)

```text
입력: 조건(주재료, 요리종류, 제약: 저염/알레르기/기피재료)
  │
  ├─ [선택: 대체 재료 모드] 제외 재료 x → 궁합 임베딩(Epicure 기본) 유사도 상위 후보 중 알레르기 제외 필터링
  │                        → 저염 요청 시 산미·감칠맛(IMP/GMP)·향신채 보완 후보 함께 프롬프트 주입
  ▼
[Turn 0] 파인튜닝 sLLM이 JSON 레시피 초안 y_0 생성
  ▼
반복 t = 0 .. max_iters (기본 max_iters = 2, 즉 수정 최대 2회):
  1. Verifier(y_t) → score_t, hard_errors_t, critique_text_t
  2. 최고 점수 레시피 (y_best, score_best) 갱신  # Best-of-Trajectory 보존
  3. 만약 score_t >= 0.80 이고 hard_errors_t가 비어 있으면 → 조기 종료
  4. t == max_iters이면 종료  # 마지막 수정본까지 채점한 뒤 끝냄
  5. 아니면 critique_text_t를 입력해 수정본 y_{t+1} 생성
  ▼
출력: y_best + VerifierReport (초안 vs 최종본 점수 변화 diff 포함)
```

---

## 4. 전체 실험 및 평가 설계

발표에서 "정말 검증 모듈과 파인튜닝이 효과가 있었는가?"를 숫자로 입증하기 위해 4단계 평가를 수행한다.

### 평가 0. 맛 검증 모듈 건전성 검증 (선행 관문)

| 테스트 세트 (각 200건) | 기대 결과 | 통과 기준 |
|---|---|---|
| 정상 공공 레시피 (`COOKRCP01`·메뉴젠 Hold-out) | 높은 총점, 낮은 논리 오류 | 논리 규칙 ①·②·③ 각각 오탐률 `≤ 10%` |
| 결함 A: 주재료 50% 무작위 치환 | `flavor_pairing` 급락 | 정상 vs 결함 A `AUROC ≥ 0.80` |
| 결함 B: 나트륨·당류 3~5배 왜곡 | `taste_balance` 급락 + 염도 경고 | 정상 vs 결함 B `AUROC ≥ 0.90` |
| 결함 C: 유령 재료·미선언 재료 삽입 | `recipe_logic` 오류 탐지 | 검출 Recall `≥ 0.90` |
| 결함 D: 만능 재료 도배 + 물 5배 희석 | `anti_hacking` 페널티 작동 | 정상 대비 점수 하락 유의미 |
| **외부 대조**: `COOKRCP01` 공식 1인분 나트륨(`INFO_NA`) | 계산 나트륨이 공식값과 비례 | Spearman 상관·MAE 기록. 상관 0.7 미만이면 염도 신뢰도를 '낮음'으로 내리고 DPO 보상의 염도 가중치를 줄인다 |

> 결함 A–D는 검증기 규칙을 거꾸로 만든 것이라 통과가 거의 정해져 있다. 그래서 A–D는 구현 확인이고, 검증기가 실제 맛·염도를 반영한다는 근거는 마지막 행의 외부 대조와 평가 3에서 낸다.

### 평가 1. 궁합 임베딩 평가와 Epicure 채택 결정 (Hold-out 레시피 15~20%)

- **정량**: Masked Ingredient Prediction (`Hit@5`, `Hit@10`, `MRR`)으로 비교 — ① `Epicure-Cooc`·`Core`·`Chem` ② 한식 `NPMI`만(기준선) ③ 원본 영문 `FlavorGraph` ④ `K-FlavorGraph`(조건부, 균일 워크 vs NPMI 가중 워크) ⑤ `K-FlavorGraph`(`composed-of` 분해 엣지 추가, 여유 시). 빈도 순위 기준선을 함께 보고하고, 이 결과로 12/8에 축 1의 임베딩을 확정한다(Epicure가 한국어 NPMI보다 낮으면 궁합 점수를 한국어 NPMI로 바꾼다).
- **정성**: 한식 핵심 재료(`고추장`, `된장`, `들기름`, `깻잎`, `김치`, `멸치액젓`)의 Top-10 최근접 이웃을 Epicure와 한국어 NPMI에서 나란히 비교하고(영어·중국어 레시피에서 배운 쓰임이 한국 레시피와 얼마나 맞는지), 관습(`cooc`) vs 화학(`chem`) 괴리 기반 의외의 퓨전 조합 사례 표를 만든다.

### 평가 2. 레시피 생성 5단계 Ablation 비교 (테스트 조건 100~150개)

| 조건 | 설명 | 핵심 검증 질문 |
|---|---|---|
| **M0. Base sLLM** | 파인튜닝 없음, 검증 루프 없음 | 소형 모델 단독의 한계(기준선) |
| **M1. Base + CRITIC 루프** | 파인튜닝 없음 + 추론 시 맛 모듈 2회 수정 | 외부 도구 피드백만의 효과 (CRITIC 재현) |
| **M2. 일반 레시피 SFT** | 공공 레시피 형식·도메인 SFT만 수행 | 도메인 학습만으로 맛 균형이 맞춰지는가? |
| **M3. SFT + 맛 모듈 DPO(+NLL)** | 검증기 신호 파인튜닝 (단일 추론, 루프 없음) | **맛 기준이 모델 가중치에 내재화**되었는가? |
| **M4. M3 + CRITIC 루프 (최종)** | 파인튜닝 + 추론 시 맛 모듈 2회 수정 | 내재화 + 외부 검증 결합의 최종 성능 |

- **측정 지표**: JSON 파싱 성공률, 총 맛 점수, 향미 궁합 점수, 염도 적정 구간 준수율(%), 지방–산미 균형률(%), 논리 오류율(유령/미선언/주의), 사용자 제약 준수율(%), 만능 재료 비율(보상 해킹 지표), 평균 수정 턴 수. 이 지표들은 학습 보상과 같은 검증기에서 나오므로, 평가 3의 블라인드 비교를 함께 보고한다. DPO를 건너뛰면 M0–M2와 닫힌 루프(M1) 효과만 비교한다.

### 평가 3. Goodhart's Law 교차 감사 (필수, 소규모) 및 실물 시식 (선택)

- **외부 축 교차 평가 (필수, 30쌍 이상)**: 같은 조건에서 뽑은 M2와 최종 모델(M4, DPO를 건너뛰면 M1)의 출력 30쌍 이상을, 우리 검증기가 보지 않는 항목(**조리 현실성·식감 상상력·한국어 문체 자연스러움**) 기준으로 팀원 블라인드 평가 또는 외부 LLM-as-a-Judge(블라인드 쌍별 비교)로 채점한다. 검증기 점수만 오르고 실제 요리 품질이 망가지지 않았는지(보상 해킹 부재) 확인한다.
- **실물 블라인드 시식 (여유 시)**: 같은 조건에서 `M0(단독)` vs `M4(최종)` 레시피 1~2쌍을 직접 조리해 사진·시식 평점을 발표에 포함한다.

---

## 5. 역할 분담(3인 팀 vs 개인) 및 12일 실행 로드맵

### 5.1 3인 팀 분업 vs 개인 진행 범위 조정

| 구분 | 구성 및 담당 | 12/15까지 필수 완료(Must-Have) | 여유 시 확장(Stretch) |
|---|---|---|---|
| **3인 팀** | **A**: 공공 데이터 수집·정규화 + 궁합 임베딩(Epicure 매핑·한국어 NPMI, 조건부 `K-FlavorGraph`) + 평가 1<br>**B**: 성분 DB 10.4 조인 + 다차원 맛·논리 검증 모듈 + 평가 0<br>**C**: QLoRA SFT/DPO(+NLL) + CRITIC 루프 + 평가 2 + Gradio 데모 | 모듈 1(`COOKRCP01`·농정원, 메뉴젠은 받으면 추가) + 모듈 2(Epicure 매핑 + 한국어 NPMI, 평가 1로 채택 확인) + 모듈 3 핵심(궁합, 나트륨·당·염도, 유령·미선언 규칙, 해킹 방지) + SFT·닫힌 루프 + 평가 0(공식 나트륨 대조 포함)·1·2(M0–M2)·3(30쌍) + 시연 UI. **조건부**: DPO 1회(M3·M4)와 해킹 감사(§5.2 중단 기준 통과 시) | `K-FlavorGraph` 직접 학습(평가 1에서 Epicure가 밀릴 때), 2차 DPO, 지방·매운맛 축, 순서 주의 규칙, 복합 양념 분해 엣지, 대체 재료·저염 보완 모드, 실물 블라인드 시식 |
| **개인 진행 (트랙 1 추천)** | **궁합 임베딩(Epicure 기본) + 맛 검증 모듈 + CRITIC 루프 집중** | 모듈 1·2·3 완성 + `Base/SFT` 소형 모델에 CRITIC 추론 루프 연결 + 평가 0·1·2(M0/M1/M2) | 경량 DPO 1회(500~1,000쌍), 대체 재료 모드, `K-FlavorGraph` 직접 학습 |
| **개인 진행 (트랙 2)** | **`Epicure` + 성분 DB 맛 모듈 + 한국어 sLLM DPO 집중** | 모듈 1(경량)·3·4 완성 + `M0~M4` 비교 | `K-FlavorGraph` 직접 학습 |

### 5.2 날짜별 마일스톤 (12/3 – 12/15)

| 일정 | 핵심 작업 | 산출물 / 완료 기준 (DoD) |
|---|---|---|
| **12/3 (목)** | 주제 확정, 6-pager 기획, 팀 분업, JSON 계약 확정, 공공 API 키 발급 | `IMPLEMENTATION_PLAN.md` 확정, API 실건수(`totalCount`)·라이선스 확인 로그 |
| **12/4–12/6 (금–일)** | `COOKRCP01`·농정원·메뉴젠 수집, 재료 파싱·단위→g 환산, 상위 250~300개 한↔영 매핑 수동 검수(Epicure 어휘·FlavorGraph 노드 함께), 성분 DB 10.4 조인 | `recipes_normalized.jsonl`, `ko_to_fg_mapping.csv`, `ingredient_master.json`, 상위 재료 토큰 커버리지 ≥ 85%, 파싱 성공률 기록, 계량 환산표 원 표 대조 |
| **12/7–12/8 (월–화)** | Epicure 로드·한국어 NPMI 계산 및 Hold-out 평가(평가 1, `K-FlavorGraph` 학습은 결과에 따라), 유사도 종류 확인(IN-IN·IN-OUT·NPMI), 맛·논리 검증 모듈 v1 구현 + **평가 0 건전성 테스트·공식 나트륨 대조**, 베이스 모델 30건 파일럿(JSON 성공률·tok/s) | 평가 1 비교 표(기준선 포함)와 축 1 임베딩 결정, 평가 0 표 기준 통과 여부, 나트륨 대조 상관·MAE |
| **12/9–12/10 (수–목)** | Stage 1 SFT 데이터 구축·QLoRA 학습, (조건부) SFT 모델 온폴리시 샘플링(vLLM, `K=6`) → 선호 쌍 구축 → 1차 DPO(+NLL) 학습 | SFT 어댑터, (조건부) DPO v1 어댑터·`dpo_pairs_v1.jsonl`, 1차 정량 결과 |
| **12/11–12/12 (금–토)** | **실패·보상 해킹 분석**(물 희석·만능 재료·오류 사례 분류) → 검증기 보완 → (여유 시) 2차 DPO, 생성 비교(평가 2)와 30쌍 블라인드 비교(평가 3) | 실패 분석 로그(15점 핵심), 최종 비교 표·그래프 |
| **12/13–12/14 (일–월)** | Gradio 시연 앱(초안 → 검증기 레이더차트/피드백 → 수정본 diff), 선택 시식, 발표 자료·README 진행 기록 정리 | 데모 실행 확인, 발표 슬라이드 완성 |
| **12/15 (화)** | 최종 프로젝트 발표회 (융합교육관 306호) | 시연 + 논문 근거·문제 해결 과정 중심 발표 |

> **중단 기준 (미리 정해 둔다)**
> - 12/6: 상위 재료 토큰 커버리지가 85%에 못 미치면 상위 재료만으로 진행하고 나머지는 미매핑으로 둔다.
> - 12/8: 평가 0을 통과하지 못하거나 공식 나트륨 대조 상관이 0.7 미만이면 DPO를 건너뛰고 M0–M2와 닫힌 루프 비교로 간다.
> - 12/8: 평가 1에서 Epicure가 한국어 NPMI 기준선보다 낮으면 궁합 점수를 한국어 NPMI로 바꾸고, 시간이 있으면 `K-FlavorGraph`를 학습한다.
> - 12/9: 파일럿 tok/s로 계산한 샘플링 시간이 3시간을 넘으면 조건 수나 K를 줄인다.
> - 12/10: 선호 쌍이 1,000개 미만이면 DPO는 1회만 하고 2차 DPO는 하지 않는다.

---

## 6. 핵심 리스크와 사전 대응 전략

| 리스크 | 발생 징후 | 사전 대응 및 폴백(Fallback) 전략 |
|---|---|---|
| **1. 공공 데이터 실건수 부족·라이선스 충돌** | 메뉴젠 API 키 승인 지연 또는 제4유형(변경금지) 공개 배포 제한 | 12/6까지 `COOKRCP01`(1,156) + 농정원(537)만으로 파이프라인이 끝까지 돌게 먼저 구현한다. 제4유형 데이터는 `license_tag`로 분리해 수업 내부 실험에만 쓰고, 공개 저장소에는 원문·파생 데이터를 올리지 않는다. |
| **2. `RCP_PARTS_DTLS` 파싱 지옥으로 초반 지연** | 정규표현식 예외가 끝없이 증가 | 100% 완벽 파싱에 매달리지 않는다. 12/6까지 **빈도 상위 250~300개 재료**(전체 토큰 85%+)에 집중하고, 중량 미상(`약간`)은 플래그 처리해 뒤 일정(그래프·LLM)을 지킨다. |
| **3. `COOKRCP01` 저나트륨 편향** | 일반 한식 레시피가 검증기에서 과도하게 "짜다"고 감점됨 | `COOKRCP01` 분포를 그대로 상한으로 쓰지 않고, 급식 국물 상한(국 0.6% 이하, 찌개·탕 0.8% 이하), 국물 외식 평균(1.0%), 반찬 종류별 저감 기준(Jiang et al., 2019)과 메뉴젠·농정원 분포를 함께 참조해 일반 모드/저염 모드 구간을 분리한다. |
| **4. 보상 해킹 (Reward Hacking)** | DPO 후 점수는 올랐는데 물만 2L 넣거나 마늘·간장만 반복 | 축 4 페널티(만능 재료·수분 비율·총중량 상한) + NLL 항(`loss_type`의 `"sft"`) 정규화 + 12/11 실패 감사를 일정에 고정하고, 2차 DPO는 중단 기준을 통과할 때만 한다. |
| **5. Colab T4 (15GB) OOM 및 런타임 끊김** | `DPOTrainer` 중 CUDA OOM 또는 세션 종료 | `Qwen3-4B` 또는 `EXAONE-3.5-2.4B` 4-bit QLoRA + `use_gradient_checkpointing="unsloth"` + `bs=1, grad_accum=8, max_length=1280`으로 고정하고, 체크포인트와 샘플링 결과를 100건마다 Google Drive에 즉시 저장한다. |
| **6. 논리 검증기 오탐(정상 한식을 오류로 판정)** | 미역국 참기름 볶음, 통깨 생략, 양념장 재료 등이 오류로 잡힘 | 12/8 평가 0 전에 train 분할의 공식 레시피로 규칙 ①·②·③의 오탐률을 측정하고, 10%를 넘는 규칙은 `Warning`으로 내린다. 묶음 이름(양념장) 매칭, 머리 명사 매칭, 관용 생략 재료 예외 목록을 확정한다. |
| **7. 생성 시간 초과** | 파일럿 tok/s로 계산한 온폴리시 샘플링·평가 생성 시간이 반나절을 넘음 | vLLM(또는 Unsloth `fast_inference`)으로 배치 생성하고, 조건 수·K와 평가 2 조건 수를 같은 기준으로 줄인다. HF `generate` 단일 요청으로는 일정 안에 끝나지 않는다. |
| **8. Epicure의 한식 쓰임 불일치** | 평가 1에서 한식 재료의 이웃·마스킹 예측이 한국어 NPMI보다 나쁨 | 궁합 점수를 한국어 NPMI(또는 둘의 가중 합)로 바꾸고, 시간이 있으면 `K-FlavorGraph`를 학습한다. 깻잎·들깨 구분 불가, 대추 같은 어휘 공백, 간장 종류 불일치는 매핑표에 기록한다. 가중치는 CC BY 4.0이라 발표 자료와 저장소에 출처를 적는다. |

---

## 7. 참고 문헌 및 도구·데이터 출처

### 핵심 학술 논문 (설계 근거)

1. **FlavorGraph**: Park, D., Kim, K., Kim, S., Spranger, M., & Kang, J. (2021). *FlavorGraph: a large-scale food-chemical graph for generating food representations and recommending food pairings*. Scientific Reports, 11, 931. [DOI: 10.1038/s41598-020-79422-8](https://doi.org/10.1038/s41598-020-79422-8) · [GitHub](https://github.com/lamypark/FlavorGraph)
2. **동아시아 부정 페어링**: Ahn, Y.-Y., Ahnert, S. E., Bagrow, J. P., & Barabási, A.-L. (2011). *Flavor network and the principles of food pairing*. Scientific Reports, 1, 196. [DOI: 10.1038/srep00196](https://doi.org/10.1038/srep00196)
3. **Epicure (공출현·화학 분리 & 27개 프로브)**: Radzikowski, J., & Chen, J. (2026). *Epicure: Navigating the Emergent Geometry of Food Ingredient Embeddings*. [arXiv:2605.22391](https://arxiv.org/abs/2605.22391) · 가중치(CC BY 4.0): [epicure-cooc](https://huggingface.co/Kaikaku/epicure-cooc) · [epicure-core](https://huggingface.co/Kaikaku/epicure-core) · [epicure-chem](https://huggingface.co/Kaikaku/epicure-chem) · [어휘·자료](https://huggingface.co/datasets/Kaikaku/epicure-corpus-resources)
4. **Metapath2Vec / metapath2vec++**: Dong, Y., Chawla, N. V., & Swami, A. (2017). *metapath2vec: Scalable Representation Learning for Heterogeneous Networks*. KDD 2017. [DOI: 10.1145/3097983.3098036](https://doi.org/10.1145/3097983.3098036)
5. **FlavorDB**: Garg, N., Sethupathy, A., Tuwani, R., et al. (2018). *FlavorDB: a database of flavor molecules*. Nucleic Acids Research, 46(D1), D1210–D1216. [DOI: 10.1093/nar/gkx957](https://doi.org/10.1093/nar/gkx957)
6. **KitcheNette / FlavorDiffusion / FoodKG / RecipeGPT / Ingredient Substitution**:
   - Park, D., et al. (2019). *KitcheNette: Predicting and Recommending Food Ingredient Pairings using Siamese Neural Networks*. IJCAI 2019. [arXiv:1905.07261](https://arxiv.org/abs/1905.07261)
   - Seo, J. P. (2025). *FlavorDiffusion: Predicting Food Pairings and Chemical Interactions Using Diffusion Models*. arXiv preprint. [arXiv:2502.06871](https://arxiv.org/abs/2502.06871)
   - Haussmann, S., et al. (2019). *FoodKG: A Semantics-driven Knowledge Graph for Food Recommendation*. ISWC 2019. [DOI: 10.1007/978-3-030-30796-7_10](https://doi.org/10.1007/978-3-030-30796-7_10)
   - Lee, H. H., et al. (2020). *RecipeGPT: Generative Pre-training Based Cooking Recipe Generation and Evaluation System*. WWW 2020. [arXiv:2003.02498](https://arxiv.org/abs/2003.02498)
   - Pellegrini, C., Özsoy, E., Wintergerst, M., & Groh, G. (2021). *Exploiting Food Embeddings for Ingredient Substitution*. BIOSTEC/HEALTHINF 2021. [DOI: 10.5220/0010202000670077](https://doi.org/10.5220/0010202000670077)
7. **분자 맛 예측과 한계 및 감칠맛 시너지**:
   - Zimmermann, Y., Sieben, L., Seng, H., Pestlin, P., & Görlich, F. (2025). *A chemical language model for molecular taste prediction (FART)*. npj Science of Food. [DOI: 10.1038/s41538-025-00474-z](https://www.nature.com/articles/s41538-025-00474-z)
   - Burns, J. W., Zheng, J. W., & Green, W. H. (2026). *Matters arising: a chemical language model for molecular taste prediction*. npj Science of Food, 10, 395. [DOI: 10.1038/s41538-026-00906-4](https://www.nature.com/articles/s41538-026-00906-4)
   - Zimmermann, Y., Sieben, L., Seng, H., Pestlin, P., & Görlich, F. (2026). *Reply to Matters Arising: a chemical language model for molecular taste prediction*. npj Science of Food, 10, 396. [DOI: 10.1038/s41538-026-01233-4](https://www.nature.com/articles/s41538-026-01233-4)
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
10. **임베딩 유사도의 종류 (대체재 vs 보완재)**:
   - Microsoft Research. *Dual Embedding Space Model (DESM)* (2016). [프로젝트 페이지](https://www.microsoft.com/en-us/research/project/dual-embedding-space-model-desm)
   - *Two Is Better Than One: Dual Embeddings for Complementary Product Recommendations* (2022). [arXiv:2211.14982](https://arxiv.org/abs/2211.14982)
   - Stanford CS224W 학생 보고서 (2017). *Cooking up Food Embeddings* (반대 보고). [PDF](https://snap.stanford.edu/class/cs224w-2017/projects/cs224w-34-final.pdf)
11. **염도 기준**:
   - 「삼삼급식소」 운영·관리 지침 (국 0.6% 이하, 찌개·탕 0.8% 이하, 나트륨 환산식). [완주군 게시본](https://www.wanju.go.kr/planweb/board/download.9is?boardUid=ff8080818b024d8e018b4b7566d36658&fileUid=f815e088fecb4bc5b9e452812d9fac72)
   - Jiang, L., Shin, E.-K., Seo, J.-S., & Lee, Y.-K. (2019). *장류와 고나트륨 한식 대표 음식의 나트륨 함량 및 염도 저감화 기준치 개발*. Journal of Nutrition and Health, 52(2), 185–193. [DOI: 10.4163/jnh.2019.52.2.185](https://doi.org/10.4163/jnh.2019.52.2.185)
   - Park, Y., Yoon, J., & Chung, S.-J. (2020). *서울시내 일부 가정식, 외식과 학교급식의 국물음식 나트륨 함량 비교*. Journal of Nutrition and Health, 53(6), 663–675. [DOI: 10.4163/jnh.2020.53.6.663](https://doi.org/10.4163/jnh.2020.53.6.663)

### 공공 데이터 및 프레임워크

- 식약처 조리식품 레시피 DB `COOKRCP01`: [식품안전나라 API](https://www.foodsafetykorea.go.kr/api/openApiInfo.do?menu_grp=MENU_GRP31&menu_no=661&svc_no=COOKRCP01)
- 농림수산식품교육문화정보원 레시피 DB: [농식품 공공데이터 포털](https://data.mafra.go.kr/opendata/data/indexOpenDataDetail.do?data_id=20150827000000000464)
- 농촌진흥청 메뉴젠 음식·재료·조리 API: [공공데이터포털](https://www.data.go.kr/data/15143471/openapi.do)
- 농촌진흥청 국가표준식품성분 DB 10.4: [농식품올바로](https://www.nics.go.kr/food/kfi/fct/fctIntro/list?menuId=PS03562)
- USDA FoodData Central (CC0, 외국 재료 성분·가정용 계량 무게 보충): [FoodData Central](https://fdc.nal.usda.gov/)
- sLLM 파인튜닝: [Unsloth](https://unsloth.ai), [TRL DPOTrainer 문서](https://huggingface.co/docs/trl/dpo_trainer), [LG EXAONE 3.5](https://github.com/LG-AI-EXAONE/EXAONE-3.5), [LG EXAONE 4.0](https://github.com/LG-AI-EXAONE/EXAONE-4.0)
- 라이브러리 변경 사항: TRL `rpo_alpha` 폐기 안내 [huggingface/trl#5010](https://github.com/huggingface/trl/issues/5010) · Unsloth EXAONE 3.5 지원 [unslothai/unsloth#1406](https://github.com/unslothai/unsloth/issues/1406) · T4 추론 처리량 측정(Qwen3-4B, vLLM) [qwen3-t4-inference-engineering](https://github.com/akul-bharadwaj/qwen3-t4-inference-engineering)
- 계량 환산: 농촌진흥청 국립식량과학원 농식품올바로 「한식양념장 기초조리의 이해 → 식재료 계량하기」(양념식재료의 무게와 부피 환산표). [농식품올바로](https://www.nics.go.kr/food/kfi/hsMarinade/list_01?menuId=PS03528)
