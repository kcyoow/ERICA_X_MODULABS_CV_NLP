# TasteFit_AI 연결 준비

팀원 웹사이트([TasteFit_AI](https://github.com/keyanwu256-eng/TasteFit_AI), Streamlit)의 `contracts.py` 형식에 맞춰, 우리 쪽 계산기·데이터·요청 해석을 붙일 수 있게 준비했다. 팀원 저장소는 고치지 않았다.

## 만든 것

| 파일 | 내용 |
|---|---|
| [export_bundle.py](export_bundle.py) | 데이터 묶음 `tastefit_bundle.json`을 만든다(로컬 `data/processed/integration/`, 약 2.1 MB) |
| [tastefit_bridge.py](tastefit_bridge.py) | 팀원 `contracts`의 함수 다섯 개와 `optimizer.rebalance`가 받는 `taste_vector`·`contributions`. 표준 라이브러리만 쓴다 |
| [test_bridge.py](test_bridge.py) | 계산 일치, 요청 해석, 팀원 최적화기와 끝까지 돌리기 점검 |

**묶음에 든 것**

- **레시피**: 식약처 COOKRCP01 레시피 551개(재료 g, 조리 순서, 분류). F2 실험과 같은 조건(재료 양이 모두 g·ml, 성분을 아는 질량 90% 이상)이다.
- **시연 레시피**: 한 요리군('밥') 10개를 골라 두었다. 가지볶음밥, 봄주먹밥, 참치비빔밥롤, 새싹참치김밥, 오징어불고기김밥, 파프리카볶음밥, 봄나물밥, 밥핫도그, 꽃밥, 겨자아욱쌈밥이다.
- **재료표**: 재료 1,032개의 100 g당 나트륨·당류·유리 글루탐산·IMP·GMP·유기산과 출처. 조절 범위는 파이프라인 D 규칙을 따라 양념만 0–2.5배이고 나머지는 고정이다.
- **기준값(비율 1.0)**: 시연 10개의 중앙값이다. 나트륨 160 mg, 당류 1.92 g, 감칠맛(EUC) 0.089, 유기산 0.032(모두 100 g당). 전체 551개 기준값도 같이 들어 있다.
- **저염 대체**: 간장·된장·고추장·쌈장·굴소스·액젓 등 10개. 나트륨을 30% 줄인 가정값이다.
- **더하기 재료**: 맛을 올리는 요청일 때만 그 맛의 재료 하나(소금·설탕·식초·표고버섯가루)를 총량의 10%까지 더한다.

## 점검 결과

`.venv/bin/python integration/test_bridge.py --teammate <TasteFit_AI 폴더>`로 확인했다.

| 점검 | 결과 |
|---|---|
| 계산이 우리 계산기(`src/kr_calc.py`)와 같은가 | 레시피 551개에서 가장 큰 상대 차이 5e-16(같음) |
| 요청 해석(규칙): F2 요청 문장 | 32/32 정확히 맞음 |
| 요청 해석(규칙): 팀원의 평가 요청 40개 | 40/40 기대와 같음. 기대값은 문장을 읽고 사람이 정했다(제약·염도 상한 포함) |
| 팀원 최적화기와 끝까지(시연 10개 × 요청 6개) | 60번 모두 해를 찾음. 방향 60/60, 크기 오차 ≤ 5%p 56/60, 다른 맛 변화 ≤ 5% 38/60, 모두 통과 37/60. 글 검사 문제 0 |
| JSON 연결(`adapters.JsonTeammateAdapter(bridge.call)`) | 맛 계산, 요청 해석, 최적화, 글쓰기, 검사 모두 동작 |

## app.py에 붙이는 법

`tastefit_bridge.py`와 `tastefit_bundle.json`을 `app.py` 옆에 두고, 모의 데이터 대신 아래를 쓴다.

```python
from tastefit_bridge import Bridge
bridge = Bridge.load("tastefit_bundle.json")
MASTER = bridge.master()
RECIPES_BY_CUISINE = {"한식(밥)": bridge.recipes(demo=True)}   # bridge.recipes(demo=False)면 551개

# 슬라이더와 자연어 모두 같은 최적화기를 쓴다
applied_target = TargetSpec(changes)                              # 슬라이더
applied_target = bridge.parse_request(text, original)             # 자연어(ValueError면 안내 문구)
applied_result = rebalance(original, applied_target, MASTER, bridge.taste_vector, bridge.substitutions,
                           bridge.additions_for(original, applied_target), bridge.contributions)
writeup = bridge.write_recipe(original, applied_result)           # 조리 순서와 바꾼 이유(숫자는 계산값)
issues = bridge.check_recipe(writeup, applied_result)             # 비어 있으면 통과
show_comparison(bridge.taste_vector(original), target, adjusted.taste if adjusted else None)
```

`demo_change_summary` 대신 `writeup.reasons`를 보여 주면 된다.

## 팀원에게 전할 점

1. **다른 맛 지키기.** 지금 최적화기는 요청하지 않은 맛의 가중치가 0.1이고, 신맛은 요청할 때만 본다. 그래서 60번 중 단맛 4번, 감칠맛 11번, 신맛 8번이 5% 넘게 바뀌었다.
   - 가중치를 1.0으로 올리고 신맛을 늘 넣으면 단맛 1번, 신맛 0번으로 줄고, 모두 통과가 37번에서 43번으로 는다. 크기 오차 통과는 56번에서 54번으로 조금 준다. 이 비교는 팀원 코드의 사본에서만 해 봤다.
   - 감칠맛 11번은 그대로다. 간장·된장을 줄이면 감칠맛도 함께 줄기 때문이다. 짠맛을 내릴 때 표고버섯가루 더하기를 허용할지 정해야 한다.
2. **쓴맛은 계산하지 않는다.** 비율은 `None`, 신뢰도는 '계산하지 않음'으로 준다.
3. **염도(`salinity_pct`)는 소금 환산 %다.** 계산은 나트륨(mg/100 g) × 2.54 ÷ 1000이다.
4. **재료 이름 일부에 소제목이 붙어 있다.** 식약처 원문 때문이다(예: 토마토소스토마토). 성분은 계산기와 같게 계산된다.
5. **요청 해석은 규칙이 먼저다.** 기본 변화량은 '조금' 15%, '많이' 30%, 말이 없으면 20%, '아주 조금' 10%다. 규칙으로 못 읽으면 LLM(설정했을 때)에 넘기고, 그래도 안 되면 안내 문구를 낸다.

## LLM

- **웹사이트에서 LLM이 하는 일은 작다.** 재료 g과 맛 변화는 계산기와 최적화기가 정한다. LLM은 규칙으로 못 읽은 요청을 해석하고 조리 순서 글을 다듬는 데만 쓴다. 그래서 Qwen3.5-4B로 충분하다. 파인튜닝한 27B도 대체 벤치에서 4B와 같았다.
- **연결 방법.** OpenAI 호환 서버(Ollama, vLLM 등)의 주소를 `TASTEFIT_LLM_BASE_URL`, 모델 이름을 `TASTEFIT_LLM_MODEL`로 주면 된다. 주지 않으면 규칙과 틀 문장만 쓰고 그대로 동작한다. 아래 두 방법은 공식 문서를 보고 적었고, 아직 실행해 보지 않았다.
  - **노트북에서(Ollama).** `qwen3.5:4b`는 약 3.3–4.0 GB다. `ollama pull qwen3.5:4b`로 받은 뒤 `TASTEFIT_LLM_BASE_URL=http://localhost:11434/v1`, `TASTEFIT_LLM_MODEL=qwen3.5:4b`로 둔다.
  - **GPU 서버에서(vLLM 0.17 이상, 16 GB GPU 하나).** `vllm serve Qwen/Qwen3.5-4B --language-model-only --default-chat-template-kwargs '{"enable_thinking": false}'`로 띄운다. 우리 LoRA 어댑터도 `--enable-lora --lora-modules 이름=어댑터폴더`로 함께 올릴 수 있다.
  - Qwen3.5는 기본으로 생각 글(`<think>…</think>`)을 먼저 쓴다. 연결 모듈은 이 글을 지우고 읽는다.
- **라이선스.** Qwen3.5-4B와 Qwen3.8-27B는 Apache-2.0이다. 우리 대체 어댑터는 Recipe1M에서 나온 데이터로 학습했는데, Recipe1M은 비상업 연구·교육용이다. 수업 시연에는 쓸 수 있지만 상업 서비스에는 쓰지 않는다.
- **Colab은 웹 서비스 서버로 쓰면 안 된다.** Colab FAQ가 'web service offerings'를 금지한다. LLM을 붙이려면 로컬 실행(Ollama 등)이나 Modal 같은 서버가 필요하다. 설치와 비용은 따로 정한다.

## 다시 만들기

```bash
.venv/bin/python integration/export_bundle.py
.venv/bin/python integration/test_bridge.py --teammate <TasteFit_AI 폴더>
```
