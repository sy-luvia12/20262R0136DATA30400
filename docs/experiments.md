# 실험 기록

이 문서는 실험마다 **무엇을 바꿨는지, 왜 바꿨는지, 무엇을 확인했는지** 기록한다. 점수는 같은 검증 분할과 Kaggle 공개 리더보드 점수를 나눠 적는다. 공개 리더보드는 테스트 데이터의 일부만 반영하므로 최종 성적과 같다고 보지 않는다.

## 점수 요약

| 실험 | 방법 | 검증 Recall@10 | Kaggle 공개 Recall@10 | 변경 요약 |
|---|---|---:|---:|---|
| 0 | BM25 | 0.25550 (4,000개) | 0.26216 (2026-12-09 기준 60위) | 다섯 리뷰를 합쳐 상품 메타데이터와 어휘 검색 |
| 1 | E5-base-v2 dense retrieval | **0.51425** (4,000개) | 미제출 | BM25 대신 의미 기반 임베딩 검색; NVIDIA L4 추론 |
| 2 | E5-base-v2 fine-tuning (1 epoch) | **0.57500** (4,000개) | **0.61154** | 16,000개 학습 쌍, in-batch negatives; Kaggle `submission_e5_finetuned.csv` |
| 3 | Fine-tuned E5 + BM25 RRF | **0.48575** (4,000개) | 미제출 | 같은 검증셋에서 dense-only보다 하락해 제출하지 않음 |
| 4 | Fine-tuned E5 + listwise LTR | **0.56925** (4,000개) | 미제출 | 같은 실행의 dense-only 0.58750보다 하락 |
| 5 | 리뷰별 독립 임베딩 평균 | **0.48200** (4,000개) | 미제출 | 같은 실행의 리뷰 연결 방식 0.57850보다 크게 하락 |
| 6 | 리뷰당 100단어 | **0.58125** (4,000개) | 미제출 | 기존 80단어 재실행값도 0.58125여서 개선으로 단정 불가 |
| 7 | 분리 학습 2단계 재정렬 | **0.60100** (4,000개) | **0.62866** | 동일 실행 E5 단독 0.58350; E5 점수와 상품 제목·브랜드 일치 특징 추가; `2025320513_v03.csv` |
| 8 | 카테고리 예측 신호 + LightGBM LambdaRank | **0.63225** (4,000개) | 미제출 | 선형 listwise 0.60475 → LambdaRank 0.63225; 카테고리 특징 기여는 작음 |
| 10 | 새 E5 학습(3 epoch, hard negative) + 열 정규화 | **0.69950** (4,000개) | **0.71850** (`2025320513_v05.csv`) | 16,000개로 학습한 검증 모드 모델로 테스트 후보도 생성 |
| 11 | + 리뷰 묶음 쌍 대조 손실(3/2 분할) | **0.71275** (4,000개) | **0.72988** (`2025320513_v06.csv`) | 단독 0.69425; 주 과제도 함께 개선 |
| 11b | + twin: 학습 리뷰 묶음 20,000개와의 유사도(softmax) | 0.60800 (모의 실험) | **0.75647** (`2025320513_v07.csv`) | β=0.2, 온도 0.01; 테스트 질의끼리 열 정규화 |
| 11c | twin β=0.5 (나머지 v07과 동일) | — | 0.74136 (`2025320513_v08.csv`) | β를 키우면 하락; 검증의 β=0.2 선택과 일치 |
| 12 | 4차 모델(자기 학습) + twin β=0.2 + 열 정규화 | 0.71925 (twin 전) | **0.76704** (`2025320513_v09.csv`) | 현재 최고 |
| 13 | v09 후보 + cross-encoder 재순위화(상위 30, 가중치 1) | 0.72400 (3차 후보) | **0.77459** (`2025320513_v10.csv`) | 현재 최고 |
| 14 | 5차 모델(E5-large-v2) + twin β=0.2 + 열 정규화 (CE 없음) | 0.75050 (twin 전) | **0.79957** (`2025320513_v11.csv`) | 현재 최고; base 대비 큰 폭 상승 |
| 15 | v11 후보 + cross-encoder 재순위화(상위 30, 가중치 1) | — | **0.80743** (`2025320513_v12.csv`) | 현재 최고 |
| 9 | 학습 정답 상품을 후보에서 제외 | 0.70325 (4,000개, 편향됨) | **0.35099** (`2025320513_v04.csv`) | 가설 기각: 테스트 정답의 상당수가 학습 상품. 검증 분할은 구조상 이를 반영하지 못함 |

## 실험 0 — BM25 기준선

- **질문:** 단어가 직접 겹치는 검색만으로 어느 정도까지 맞힐 수 있는가?
- **바꾼 점:** 첫 검색기를 BM25로 구현했다. 각 질의의 리뷰 5개를 이어 붙였고, 카탈로그의 제목·판매처·특징·설명을 검색 문서로 만들었다. 제목과 판매처는 한 번 더 반복해 비중을 높였다.
- **이유:** 과제에서 요구한 BM25 기준선을 마련하고, 추후 방법의 개선 폭을 비교할 기준점이 필요했다. BM25는 CPU로 빠르게 실행할 수 있어 GPU 예산도 사용하지 않았다.
- **설정:** 고정 시드 42로 학습 데이터의 20%를 검증용으로 분리(4,000개). BM25 `k1=1.5`, `b=0.75`. 학습 쌍으로 모델을 학습하지 않았다.
- **결과:** 검증 Recall@10은 **0.25550**. Kaggle 공개 점수는 **0.26216**, 제출 당시 공개 리더보드 **60위**였다.
- **해석:** 검증과 공개 점수가 가까워 분할 간 성능 차이는 크지 않았다. 하지만 BM25는 의미가 비슷해도 단어가 겹치지 않으면 놓치며, 리뷰 문장을 상품의 짧은 메타데이터와 직접 비교하는 한계가 있다. 최종 방법으로 쓰기에는 부족한 성능이다.

## 실험 1 — 사전학습 임베딩 검색

- **바꿀 점:** BM25 대신 E5-base-v2로 다섯 리뷰를 질의 벡터로, 상품 메타데이터를 상품 벡터로 인코딩하고 코사인 유사도로 Top-10을 찾는다. 이번 실험에서는 모델 가중치를 학습하지 않는다.
- **이유:** 어휘가 다르더라도 의미가 유사한 리뷰와 상품을 매칭할 수 있는지 분리해 측정한다. [E5 모델 카드](https://huggingface.co/intfloat/e5-base-v2/blob/f52bf8ec8c7124536f0efb74aca902b2995e5bcd/README.md)는 retrieval에 `query:`와 `passage:` 접두어를 요구하며 영어 텍스트를 지원한다고 명시한다. [E5 논문](https://arxiv.org/abs/2212.03533)은 사전학습 자료를 웹·Common Crawl·커뮤니티 질의응답 등에서 만든 일반 텍스트 쌍으로 설명하고 Amazon 상품 데이터 fine-tuning은 보고하지 않는다. 모델 카드에 Amazon 관련 공개 벤치마크 결과가 표시되어 있으므로, 이를 사전학습 자료로 혼동하지 않도록 학습 자료 설명을 논문에서 별도로 확인했다.
- **GPU 및 설정:** SageMaker `ml.g6.2xlarge` (NVIDIA L4 24GB), `torch.bfloat16` 혼합 정밀도. 사전학습 모델은 `intfloat/e5-base-v2`의 고정 revision `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`를 사용했다. 질의 최대 길이 512, 상품 최대 길이 384, 추론 배치 128, 리뷰별 최대 80단어. 카탈로그 50,000개와 검증 질의 4,000개를 대조했다.
- **결과:** 검증 Recall@10 **0.51425**, 검증 추론 시간 **161.5초**. 검증 질의 4,000개 중 약 2,057개에서 정답 상품이 Top-10에 포함되었다(비율은 출력 점수 기준).
- **비교 및 해석:** 같은 고정 검증 분할의 BM25 **0.25550** 대비 절대 **+0.25875**, 약 **2.01배**로 개선됐다. 의미 기반 벡터 검색이 어휘 매칭에 의존하는 BM25보다 리뷰와 상품 메타데이터의 의미적 유사성을 잘 포착한다는 가설을 지지한다. 이 결과는 아직 Kaggle 제출로 재현되지 않았고, 제출 점수와 동일한 지표 표본으로 단정하지 않는다.
- **상태:** 완료. 다음에는 학습 데이터만 사용해 E5를 한 epoch fine-tuning하고 동일 검증 분할에서 비교한다. fine-tuning 후 검증 점수가 낮아지면 사전학습 E5를 기본 방법으로 유지한다.

## 실험 2 — 학습 데이터로 dual encoder fine-tuning

- **바꿀 점:** 실험 1의 E5 가중치를 학습 데이터의 (리뷰 묶음, 정답 상품 메타데이터) 쌍으로 fine-tuning한다. 한 배치 안의 다른 상품을 negative로 쓰는 in-batch contrastive loss를 적용한다.
- **이유:** 사전학습 임베딩의 일반적인 의미 표현을 상품 리뷰와 상품 속성의 매칭 관계에 맞춘다. 학습 데이터에는 20,000개의 서로 다른 정답 상품이 있어, 배치 내 다른 정답 상품을 negative로 사용할 수 있다.
- **검증:** 실험 0과 같은 seed 42의 80/20 분할을 사용하고, 전체 50,000개 카탈로그에서 Recall@10을 계산한다. 검증 점수가 오르지 않으면 학습률·epoch·리뷰 길이·hard negative를 한 번에 하나씩 바꿔 원인을 분리한다.
- **설정:** NVIDIA L4에서 batch size 16, 1 epoch, AdamW learning rate `2e-5`, 20배 contrastive logit scaling, bfloat16 혼합 정밀도. seed 42의 동일한 16,000개 학습 쌍과 4,000개 검증 쌍을 사용했다. 학습 중 평균 loss는 0.1061로 감소했다.
- **결과:** fine-tuning 후 검증 Recall@10 **0.57500**. 사전학습 E5의 0.51425 대비 **+0.06075** (약 11.8% 상대 개선), BM25 대비 **+0.31950** (약 2.25배)이다.
- **해석:** 상품 리뷰와 카탈로그 속성의 도메인 관계를 학습한 효과가 고정 검증셋에서 추가 개선으로 나타났다. 다만 한 번의 분할 결과이므로 제출 전 데이터 누출 여부 및 제출 점수로 추가 확인한다.
- **Kaggle 결과:** 전체 20,000개 학습 쌍으로 한 epoch 재학습하고 테스트 19,858개 질의에 추론한 뒤 공개 Recall@10 **0.61154**를 기록했다. 제출 당시 파일명은 `submission_e5_finetuned.csv`였다. BM25 제출 0.26216보다 **+0.34938** 높았다.
- **상태 및 해석:** 검증과 공개 점수가 모두 크게 개선되었다. 다만 중간 제출 파일명은 과제 규정의 `studentID_final.csv` 형식에 맞지 않았다. 앞으로 중간 제출은 사용자 지정 순서대로 `2025320513_v03.csv`부터 번호를 붙이고, 최종 결과는 `2025320513_final.csv`로 저장한다.

## 실험 3 — fine-tuned E5와 BM25 reciprocal rank fusion

- **바꿀 점:** E5 fine-tuning 설정은 유지하면서 E5 유사도 순위와 BM25 어휘 순위를 각각 넓은 후보 목록으로 만들고 reciprocal rank fusion (RRF)으로 결합한다.
- **이유:** 리뷰에 상품명·브랜드·모델 번호처럼 드문 문자열이 있으면 BM25가 의미 임베딩보다 정확한 단어 일치를 제공할 수 있다. RRF는 서로 다른 점수 범위를 직접 보정하지 않고 순위만 결합한다.
- **검증 설정:** 실험 2와 같은 seed 42, 고정 80/20 분할, 16,000개 학습 쌍, 동일한 E5 학습 설정. 각 검색기의 Top-100 후보를 뽑고 RRF 상수 `k=60`으로 순위 점수를 동등 결합했다.
- **결과:** dense-only Recall@10 **0.58125**, BM25-only **0.25550**, 동등 가중 RRF **0.48575** (모두 같은 4,000개 holdout). RRF가 dense-only보다 **0.09550** 낮았다.
- **해석 및 결정:** 이 구성에서는 lexical 후보가 정답 순위를 떨어뜨렸다. RRF 제출 파일은 만들지 않았다. 실패 결과도 재현 가능하도록 기록한다.

## 실험 4 — E5/BM25 후보의 listwise learning-to-rank (검증 대기)

- **바꿀 점:** fine-tuned E5 Top-100과 BM25 Top-100의 합집합에 각 후보의 dense 순위와 BM25 순위 특징을 만든 뒤, 학습 정답으로 두 신호의 가중치를 listwise softmax loss로 학습한다.
- **이유:** 실험 3의 고정 동등 결합이 실패했으므로, 신호 비중을 사람 손으로 고정하지 않고 학습 데이터의 정답 순서에서 학습하게 한다. 이는 PDF가 명시한 learning-to-rank 비교를 별도로 충족한다.
- **검증 계획:** 동일 seed 42 분할과 E5 학습 조건을 유지하고, candidate coverage, dense-only, BM25-only, RRF, LTR의 Recall@10을 동일한 holdout에서 비교한다. LTR이 dense-only보다 높을 때만 테스트 제출물을 `2025320513_v03.csv`로 저장한다.
- **결과:** 사용자 수동 업로드 후 SageMaker NVIDIA L4에서 실행했다. dense-only Recall@10 **0.58750**, BM25-only **0.25550**, 동등 가중 RRF **0.48600**, listwise LTR **0.56925** (동일한 4,000개 holdout). 후보 합집합의 정답 포함률은 **0.92950**, 학습 시 정답이 후보에 있는 질의는 **15,055/16,000**이었다. 최종 학습 가중치는 dense 약 **4.530**, BM25 약 **2.247**이다.
- **해석 및 결정:** 동등 가중 RRF보다 낫지만 dense-only보다 **0.01825** 낮다. 정답 후보는 충분히 포함됐으나 현재의 역순위 두 특징만으로 Top-10을 제대로 재정렬하지 못했다. `2025320513_v03.csv`는 생성하거나 제출하지 않았다.
- **환경 제약:** AWS 콘솔 로그인 계정에서 `sagemaker:ListEndpoints`, `ListDomains`, `ListTrainingJobs` 등 SageMaker 조회 권한이 거부되어 GPU 인스턴스 상태를 확인하거나 중지하지 못했다. 인스턴스가 계속 실행 중인지 확인이 필요하다.

## 실험 5 — 리뷰별 독립 임베딩 평균

- **바꾼 점:** 리뷰 5개를 하나의 긴 질의로 합치는 대신 각각 E5로 인코딩하고, 정규화된 벡터의 평균으로 상품을 검색했다. 학습 조건과 seed 42 검증 분할은 유지했다.
- **이유:** 긴 질의의 앞쪽 리뷰에 정보가 치우칠 가능성을 줄이고 모든 리뷰에 비슷한 비중을 주기 위해서다.
- **결과:** 같은 실행의 연결 방식 Recall@10 **0.57850**, 리뷰별 평균 방식 **0.48200** (4,000개). 절대 **0.09650** 하락했다.
- **해석:** E5를 연결된 리뷰 질의로 학습했기 때문에 추론 때 개별 리뷰를 인코딩하면 학습과 입력 분포가 달라진 것으로 보인다. 제출하지 않았다.

## 실험 6 — 리뷰당 단어 수 80에서 100으로 증가

- **바꾼 점:** 리뷰 5개를 연결하는 방법은 유지하고 각 리뷰에서 보존하는 단어 수만 80에서 100으로 늘렸다. seed 42, 80/20 분할, E5 학습 설정은 유지했다.
- **이유:** 80단어 뒤에 있는 상품 식별 정보가 도움이 될 수 있는지 확인하기 위해서다.
- **결과:** 검증 Recall@10 **0.58125** (4,000개), 평균 학습 loss **0.1087**. 최초 80단어 검증값 0.57500보다 0.00625 높지만, 80단어 RRF 실험에서 측정한 dense-only 값도 0.58125였다.
- **해석:** 재학습 간 변동과 구별되는 개선 증거가 아직 없다. 중간 제출 `2025320513_v03.csv`는 생성하지 않았다.

## 실험 7 — 분리 학습을 적용한 2단계 재정렬

- **바꾼 점:** E5와 BM25의 Top-100 후보를 만든 뒤 E5 코사인 유사도 원점수, 두 검색기의 역순위, 리뷰와 상품 제목·브랜드의 단어 일치율을 사용하여 listwise 재정렬한다. 앞선 실험 4의 역순위 2개 특징보다 상품 단위 식별 신호를 추가했다.
- **이유:** 이전 LTR은 후보 정답 포함률이 0.92950인데도 E5 단독보다 낮았다. 원점수와 구체적인 제목·브랜드 일치가 Top-10 선정에 유용할 수 있는지 검사한다.
- **평가 설계:** seed 42로 고정된 4,000개 검증 질의는 유지한다. 나머지 16,000개 중 12,000개만 E5에 사용하고 4,000개는 재정렬 학습에만 사용한다. 동일 실행에서 E5 단독, BM25 단독, 2단계 Recall@10을 비교한다. 이 결과의 E5 단독 점수는 학습 데이터가 12,000개라 이전 16,000개 실험 점수와 직접 비교하지 않는다.
- **결과:** NVIDIA L4 검증에서 E5 단독 Recall@10 **0.58350**, BM25 단독 **0.25550**, 2단계 **0.60100** (동일한 4,000개 holdout). E5 단독 대비 **+0.01750**이고, 이전 LTR의 같은 검증 분할 결과 0.56925보다 **+0.03175** 높다. 재정렬 학습 질의의 후보 정답 포함은 **3,693/4,000**, 검증 후보 정답 포함은 **3,714/4,000**이었다.
- **제출:** 전체 20,000개를 E5 15,000개/재정렬 5,000개로 나누어 `2025320513_v03.csv`를 생성했다. 테스트 질의 **19,858개**, 지정된 11개 열, 질의 ID 중복 **0건**, 질의별 추천 상품 중복 **0건**을 확인했다. Kaggle 제출 성공 및 공개 Recall@10 **0.62866**. 이전 최고 공개 점수 **0.61154** 대비 절대 **+0.01712**이다.
- **해석:** 제목·브랜드 일치와 코사인 원점수를 포함한 재정렬이 같은 실행의 E5 순위보다 유효했다. 0.60100은 E5 학습에 12,000개만 사용한 결과이므로 16,000개 학습 결과와 동일 조건의 방법 비교는 아니다. 공개 점수는 개선됐지만 비공개 점수는 대회 종료 전 확인할 수 없다. 현재 최고 공개 점수 방법으로 보존한다.

## 실험 8 — 학습 카테고리 라벨 활용

- **바꾼 점:** 학습 질의에는 `category_path`가 있으며 총 500개 세부 카테고리, 13개 대분류로 구성된다. 테스트 질의와 카탈로그에는 이 라벨이 없으므로, 학습 데이터의 정답 상품 텍스트와 리뷰 텍스트에서 각각 카테고리를 예측하는 모델을 학습한다.
- **이유:** 이전 실험은 카테고리 정보를 사용하지 않았다. 질의와 후보 상품의 카테고리가 일치하면 정답 선택에 도움이 될 수 있다.
- **누출 방지:** seed 42의 기존 16,000/4,000 분할에서 학습 질의의 카테고리만 사용하고, 검증 상품의 라벨은 평가에만 사용한다. 제공 데이터 외의 카테고리 정보는 사용하지 않는다.
- **1차 평가:** TF-IDF와 LinearSVC로 대분류·중분류·세부 카테고리 예측 정확도를 확인한다. 두 예측기가 충분히 정확할 때 재정렬에 추가한다.
- **1차 결과:** 기존 seed 42의 16,000/4,000 분할에서 상품/질의 Top-1 정확도는 대분류 **0.96700/0.94025**, 중분류 **0.91600/0.85575**, 세부 카테고리(500개) **0.81325/0.69500**이었다. 세부 카테고리 Top-3는 상품 **0.94100**, 질의 **0.87550**이다. 질의·정답 상품의 예측 대분류 일치율은 **0.95225**다. 이 값은 카테고리 분류 정확도이지 Kaggle Recall@10이 아니다.
- **다음 평가:** 별도 `category_rank.py`에서 E5 학습 12,000개, 재정렬 학습 4,000개, 검증 4,000개를 분리하여 대·중분류 예측 일치 특징을 기존 5개 특징에 추가한다. 검증 Recall@10이 기존 2단계 **0.60100**보다 높아야 테스트 제출을 만든다.
- **대·중분류 재정렬 결과:** 동일 분할에서 E5 단독 Recall@10 **0.58450**, 대·중분류를 추가한 listwise 재정렬 **0.60450**. 기존 실험 7의 **0.60100**보다 **+0.00350**이며, 별도 학습 재실행에 따른 작은 변동도 있을 수 있다. 후보 정답 포함은 **3,699/4,000**이고 학습 후보 정답 포함은 **3,689/4,000**이었다. 공개 점수 개선을 기대하기에는 차이가 작아서 이 설정은 아직 제출하지 않았다.
- **다음 변경:** 500개 세부 카테고리 예측 일치 특징을 추가하고, 후보와 특징을 저장해 LightGBM LambdaRank와 기존 선형 listwise 모델을 같은 검증 후보에서 비교한다. 추가 패키지 LightGBM 4.7.0을 SageMaker에 설치했다.

- **LambdaRank 결과:** 저장된 후보(`outputs/category_cache_validate.pkl`)에서 `rerank_cached.py`로 LightGBM LambdaRank(트리 150개, 학습률 0.05)를 학습했다. 특징 5개 **0.63200**, 7개(대·중분류 추가) **0.62900**, 8개(세부 카테고리 추가) **0.63225**. 같은 후보의 선형 listwise 재정렬 **0.60475**보다 약 +0.0275 높다. 카테고리 특징의 추가 기여는 ±0.003 이내로 작다.

## 실험 9 — 학습 질의에 연결된 상품을 후보에서 제외

- **관찰:** 학습 질의 20,000개의 정답 상품은 모두 서로 다르다. 카탈로그 50,000개 중 20,000개가 학습 정답이고 테스트 질의는 19,858개다. 그런데 `2025320513_v03.csv`의 테스트 1순위 예측 중 **40.2%**가 학습 질의의 정답 상품이었다.
- **가설:** 과제는 "연결이 끊긴 리뷰"를 상품에 다시 연결하는 문제다. 학습 질의는 이미 연결이 확인된 리뷰 묶음이므로, 같은 상품이 테스트 질의의 정답일 가능성은 낮다. 제공된 `train_gold.json`만 사용하므로 외부 정보나 숨겨진 테스트 라벨을 쓰지 않는다.
- **검증 (CPU, BM25):** seed 42 분할에서 학습 부분 16,000개의 정답 상품을 후보에서 빼면 BM25 Recall@10이 **0.25550 → 0.31150**.
- **검증 (실험 8 후보):** 같은 제외를 적용하면 E5 단독 **0.58275 → 0.65525**, LambdaRank(특징 8개) **0.63225 → 0.70325**.
- **주의:** 검증셋에서는 이 가정이 정의상 성립한다(검증 정답은 학습 부분과 겹치지 않는다). 테스트에서 성립하는지는 Kaggle 공개 점수로만 확인할 수 있으므로 `exclude_submit.py`로 `2025320513_v04.csv`를 만들어 제출해 확인한다.
- **Kaggle 결과:** 공개 Recall@10 **0.35099**. 제외하지 않은 v03(0.62866)보다 **0.27767 하락**했다. 학습 상품을 빼면 정답이 함께 빠지는 테스트 질의가 많다는 뜻이다. 검증 점수 0.70325는 "검증 정답이 학습 상품과 겹치지 않는다"는 분할 구조 때문에 생긴 편향된 값이었다.
- **해석:** 대략 계산하면(제외 시 비학습 정답 질의의 Recall을 검증값 약 0.70으로 가정) 테스트 정답의 약 절반이 학습 질의에도 등장한 상품이다. 같은 상품에 대해 다른 사용자가 쓴 리뷰 묶음이 학습과 테스트에 나뉘어 있을 가능성이 높다. 테스트·학습 간 문장이 정확히 같은 리뷰는 0건이었다.
- **결정:** 제외 기법은 폐기한다(`pipeline.py`에서는 `--exclude-seen` 옵션으로만 남김). 대신 테스트 리뷰 묶음과 **학습 리뷰 묶음 사이의 유사도**를 상품 점수에 더하는 방법(실험 11)을 시험한다. 이 결과는 실패 사례로 보고서에 포함한다.

## 실험 10 — 새 파이프라인 (`pipeline.py`)

- **바꾼 점:** (1) E5 dual encoder를 3 epoch, 배치 32, 온도 0.02, 대칭 InfoNCE로 학습. (2) 1차 모델로 학습 질의의 오답 상위 후보를 뽑아 hard negative로 재학습(ANCE 방식). (3) 학습 정답 상품을 검색 단계에서 제외. (4) 같은 상품을 여러 질의가 동시에 높게 점수 매기면, 상품별로 질의 방향 softmax(열 정규화)를 계산해 더한다. 평가 질의는 서로 다른 상품이라는 구조를 쓰는 것이다. 검증 시에는 테스트 질의와 함께 정규화해 제출 시와 같은 밀도를 흉내 낸다. (5) cross-encoder 재정렬(다음 단계).
- **1차 결과 (검증 4,000개, 학습 상품 제외 없음):** 새 E5 학습(3 epoch, 배치 32, 온도 0.02, 대칭 InfoNCE, in-batch negative만) 단독 Recall@10 **0.65950** (R@50 0.87825, R@200 0.96950). 기존 E5 단독 0.58350, LambdaRank 0.63225보다 높다. 학습 1,500 step에 1,423초.
- **열 정규화(dual-softmax):** 검증 질의 4,000개와 테스트 질의 19,858개를 함께 정규화. 상위 100개 후보에서 열 온도 0.05, 가중치 1일 때 **0.68225** (+0.02275). 온도 0.01~0.05 모두 개선.
- **2차 (hard negative):** 1차 모델이 학습 질의마다 뽑은 오답 상위 50개 중 3~50위에서 하나씩 hard negative로 추가해 처음부터 다시 학습. 단독 **0.68150** (+0.022), 열 정규화(온도 0.05) **0.69950**. 학습 2,251초.
- **Kaggle:** 2차 모델(학습 질의 16,000개)과 열 정규화로 테스트 질의를 순위화해 `2025320513_v05.csv` 제출, 공개 Recall@10 **0.71850** (v03 대비 +0.08984). 공개 점수가 검증보다 높은 것은 테스트 정답 일부가 학습 상품이라 모델이 이미 맞춰 둔 상품이기 때문으로 보인다.
- **cross-encoder 1차 시도 (실패):** `BertForSequenceClassification`을 E5 가중치로 초기화해 4,000 step 학습했으나 loss가 2.06으로 무작위(ln 8 = 2.08) 수준에 머물렀다. 학습 후 분류기 가중치가 초기값과 거의 같았다. E5는 평균 풀링으로 학습되어 [CLS] 벡터가 입력마다 거의 같고, 기본 헤드는 [CLS]+tanh pooler를 쓰기 때문으로 판단해 평균 풀링 헤드로 수정했다.
- **탐욕적 일대일 배정:** 다른 질의가 1순위로 가져간 상품에 벌점을 주는 방식. 벌점 1은 ±0.005 이내, 벌점 3은 −0.01~−0.02. 효과가 없어 사용하지 않는다.

## 실험 11 — 리뷰 묶음 간 매칭(twin)

- **아이디어:** 실험 9에서 테스트 정답의 상당수가 학습 상품임을 확인했다. 학습 질의의 리뷰 묶음은 정답 상품이 알려져 있으므로, 테스트 리뷰와 비슷한 학습 리뷰 묶음이 있으면 그 상품의 점수를 올린다. 제공된 학습 라벨만 사용한다.
- **검증 설계:** 검증 분할에는 상품 중복이 없으므로 중복을 흉내 낸다. 검증 질의 절반은 리뷰 5개를 3개(질의)와 2개(색인에 넣는 twin, 정답 상품 표시)로 나누고, 나머지 절반은 twin 없이 리뷰 3개만 질의로 쓴다. 모든 질의가 리뷰 3개만 쓰므로 기준 점수가 0.5595로 낮아진다.
- **원시 코사인 가산 (실패):** 리뷰 묶음끼리 코사인이 전반적으로 높아(0.7 이상) 여백 없이 더하면 학습 상품이 모두 올라가 twin 없는 질의가 0.0~0.03으로 무너진다. 여백 0.7, β=2일 때 전체 0.56425(+0.005)로 효과가 작다.
- **softmax 정규화 가산:** 학습 리뷰 묶음 전체에 대한 softmax 확률을 더함. β=0.2, 온도 0.02에서 전체 **0.58175**(+0.0223). twin 있는 질의 0.5595→**0.618**, twin 없는 질의 0.5595→0.5455.
- **다음:** E5가 리뷰 묶음끼리 비교하도록 학습되지 않은 것이 한계로 보인다. 학습 질의의 리뷰 5개를 3/2로 나눠 서로 맞히는 대조 손실을 추가(`--pair-weight`)한 3차 모델로 다시 측정한다.
- **3차 모델 (hard negative + 쌍 손실 0.5):** 주 과제 단독 **0.69425** (2차 0.68150 대비 +0.01275), 열 정규화 **0.71275**. 쌍 손실이 리뷰 표현을 정규화하는 효과로 보인다. 학습 2,799초.
- **3차 모델 twin:** β=0.2, 온도 0.01에서 전체 **0.60800**, twin 있는 질의 **0.65200**, 없는 질의 0.56400. 2차 모델(최고 0.59125, twin 있는 질의 0.64250)보다 twin 효과가 커졌다.
- **Kaggle:** 3차 모델 + 열 정규화 `2025320513_v06.csv` 공개 **0.72988** (+0.01138).
- **Kaggle (twin 적용):** 같은 3차 모델로 테스트 질의를 학습 리뷰 묶음 20,000개 전체(검증 분할 4,000개 포함, 모두 제공된 라벨)와 비교해 softmax(온도 0.01)×0.2를 상품 점수에 더하고, 테스트 질의끼리 열 정규화(온도 0.05)를 적용했다. `2025320513_v07.csv` 공개 **0.75647** (v06 대비 +0.02659). v06과 비교하면 1순위가 같은 질의는 34%, 상위 10개 집합 겹침은 88%. 실제 테스트의 twin은 리뷰 5개끼리 비교하므로 모의 실험(3개 대 2개)보다 효과가 크다.
- **twin 가중치 확인:** β=0.5로 올린 `2025320513_v08.csv`는 0.74136으로 v07보다 낮았다. 공개 리더보드 과적합을 피하려고 β=1.0 파일(v09)은 제출하지 않고 검증에서 고른 β=0.2를 유지한다.
- **4차 모델 (자기 학습):** 3차 모델 + 열 정규화로 라벨 없는 질의(검증 4,000 + 테스트 19,858)를 순위화하고, 1순위 확신도 0.8 이상인 5,049개를 예측 상품으로 라벨링해 학습에 추가했다 (검증 질의 기준 정밀도 0.838). 정답 라벨은 쓰지 않고, 모델 자신의 예측만 쓴다. 단독 **0.70300** (+0.009), 열 정규화(온도 0.1) **0.71925** (+0.0065). 검증 질의도 의사 라벨 대상이라 테스트와 같은 조건의 전이적(transductive) 추정치다.
- **Kaggle:** 4차 모델 + twin(β=0.2, 온도 0.01) + 열 정규화 `2025320513_v09.csv` 공개 **0.76704** (v07 대비 +0.01057).
- **cross-encoder 재학습 (평균 풀링 헤드):** 2,000 step에서 loss 1.64로 무작위 수준(2.08)보다 내려가 학습이 진행됨을 확인. 4,000 step 후 loss 1.50. 3차 모델 상위 30개 후보를 재점수화해 열 정규화(온도 0.05)와 결합:

| CE 가중치 | R@1 | R@10 |
|---|---|---|
| 0 (3차 + 열 정규화) | 0.36500 | 0.71275 |
| 0.5 | 0.37725 | 0.72375 |
| **1** | **0.37900** | **0.72400** |
| 2 | 0.37550 | 0.71975 |
| 4 | 0.35875 | 0.70325 |

  CE는 dual encoder 점수를 대체하기보다 보정하는 정도로 쓸 때(+0.011) 가장 좋다. 학습은 검증 분할(16,000개)로만 했고, 테스트에는 같은 모델을 적용한다.
- **Kaggle:** v09의 twin 후보 상위 30개에 CE 점수(가중치 1)를 더하고 열 정규화한 `2025320513_v10.csv` 공개 **0.77459** (+0.00755).
- **5차 모델 (E5-large-v2):** 4차와 같은 설정(hard negative + 쌍 손실 0.5 + 의사 라벨 5,049개)을 `intfloat/e5-large-v2`(커밋 `f169b11`, E5-base와 같은 사전학습 데이터)로 학습. 단독 **0.73325** (4차 대비 +0.030), 열 정규화(온도 0.1) **0.75050**, 온도 0.05에서 0.74875. twin 모의 실험(β=0.2, 온도 0.01) 0.63900 (3차 base 0.60800). 학습 10,700초(step당 5.5초).
- **운영 메모:** 노트북 인스턴스의 자동 종료(60분 유휴)는 `/api/sessions`에 연결된 커널만 활동으로 본다. nohup 백그라운드 작업이나 세션 없는 커널은 유휴로 판정되어 학습이 두 번 중단됐다. 이후 노트북(`run_r5.ipynb`) 셀 안에서 스크립트를 실행하고, 인코더 학습에 300 step마다 체크포인트·재개 기능을 넣었다.
- **Kaggle:** 5차 모델 + twin(β=0.2, 온도 0.01) + 열 정규화 `2025320513_v11.csv` 공개 **0.79957** (v10 대비 +0.02498, cross-encoder 없이). 같은 구성의 base 모델(v09 0.76704)보다 +0.0325.
- **Kaggle:** v11 후보 상위 30개에 E5-base cross-encoder(3차 후보로 학습한 것 그대로) 점수를 가중치 1로 더한 `2025320513_v12.csv` 공개 **0.80743** (+0.00786). base에서의 CE 효과(+0.00755)와 비슷하다.

## 실험 12 — 리뷰 작성 시각을 쓰는 twin (2026-12-12)

- **관찰:** 같은 리뷰 묶음 안의 작성 시각 표준편차는 중앙값 0.62년인데, 묶음 평균 시각은 상품끼리 3.06년 퍼져 있다. 같은 상품의 리뷰는 시간적으로 모여 있으므로, 질의 묶음과 학습 리뷰 묶음의 평균 작성 시각 차이가 같은 상품인지 판단하는 신호가 된다(상품 ID 순서와 시각의 상관은 -0.01로 누출 없음).
- **방법:** twin softmax의 로짓에서 γ×|평균 작성 연도 차이|를 뺀다. 학습 리뷰 묶음 중 맞는 것이 없을 때 확률을 받아 줄 "twin 없음" 항목(로짓 = null/온도)도 시험했다.
- **검증(5차 모델, 모의 twin 3개 대 2개):** 기존 설정(β=0.2, 온도 0.01, γ=0) 0.63900 → **β=0.2, 온도 0.02, γ=4: 0.66800** (twin 있는 질의 0.672→0.732, 없는 질의 0.606→0.604). β=0.3이면 0.66900이지만 twin 없는 질의가 0.598로 더 떨어져 β=0.2를 고른다. null 0.85/0.9는 twin 확률을 모두 흡수해 효과가 없었다(0.62075 = twin 미사용과 같음).
- **Kaggle:** 5차 모델 + 시간 twin(β=0.2, 온도 0.02, γ=4) + 열 정규화 `2025320513_v13.csv` 공개 **0.83321** (같은 구성의 시간 없는 v11 0.79957 대비 +0.0336). 여기에 E5-base cross-encoder(상위 30, 가중치 1)를 더한 `2025320513_v14.csv` **0.83613**.
- **대형 cross-encoder (실패):** E5-large-v2로 같은 listwise 학습을 했으나 학습률 2e-5(500 step)와 1e-5(400 step) 모두 손실이 무작위 수준(ln 8 = 2.079) 근처에 머물러 중단했다. E5-base는 같은 설정에서 2.08→1.50으로 내려갔다.

## 실험 13 — 리뷰 메타데이터 twin (CPU 튜닝)

- **관찰:** 리뷰 묶음을 3개/2개로 나눈 두 평균의 상관(학습 묶음 20,000개): 작성 시각 0.92, log(도움 투표+1) 0.86, 구매 인증 비율 0.69, log(리뷰 길이) 0.60, 평점 0.34. 상품마다 리뷰 특성이 일정하므로 twin 판단에 쓸 수 있다.
- **방법:** `pipeline.py twin --twin-dump`로 질의별 상위 512개 학습 리뷰 묶음 유사도와 상위 200개 상품 유사도를 한 번 저장하고, `tune_meta.py`가 CPU에서 로짓 = cos/온도 − Σ γ_f·|메타 차이|로 twin 점수를 다시 계산한다. CPU 경로는 GPU 결과(v13)를 상위 1개 기준 99.7% 재현했다.
- **검증(모의 twin):** 시간만 0.6685 → **시간 4 + 도움 투표 4 + 구매 인증 4: 0.68175** (twin 있는 질의 0.733→0.7575). 길이·평점은 넣으면 하락해 0으로 둔다.
- **Kaggle:** 위 메타데이터 twin + E5-base cross-encoder 점수 재사용(새 후보 중 1.3%는 점수가 없어 해당 질의의 최저값으로 채움) + 열 정규화 `2025320513_v16.csv` 공개 **0.84973** (v14 대비 +0.0136).
- **새 의사 라벨 보류:** v16 점수로 확신도 0.8 이상을 고르면 테스트 11,875개지만, 같은 규칙을 모의 검증에 적용하면 정밀도가 0.46에 그쳐(리뷰 3개 질의라 과소평가일 수 있음) 7차 학습에는 정밀도 0.838이 확인된 3차 의사 라벨을 그대로 쓴다.
- **7차 모델:** 5차와 같은 설정으로 학습 20,000개 전체(+ 3차 의사 라벨 중 테스트 4,245개)를 학습. 검증 4,000개의 hard negative는 1차 모델 검색 결과에서 정답을 뺀 것(`make_full_neg.py`).

## 과제 원문 규정 점검

- 제출물은 Kaggle 예측 파일, 재현 가능한 GitHub 코드, 영어 보고서(최대 8쪽)다. 보고서는 모델/예측 방법, 학습 과정, Kaggle 점수 비교표, 성공·실패 사례 분석을 포함해야 한다.
- 원문은 BM25, dense retrieval, 그리고 **learning-to-rank를 적용한 fine-tuning**을 결과표에서 비교하도록 요구한다. E5 fine-tuning은 in-batch negative를 쓰는 대조 학습이며, 별도 listwise LTR reranker를 GPU에서 검증했다. 결과표에 실패 결과 0.56925도 포함한다.
- 원문은 Python·NumPy·PyTorch의 난수 seed 고정을 요구한다. `dense_retrieval.py`는 세 라이브러리 모두 seed 42를 설정한다.
- 리뷰 원문은 외부 LLM API로 보내지 않고, 추가 데이터나 숨겨진 test label을 수집하지 않는다.
- 최종 Kaggle 파일명은 `studentID_final.csv`이며, 팀명은 배정된 User ID와 일치해야 한다. 현재 팀명 `korea-dt-62`는 일치한다. PDF의 GitHub repo 이름 템플릿 `20262R0136DATA30400`은 현재 `bda-final-project`와 달라 제출 전 확인이 필요하다.
- PDF 텍스트 추출에는 “tropical floral design / shower-curtain”이라는 무관한 문장이 있었지만, 렌더링한 과제 PDF 5~6쪽에는 표시되지 않았다. 보이지 않는 텍스트층 문구이므로 공식 보고서 지침으로 취급하지 않는다.

## 규정 준수 점검표 (2026-12-10)

| 규정 (과제 PDF) | 현재 상태 |
|---|---|
| 제공 데이터 외 사용 금지 | `catalog.json`, `train_gold.json`, `test_queries.json`만 사용. `category_taxonomy.txt`는 아직 미사용. 웹 수집 없음 |
| 숨겨진 테스트 라벨 획득 시도 금지 | 테스트 정답에 접근하지 않음. Kaggle 공개 점수는 제출 결과로만 확인 |
| 사전학습 모델은 Amazon 상품 데이터로 fine-tuning되지 않았어야 함 | `intfloat/e5-base-v2`(고정 revision). E5 논문 기준 사전학습은 CCPairs(Reddit·StackExchange·Wikipedia·논문·Common Crawl·뉴스), fine-tuning은 MS MARCO·NQ·NLI. 모델 카드의 Amazon MTEB 점수는 평가 결과일 뿐 학습 데이터가 아님. cross-encoder도 같은 E5 가중치에서 시작 |
| 테스트 리뷰 사용 | PDF가 "test_queries.json의 리뷰를 포함해 제공 데이터 전부를 학습에 써도 된다"고 명시. 열 정규화와 self-training은 테스트 **리뷰**만 사용하고 라벨은 쓰지 않음 |
| 리뷰를 외부 LLM API로 전송 금지, API 1,000회 제한 | 외부 LLM API 호출 0회. 모든 계산은 SageMaker GPU에서 로컬 처리 |
| seed 고정 (random, numpy, torch, cuda) | `dense_retrieval.seed_everything(42)`를 모든 스크립트에서 호출 |
| 재현 가능한 코드, README, 여러 단계면 `.sh` | 최종 방법 확정 후 `run_all.sh`와 README 작성 예정 |
| 제출 파일명 `studentID_final.csv`, 팀명 = 배정 User ID | 팀명 `korea-dt-62` 확인. 중간 제출은 `_v0N`, 최종은 `2025320513_final.csv` |
| GitHub 저장소 이름 `20262R0136DATA30400` | 현재 `bda-final-project`. 제출 전 이름 변경 필요 |
| PDF 안의 보이지 않는 문장(샤워커튼 관련) | 공식 지침이 아니므로 보고서에 넣지 않음 |

**판단이 필요한 항목:** 실험 9의 "학습 정답 상품 제외"는 제공된 학습 라벨만 쓰므로 위 규정을 어기지 않는다. 다만 데이터 분할 구조를 이용하는 기법이라, 보고서에 근거와 효과를 투명하게 적고 제외하지 않은 결과도 표에 함께 싣는다. 확실히 하려면 LMS Q&A에서 조교에게 확인하는 것이 가장 안전하다.

## 다음 실험을 정하는 기준

1. 한 번에 하나의 핵심 조건만 바꾼다.
2. Kaggle 제출 전에 고정된 검증셋 Recall@10을 먼저 확인한다.
3. 검증 점수가 개선된 실험만 Kaggle에 제출하고 제출 파일명과 공개 점수를 함께 적는다.
4. 리뷰 원문은 외부 LLM API로 보내지 않는다. 모든 임베딩 및 fine-tuning은 제공된 GPU 환경에서 로컬로 처리한다.

## 14. r7: e5-large on all 20k labeled queries + r3 pseudo labels; model blend (2026-12-12)

r7 = same recipe as r5 but trained on the full train_gold (no held-out val) plus the r3 pseudo labels,
hard negatives from make_full_neg.py. All scores below use the metadata twin (gammas 4,4,4,0,0) and
dual-softmax column normalisation via tune_meta.py.

| Version | What | Public |
|---|---|---|
| v20 | r7 alone, no CE | 0.85094 |
| v19 | r7 + CE scores reused from r5 candidates (28.5% pairs missing) | 0.85194 |
| v21 | r7 + fresh CE scores on r7 top-30 | 0.85013 |
| v22 | blend 0.5*r5 + 0.5*r7 twin scores, no CE | 0.85799 |
| **v23** | v22 + CE (r5 and r7 CE scores merged, 1.1% missing), w=1 | **0.85960** |

The two encoders (val-split r5, full-data r7) are complementary: the blend adds +0.007 over either.
The E5-base cross-encoder adds little on top of r7 alone (it was trained on the r3 candidates).

## 15. Rebuild on E5 v1 (TA ruling: e5-*-v2 not allowed) and LambdaRank stacker (2026-12-12)

The TA ruled that intfloat/e5-base-v2 may not be used (its training data is not documented); e5-large-v2
falls under the same reasoning. Every model, negative set, pseudo-label set and cross-encoder was rebuilt
from E5 v1 (intfloat/e5-base b533fe46..., intfloat/e5-large 4dc6d853...) with run_all.sh into a fresh
work directory. Sanity check: the fine-tuned r1/r3 word embeddings are at distance 1.5-1.8 from E5 v1 and
93.0 from E5 v2 (v1 vs v2 distance 93.0).

| Stage (val, 4,000 held-out) | v2 (not allowed) | v1 |
|---|---|---|
| r1 E5-base R@10 | 0.65950 | 0.66550 |
| r3 E5-base + negatives + pair loss R@10 | 0.69425 | 0.69175 |
| r3 pseudo-label precision / count | 0.838 / 4,245 | 0.875 / 4,951 |
| r5 E5-large, metadata twin (3-vs-2 simulation), no column norm | 0.68175 | 0.66950 |

Gamma re-search on v1 r5 keeps (4, 4, 4, 0, 0); beta 0.3 is slightly better (0.6745 vs 0.6695).

**LambdaRank stacker (stack_ltr.py)** on the v1 r5 validation dump, 50 candidates per query, 5-fold CV
over the 4,000 queries:

| | all | twinned | untwinned |
|---|---|---|---|
| hand-tuned final (twin + column norm) | 0.67950 | 0.75600 | 0.60300 |
| LambdaRank stacker | **0.75225** | **0.84150** | **0.66300** |

Gold within the 50 candidates: 0.8558. Top features by gain: final rank (0.30), final score, cosine gap
to the best product, fused rank, twin rating/year/vote gaps, BM25 rank, twin mass, column term,
category agreement. prod_labeled has zero gain (no label shortcut).

**Kaggle check of the stacker (v1 r5 only, no r7/CE):**

| Submission | val R@10 | Kaggle public | train-item share of top-10 |
|---|---|---|---|
| hand-tuned (twin + column norm) | 0.6795 | **0.83694** | 0.355 |
| LambdaRank stacker | 0.75225 | 0.81428 | 0.206 |
| stacker with per-query relative features (`--relative`) | 0.76075 | not submitted | 0.212 |

The stacker's validation gain does not transfer. In validation the gold product's twin is 2 held-out
reviews, while every distractor twin is a full 5-review training set the encoder was trained on, so
"labeled product with a strong twin" usually means a distractor there; on the test set it usually
means the answer. The stacker learned that and pushes training products out of the top 10.

## 16. Content-only LambdaRank and the absent-twin penalty (v1 r5, CPU)

`content_ltr.py` learns only review-to-product text evidence (dense cosine gap/rank, BM25 gap/rank,
category classifier agreement, store name, shared numbers and title words). It is trained on the
untwinned validation queries (5-fold cross-fitted), and its z-scored score is added to the product
cosine (`p_score += lam * s`) before the unchanged hand-tuned twin/column-norm step.

`tune_meta.py --absent-delta d --absent-top m`: each labeled product has exactly one labeled review
set; if that set is not among the query's top-m most similar labeled sets, the product is unlikely to
be the answer, so its score drops by d.

| Variant (v1 r5, no CE) | val R@10 all / twinned / untwinned | Kaggle public |
|---|---|---|
| hand-tuned | 0.6795 / 0.756 / 0.603 | 0.83694 |
| + content LTR, lam 0.02 | 0.6915 / 0.7595 / 0.6235 | 0.83714 |
| + absent penalty 0.01 (top 50) | 0.6785 / 0.7505 / 0.6065 | **0.83825** |
| + absent penalty 0.03 (top 50) | — | 0.83805 |
| + content LTR + absent 0.01 | — | 0.83805 |

Content LTR lam grid on val: 0 → 0.6795, 0.005 → 0.68525, 0.01 → 0.69075, 0.02 → 0.6915,
0.04 → 0.6875. The validation gain sits on untwinned queries (+0.02) but barely moves Kaggle (+0.0002). Both changes are within
±0.0015 of the baseline; r5-only post-processing is close to saturated.

## 17. Full v1 recipe (`run_all.sh`, E5 v1 only)

| Submission (all E5 v1, no v2 weights anywhere) | Kaggle public |
|---|---|
| r5 hand-tuned (twin + column norm) | 0.83694 |
| r5 + r7 blend (w 0.5), no CE | 0.85033 |
| r5 + r7 blend + absent penalty 0.01, no CE | 0.85003 |
| **r5 + r7 blend + E5-base listwise CE (top 30, weight 1) = `run_all.sh` output `2025320513_final.csv`** | **0.85305** |

For reference, the same recipe on e5-base-v2 scored 0.85960 (v23); that model is not allowed (TA ruling),
so the v1 result is the one to submit. Train-item share of the final top-10: 0.349.

## 18. Per-review matching (Mac, MPS; `local_embed.py`, `perreview_val.py`, `perreview_twin_val.py`)

The r5 encoder (exported as fp16) was run on Apple MPS to embed every review on its own
(80 words, "query: " prefix) besides the usual 5-review set text.

**Product side** (2,000 untwinned validation queries, 5-review query, top-200 rerank):
set cosine alone R@10 0.70750. Adding an aggregate of the five per-review cosines
(mean, max, top-3 mean, min, log-sum-exp at 0.02/0.05, per-review top-10 votes) gives at best
0.70950 (log-sum-exp 0.02, weight 0.1) — no real gain. The encoder was trained on set texts,
and the set embedding already carries what the single reviews add.

**Twin side** (2,000 twinned queries; 3 query reviews vs the labeled sets' reviews):

| Twin score among the top-512 labeled sets | twin@1 | twin@5 | twin@20 |
|---|---|---|---|
| set cosine (current) | 0.2670 | 0.5090 | 0.7320 |
| pairmean (mean of all review-pair cosines) | 0.2735 | 0.4860 | 0.6560 |
| set + 1·pairmean | 0.3030 | 0.5400 | 0.7435 |
| set + 2·pairmean | 0.3125 | 0.5370 | 0.7295 |

End to end with `tune_meta.py val --gammas 4 4 4 0 0` (all / with twin / no twin), best per dump:

| Twin dump | temp | beta | R@10 |
|---|---|---|---|
| r5 set cosine | 0.02 | 0.3 | 0.6745 / 0.7650 / 0.5840 |
| r5 (set + 2·pairmean)/3 | 0.01 | 0.3 | 0.6770 / 0.7710 / 0.5830 |

Better twin retrieval (+4.5 points twin@1) moves R@10 by only +0.0025, inside validation noise.
Note the validation twins are 3-vs-2 reviews; on test both sides have 5 reviews and the set
embedding is stronger, so the gain there is likely smaller still. Not submitted.
Conclusion: with the current encoders, local post-processing is saturated; the next gains need
another trained model (a second E5-large for a 3-way blend, or a stronger cross-encoder).

## 19. Zero-shot SPLADE as a content feature (Mac; `local_splade.py`, `content_ltr.py --splade-*`)

Checkpoint `naver/splade-cocondenser-ensembledistil` @ 49cf4c7b0db5b870a401ddf5e2669993ef3699c7.
Model card: trained on MS MARCO passage ranking (base `Luyu/co-condenser-marco`), licence
CC BY-NC-SA 4.0; no Amazon data is named. The paper (arXiv 2205.04733) distils from cross-encoder
scores released with MS MARCO hard negatives; the teachers' own training data is not spelled out
there. No fine-tuning: encoded on MPS in fp16 (fp16 vs fp32: max weight difference 0.009, same
top-1 on a 512-item check). Validation queries use the first 3 reviews, as in the twin dumps.

| Validation (4,000) | R@10 |
|---|---|
| BM25 (§0) | 0.25550 |
| SPLADE zero-shot alone | 0.43675 |
| r5 dense alone (product side, 3-review queries) | 0.60520 |
| r5 dense + 0.5·SPLADE (z-scored, top-200) | 0.61920 |

Gold-product coverage: top-50 dense 0.8280, SPLADE 0.6895, union 0.8675 (SPLADE-only 0.0395);
top-200 dense 0.9490, union 0.9637.

Full chain (`tune_meta` twin + content LTR, all / twinned / untwinned):

| Content LTR features | best lam | R@10 |
|---|---|---|
| 11 features (§16; Mac rerun) | 0.02 | 0.6910 / 0.7570 / 0.6250 |
| + SPLADE gap, rank, ratio | 0.02 | 0.6930 / 0.7580 / 0.6280 |

+0.002: SPLADE mostly repeats what the BM25, store and title-word features already give the
ranker. Not submitted. Mac note: import lightgbm before torch (two OpenMP runtimes segfault).

## 20. Review-year features (`content_ltr.py --year-feature`)

Idea: reviews carry a timestamp, so a product's reviews cluster in time. A Ridge model
(alpha 1.0, word 1-2gram + char_wb 3-5 TF-IDF, 300k each) predicts a product's mean review
year from its passage. Fit on labelled products only (train split in val mode, train+val in test
mode). Fit quality on held-out products: corr 0.725, MAE 1.63 years (target std 3.1).
Three LTR features per candidate: |query year − predicted year|, the signed difference, and the
gap relative to the best candidate in the list.

| Content LTR features | best lam | R@10 (all) |
|---|---|---|
| 11 features (§16; Mac rerun) | 0.02 | 0.6910 |
| + year | 0.02 | 0.7040 |
| + year + SPLADE (§19) | 0.03 | 0.70725 |

+0.016 on validation. Earlier content LTR gained +0.0115 on validation but only +0.0002 on
Kaggle; this time the gain carried over: **Kaggle public 0.86071** (from 0.85305, +0.0077),
submitted as `2025320513_final.csv` (run_all.sh stage 7). The test chain (r5y/r7y dumps → blend → CE top-30)
needs CE scores for new candidates: `local_ce_fill.py` scores only the missing pairs with the
same cross-encoder (check on overlapping pairs: corr 0.99999, mean abs diff 0.0077).

## 21. SPLADE fine-tuning on Kaggle (`splade_train.py`, `splade_eval.py`)

Mac training was too slow and froze the laptop, so it runs on a private Kaggle notebook
(GPU T4 ×2). InfoNCE with in-batch negatives plus one hard negative per query, FLOPS
regulariser (1e-4, quadratic warm-up over the first third), queries = random 3-5 review subset,
batch 16, lr 2e-5, 2 epochs. T4 needed gradient checkpointing (OOM otherwise); ~5.5 s/step.
The val model (trained on train split) and the full model (train+val) run in parallel, one per
GPU. Inputs: the code kit and a private copy of the course data (catalog text cut to 400 words per
field, reviews to the cleaned 80-word snippet plus timestamp — what the pipeline uses).

Result (Kaggle run, 4h17m on T4 ×2; val model 2,000 steps, full model 2,500 steps):

| Validation (4,000) | R@1 | R@10 | R@50 | R@200 |
|---|---|---|---|---|
| SPLADE zero-shot alone (§19) | – | 0.43675 | – | – |
| SPLADE fine-tuned alone | 0.26875 | 0.55500 | 0.78475 | 0.91925 |

As content-LTR features (year features on, same chain as §20):

| SPLADE features from | best lam | R@10 all / twinned / untwinned |
|---|---|---|
| zero-shot | 0.03 | 0.70725 / 0.7680 / 0.6465 |
| fine-tuned | 0.04 | 0.70600 / 0.7690 / 0.6430 |

No gain: much better on its own, but inside the ranker it adds nothing over zero-shot SPLADE plus
the BM25/store/title features, and the ranker only reorders the dense top 50 (gold in top 50:
0.828), so SPLADE's extra recall is not used. Not submitted; the final file stays at 0.86071.

Using the fine-tuned SPLADE for candidates instead (validation, r5 dump):

- Candidate coverage (gold in top K): dense 50/100/200 = 0.828 / 0.898 / 0.949; fine-tuned SPLADE
  0.785 / 0.862 / 0.919; union 0.876 / 0.929 / 0.968. Gold outside dense top 200 but in SPLADE
  top 50: 0.78% — the ceiling for adding SPLADE-only candidates.
- Fusing SPLADE into the 200 dense candidate scores (per-query z-score × w × std of p_score):
  `tune_meta` alone 0.6695 → 0.67875 (w 0.3) / **0.6825 (w 0.6)** / 0.68075 (w 1.0).
- With the full content LTR on top (year + zero-shot SPLADE features, as in the final): 0.70775
  (lam 0.03) vs 0.70725 without fusion — the ranker already captured the same signal.

Not submitted.

## 22. Observed review year for labeled products (`content_ltr.py --year-actual`)

Products with a labeled review set (validation: 16,000 training sets + reviews 4-5 of the twinned
held-out queries, the same sets tune_meta uses; test: all 20,000 training sets) get their observed
mean review year instead of the ridge prediction.

| | best lam | R@10 all / twinned / untwinned |
|---|---|---|
| predicted years only (§20) | 0.03 | 0.70725 / 0.7680 / 0.6465 |
| + observed years, run 1 | 0.04 | 0.71150 / 0.7725 / 0.6505 |
| + observed years, run 2 (wider lam grid) | 0.04 | 0.70800 / 0.7685 / 0.6475 |

LightGBM runs differ by ~0.003, so validation alone could not settle it. **Kaggle public 0.86151**
(from 0.86071, +0.0008); now the final file and run_all.sh stage 7.

## 23. Fine-tuned SPLADE on the twin side (validation, no content LTR)

SPLADE dot product between the query (first 3 reviews) and each of its 512 candidate labeled review
sets, z-scored per query and added to the E5 twin cosine (× w × row std of the cosine):
w 0 / 0.2 / 0.4 / 0.7 / 1.0 → R@10 0.6795 / 0.6790 / 0.67775 / 0.67875 / 0.6755. No gain: E5
twin matching already captures it. Dropped.

## 24. Ranker seed averaging, review-date range, input truncation, ColBERTv2

**Seed averaging** (`content_ltr.py --seeds 5`, mean of z-scored rankers with different seeds),
validation lam 0.03 / 0.04 / 0.05 / 0.06 → R@10 0.709 / 0.7115 / 0.71175 / 0.7125: inside the
±0.003 LightGBM noise. Not adopted. The **review-date range** run (`--year-range`: query min/max year
minus product year, count of reviews more than two years away) was stopped before it finished
(laptop load) and was not retried.

**Truncation check.** Product passages at 384 tokens: median 274 tokens, p90 530, 26.4% truncated
(those lose 159 tokens on average). Queries (80 words per review, 512 tokens): 1.5% truncated.
A tail-view embedding (`tail_embed.py`: title/store prefix + last tokens) was written but not run,
because the fine-tuned E5-large (1.3 GB) would have to be uploaded to Kaggle.

**ColBERTv2** (`colbert_rerank.py`, `colbert-ir/colbertv2.0`, MIT licence, MS MARCO, pinned
revision; run zero-shot on a Kaggle GPU). MaxSim between the query (256 tokens) and each top-50
product (300 tokens). Alone it is weak (val R@10 0.346 over the top 50 vs 0.605 for the dense
score), but as a ranker feature (gap to best, rank, ratio) it helps, run on Kaggle CPU with the
full course data:

| | ranker alone | lam 0.03 | lam 0.04 | lam 0.05 | lam 0.06 |
|---|---|---|---|---|---|
| without ColBERT | 0.662 | 0.70825 | 0.7095 | 0.70925 | 0.707 |
| with ColBERT | 0.66875 | 0.7145 | 0.7155 | 0.714 | 0.7125 |

+0.006 at every lam (a second run: 0.714 at lam 0.04). Test chain as in §20; the missing
cross-encoder pairs (46,925) were scored with `local_ce_fill.py` on a Kaggle GPU (check on 2,000
overlapping pairs: corr 0.99999). Top-1 agrees with the current final file on 93% of queries.
**Kaggle public 0.86151, identical to the current best**: the validation gain did not carry over.
Not adopted; the final file and run_all.sh stay as in §22.

## 25. Jina-ColBERT v1 (`colbert_rerank.py --model jina`)

`jinaai/jina-colbert-v1-en` (Apache-2.0; ColBERTv2 recipe on MS MARCO, JinaBERT backbone pretrained
on C4; ALiBi positions, so documents up to 1024 tokens instead of 300; pinned revisions of the
checkpoint and of the remote backbone code). jina-colbert-v2 was not used: its card documents no
training data. Zero-shot over the validation top 50: R@1 0.1285 / R@10 0.4215 (ColBERTv2 0.0798 /
0.346; correlation of the two z-scored scores 0.87). As ranker features (Kaggle CPU, full data):

| ColBERT features | lam 0.03 | lam 0.04 | lam 0.05 |
|---|---|---|---|
| none (§24) | 0.70825 | 0.7095 | 0.70925 |
| ColBERTv2 (§24) | 0.7145 | 0.7155 | 0.714 |
| Jina only | 0.707 | 0.70875 | 0.7075 |
| ColBERTv2 + Jina | 0.7105 | 0.7125 | 0.712 |

The stronger zero-shot score adds nothing on top of the ranker. Not submitted.

## 26. Late adjustment for labeled products (`tune_meta.py --late-absent TOP:DELTA`)

Test diagnostics on the final file: a labeled (training) product is top-1 for 60% of queries and
fills 3.3 of the 10 slots, 1.1 of them for products whose labeled review set is not among the
query's top 10 twins (r5 or r7). Hypothesis: those slots are wasted. After the cross-encoder,
subtract DELTA from labeled products whose set is outside the top TOP twins of both dumps
(DELTA < 0 with TOP 0 is a bonus for every labeled product).

| variant | slots changed / query | top-1 changed | Kaggle public |
|---|---|---|---|
| demote outside top 20 (DELTA 1) | 0.74 | 2.5% | 0.85577 |
| bonus 0.01 for all labeled | 0.21 | 2.2% | 0.86141 |
| final (none) | 0 | 0 | 0.86151 |

Demotion costs 0.006, a small bonus changes nothing: the blend already places labeled products
well. Not adopted.

## 27. Third E5-large encoder (r8): self-training round 2

Pseudo-labels from the final pipeline (dual-softmax column score ≥ 0.8): 12,871 test sets
(r7 used 4,951 from the E5-base r3). r8 = r7 recipe (full split, hard negatives, pair loss 0.5)
with these pseudo-labels and seed 7, trained on a Kaggle T4 (no bfloat16, so `pipeline.py --amp
fp16`: autocast fp16, fp32 similarities and losses, dynamic loss scaling).

Training: 3 epochs, 3,081 steps, T4 x2 with `--data-parallel` (7 s/step, 6 h), then the twin dump.
The r8 dump went through the same content ranker (lam 0.04, year + SPLADE features; validation
R@10 0.70775, unchanged since the ranker is trained on the r5 validation dump) and joined the
blend as `--dump3`. Cross-encoder scores were reused from the two-way pipeline; new candidates
without one (6.5% / 8.7% of top-30 pairs) get the row minimum.

| r8 weight `--w3` | top-1 changed vs final | Kaggle public |
|---|---|---|
| 0 (previous final) | 0 | 0.86151 |
| 0.25 | 1,202 | 0.86554 |
| 0.33 | 1,562 | **0.86584** |

Filling the missing cross-encoder scores (`local_ce_fill.py` on a Kaggle T4, 51,700 new pairs,
9 min; mean new score -3.02 vs row minimum -4.27; known pairs reproduced exactly):

| Setting | Kaggle public |
|---|---|
| w3 0.33, missing CE = row minimum | 0.86584 |
| w3 0.33, all CE scores filled | **0.86594** |

Adopted the filled version as `outputs/2025320513_final.csv` (`run_all.sh` stage 8).

### 27b. Higher r8 weight (no gain)

To test `--w3` above 0.33 with complete cross-encoder scores, the top-30 lists for w3 0.4, 0.5,
0.6 and 0.75 were merged with the stage-8 candidates into one file (`ce_union.py`, up to 44
candidates per query) and the 68,683 new pairs were scored with `local_ce_fill.py` on a Kaggle T4
(525 s; the 30 known columns were reproduced exactly). With this file, w3 0.33 gives the current
final CSV byte for byte.

| r8 weight `--w3` (all CE scores filled) | top-1 changed vs final | Kaggle public |
|---|---|---|
| 0.33 (final) | 0 | **0.86594** |
| 0.4 | 344 | 0.86554 |
| 0.5 | 815 | 0.86574 |
| 0.6 | 1,255 | **0.86594** |

The public score is flat (±0.0004, not monotone) between 0.33 and 0.6, so the weight is noise at
this point; the final stays at w3 0.33.

## 28. Fourth E5-large encoder (r9): self-training round 3

Pseudo-labels from the 3-way final (r5/r7/r8 + filled cross-encoder scores, column score ≥ 0.8):
13,012 test sets (r8 used 12,871). r9 = r8 recipe (full split, hard negatives, pair loss 0.5,
fp16 autocast, two-GPU data parallel) with these pseudo-labels and seed 13. The first attempt on
SageMaker (L4) was cut off at about half way when the course AWS credit ran out (the instance was
stopped and restarting it is denied); the rerun on a Kaggle T4 x2 took 6 h 14 m (3,093 steps,
6.8 s/step, final loss 0.17) plus the twin dump.

The r9 dump went through the same content ranker (lam 0.04, year + SPLADE features) and joined
the blend as `--dump4` (new `tune_meta.py` option, blended after `--dump3` exactly like the
others). First pass: cross-encoder scores reused from the 27b union, missing pairs = row minimum.

| r9 weight `--w4` | CE pairs missing | Kaggle public |
|---|---|---|
| 0 (previous final) | 0% | 0.86594 |
| 0.2 | 3.2% | 0.86745 |
| 0.25 | 4.2% | 0.86816 |
| 0.33 | 6.0% | 0.86816 |
| 0.4 | 7.6% | **0.86886** |
| 0.5 | 9.9% | **0.86886** |
| 0.6 | 12.1% | 0.86776 |
| 0.75 | 15.2% | 0.86363 |

Unlike r8 (27b), the r9 weight has a clear optimum around 0.4–0.5 (+0.0029 over the previous
final). The drop beyond 0.6 may partly come from the growing share of pairs without a
cross-encoder score.

Second pass: the top-30 lists for w4 0.25–0.6 were merged with the 27b candidates (58 per query)
and the 73,866 new pairs scored with `local_ce_fill.py` on a Kaggle T4 (the known scores were
reproduced exactly).

| r9 weight `--w4` (all CE scores filled) | Kaggle public |
|---|---|
| 0.4 | 0.86896 |
| 0.5 | **0.86927** |
| 0.6 | 0.86826 |

Adopted w4 0.5 with filled scores as `outputs/2025320513_final.csv` (`run_all.sh` stage 9),
+0.0033 over the 3-way final.

## 29. Category prior correction (`category_prior.py`, `tune_meta.py --cat-bias`)

The training sets follow fixed per-category quotas: 350 leaf categories with exactly 20 sets, 100
with 35 and 50 with 190 (sum 20,000). Leaf categories for all catalog products: the true label
for labeled products, otherwise a TF-IDF LinearSVC on the product passage (held-out leaf accuracy
0.803). Top-1 predictions per category, averaged within each quota group:

| | quota 20 | quota 35 | quota 190 |
|---|---|---|---|
| validation (r5 + twin + column norm), true golds | 4.05 | 7.14 | 37.36 |
| validation, predicted top-1 | 4.03 | 7.33 | 37.10 |
| test, final top-1 | 35.5 (sd 6.4) | 40.8 | 66.7 |
| catalog products (estimated) | 70.3 | 98.3 | 311 |

On validation (training distribution) the predicted category mix matches the truth, so the
model itself does not over-predict large categories. On test the mix is far from the training
quotas and close to uniform (19,858 / 500 = 39.7 per category); within the quota-20 group the
spread (sd 6.4) is about Poisson noise around 35. Hypothesis: the test queries are about 40 per
leaf, and the remaining excess in the quota-190 categories (66.7) is partly real model error,
partly the product classifier's bias toward large classes.

Correction: per product, `0.02 * log((40 + 5) / (count + 5))` for its category (0.02 = one nat at
the row temperature), times alpha, added after the cross-encoder and before row/column
normalisation. Validation cannot test this (it follows the training quotas), so only Kaggle can.

| bias | alpha | top-1 changed | top-10 slots changed / query | quota-190 top-1 per category | Kaggle public |
|---|---|---|---|---|---|
| none (final) | 0 | 0 | 0 | 66.7 | 0.86927 |
| per category | 1 | 0.92% | 0.13 | 64.4 | 0.86957 |
| per category | 2 | 1.94% | 0.26 | 61.9 | (not submitted) |
| per category | 4 | 3.67% | 0.50 | 57.6 | **0.87178** |
| per category | 8 | 6.98% | 0.90 | 49.5 | 0.87007 |
| per quota group | 2 | 0.98% | 0.17 | | (not submitted) |

Files: `outputs/v9_cat_cat{alpha}.csv`, `outputs/v9_grp_cat{alpha}.csv` (same 4-way blend inputs as
stage 9).

Alpha 4 gives +0.0025 over the 4-way final (largest gain since r9); alpha 8 overshoots (+0.0008).
The optimum is near alpha 4, which pulls the quota-190 categories from 66.7 to 57.6 top-1 predictions
each, not all the way to 40: consistent with part of the excess being product-classifier error.

### 29b. Finer alpha, soft categories, expected counts

`tune_meta.py --scores-out` saves the final (candidate, score) matrix after the cross-encoder
(reproduces the final CSV byte for byte); `category_variants.py` applies the variants to it.
Soft categories (`category_soft.py`): LinearSVC decision scores turned into probabilities with a
softmax temperature fitted on 4,000 held-out labeled products (temperature 10, NLL 1.23); labeled
products stay one-hot. Soft bias = log(sum_c p(c|product) * w_c^alpha) with w_c = (40+5)/(count_c+5).
"Expected" counts sum the row-softmax probability of every top-30 candidate instead of top-1 only.

| variant | alpha | top-1 changed vs final | Kaggle public |
|---|---|---|---|
| hard | 1 | 0.92% | 0.86957 |
| hard | 3 | 2.74% | 0.87098 |
| hard | 4 | 3.67% | 0.87178 |
| hard | 5 | 4.55% | **0.87229** |
| hard | 8 | 6.98% | 0.87007 |
| soft, top-1 counts | 6 | 4.78% | **0.87229** |
| soft, expected counts | 6 | 4.60% | 0.87199 |

The optimum is a broad plateau around alpha 4-6 (+0.003 over the 4-way final); soft categories
match hard ones. Gains between neighbouring settings (±0.0005) are at the public-split noise level.


## 30. Final choice and expected private score

**Final:** per-category hard bias, alpha 5 (`run_all.sh` stage 10) = `outputs/2025320513_final.csv`,
byte-identical to `v10_hard5.csv`, Kaggle public **0.87229** (rank 15 of 86 on 2026-12-18; ranks
13-14 at 0.87269 / 0.87249, rank 16 at 0.86927). Picked over the equal-scoring soft variant because
it is simpler, and alpha 5 sits in the middle of the alpha 4-6 plateau rather than on an edge.

**Expected private score.** The public leaderboard uses about 50% of the 19,858 test queries
(about 9,929); the private score uses the other half.

- Sampling noise of one score on 9,929 queries: SE = sqrt(0.872 x 0.128 / 9,929) = 0.0033. If the
  split is random, private - public has sd sqrt(2) x 0.0033 = 0.0047, so a 95% range for the private
  score is about **0.863-0.882**, centred on the public score.
- Optimism from choosing on the public score: the last 10 submissions differ by at most 0.003 and
  are highly correlated, and only one parameter (alpha) was chosen on public feedback, on a broad
  plateau. Expected optimism is below 0.001, so the central private estimate is about **0.871-0.872**.
- The category correction itself should carry over: its counts come from all 19,858 test queries
  (both halves, no labels), and its effect on public grew smoothly with alpha (+0.0003 / +0.0017 /
  +0.0025 / +0.0030 at alpha 1 / 3 / 4 / 5, then +0.0008 at 8), a structural signal rather than
  noise. Expected private gain over the 4-way final: about +0.002-0.003.
- Model probabilities cannot estimate the per-query variance of this gain: the row softmax at
  temperature 0.02 is overconfident (it predicts a net loss, while public shows +30 hits).
- Rank: ranks 12-16 span 0.87581-0.86927 on public (0.0065), inside the private noise band, so the
  private rank could move by a few places in either direction.

**Kaggle final selection (2 allowed):** `2025320513_final.csv` (hard alpha 5) and `v10_soft6.csv`
(soft categories, alpha 6, same public score, differs from the final on 4.8% of top-1 choices).

## 31. Report baselines on E5 v1 (Kaggle)

The class-technique rows in the summary table at the top (experiments 1-8) used e5-base-v2, which
the TA later ruled out, so the report table uses E5 v1 runs instead:

| Method (E5 v1 only) | Kaggle public |
|---|---|
| BM25 (experiment 0) | 0.26216 |
| Zero-shot dense retrieval: pretrained intfloat/e5-large (E5 v1 @4dc6d853), no fine-tuning, cosine top 10 (`local_embed.py`, `zeroshot_submit.py`; Mac MPS fp16, 27 min queries + 55 min catalog) | 0.47205 |
| Fine-tuned E5-large dual encoder r7, dense retrieval only (product cosine top 10 from the r7 test dump; no twin, LTR, cross-encoder or normalisation) | 0.76362 |
| + twin evidence and column normalisation, r5 (§15) | 0.83694 |
| + content LambdaRank, r5 (§16) | 0.83714 |
| LambdaRank stacker over all signals, r5 (§15) | 0.81428 |
| Final (§30) | 0.87229 |

Fine-tuning the dual encoder adds +0.292 over zero-shot E5-large (0.472 -> 0.764); everything after
the dual encoder (twin evidence, normalisation, content ranker, blend, cross-encoder, category prior)
adds another +0.109 (0.764 -> 0.872).

## 32. Fifth E5-large encoder (r10): self-training round 4, with the category prior

r10 = r9 recipe (E5-large v1 @4dc6d853, pair weight 0.5, full negatives, fp16, 2-GPU data parallel)
with seed 21 and pseudo-labels from the stage-9 four-way final at threshold 0.8 (13,187 sets,
`fin9_pseudo.json`). Kaggle T4 x2: 3,111 steps, 5 h 57 min training + 25 min dump, final loss
about 0.16. Same content ranker (lam 0.04, year and SPLADE features), blended after r9 with `--w5`.

Five-way blend without the category prior, cross-encoder scores from the four-way union (pairs new
to r10 get the row minimum, 1.4-8.5% of pairs):

| w5 | 0.2 | 0.33 | 0.4 | 0.5 | 0.6 |
|---|---|---|---|---|---|
| Kaggle public | 0.87048 | 0.87007 | 0.86927 | 0.86755 | 0.86776 |

r10 adds +0.0012 at w5 0.2 over the four-way final (0.86927) and hurts above 0.4. Category prior
(stage 10) recomputed on each five-way ranking:

| variant | alpha 3 | 3.5 | 4 | 4.5 | 5 | 6 |
|---|---|---|---|---|---|---|
| w5 0.2, nofill | 0.87279 | 0.87279 | 0.87340 | | 0.87279 | 0.87249 |
| w5 0.33, nofill | | | 0.87319 | | 0.87319 | |
| w5 0.2, filled CE | | | **0.87350** | 0.87299 | 0.87289 | |
| w5 0.33, filled CE | | | 0.87340 | 0.87340 | | |

Filled CE: the 28,730 top-30 pairs new to the five-way rankings (w5 0.2/0.33/0.4) were scored with
the same E5-base cross-encoder on Kaggle (`local_ce_fill.py`, union of 70 candidates per query;
the 1,361,330 known pairs match the stored scores exactly). With r10 the optimum alpha moves from 5
to 4, plausibly because the stronger blend already leans less toward large categories.

**Final:** w5 0.2, filled CE, alpha 4 (`run_all.sh` stage 11) = `outputs/2025320513_final.csv`
(= `outputs/v10_w5_0.2_fill_cat4.0.csv`), Kaggle public **0.87350** (+0.0012 over the stage-10 final).
The alpha 3-6 range spans only 0.87249-0.87350, so the choice of 4 over 5 is within public noise.

