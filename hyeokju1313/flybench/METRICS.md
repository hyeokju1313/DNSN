# flybench 지표 정의서

작성 2026-11-09. 어선 사고예방(PROB_4601)과 유해남조류 7일 예측(PROB_4602) 데이터로 초파리 커넥톰 모델(③ 커넥톰, ④ 재배선)과 비교 모델(① CatBoost, ①′·② GRU)을 잴 때 쓰는 지표를 정리한다. 계산 코드는 6절에 있고, 실제 데이터로 기존 수치를 재현해 검증했다(7절).

각 항목은 근거를 두 가지로 구분한다.

- **[원문]**: 대회 문제 설명, 번들 README, 공지, QnA 답변에 적힌 내용
- **[결정]**: 원문에 없는 부분을 벤치마크에 맞게 우리가 정한 것

## 1. 공통 원칙

1. 모든 모델을 같은 시험 표본에서 6절의 같은 함수로 잰다.
2. 학습률, 은닉 크기, 조기 종료는 검증 구간 손실로만 고른다. 시험 구간 정답은 어떤 선택에도 쓰지 않는다.
3. 녹조 2026 평가 124건은 설정을 모두 고정한 뒤 한 번만 계산한다. 이 점수를 보고 설정을 바꾸지 않는다.
4. 어선 Test A·B의 정답은 주최 측만 가지고 있다. 그래서 어선 지표는 학습 자료(2026년 1~6월 V-Pass) 안에서 선박 단위 교차검증으로만 잰다.
5. 모델 간 차이는 쌍체 부트스트랩 구간으로 판단한다. 다시 뽑는 단위는 다음과 같다.
   - 어선: 선박
   - 녹조 백테스트: 연도(현행 `report.py`)
   - 녹조 2026: 기준일 14일 블록

## 2. 유해남조류 (PROB_4602)

### 2.1 채점 단위와 분할 [원문]

- 단위는 (지점, 기준일) 조합이다. 지점은 해평, 강정·고령, 칠서, 물금·매리, 대청호 회남 5곳이다.
- 정답은 기준일 + 7일에 가장 가까운 측정일의 유해남조류 세포수(`iem_bgalage_cell_co`, cells/mL)다.
  - 그 측정일이 ±3일 안에 있을 때만 채점한다.
  - 측정이 없거나 정답이 결측이면 그 조합은 채점에서 뺀다.
- 분할은 `eval_pairs.csv`의 `split` 열을 따른다.

| split | 기간 | 조합 수 | 쓰임 |
|---|---|---:|---|
| train | 2024년까지 | 2,310 | 최종 학습 |
| valid | 2025년 | 256 | 검증. 최종 학습에 넣을 수 없음(2026-11-02 주최 측 답변) |
| test | 2026년 5~10월 | 124 | 평가 |
| excluded | 2026년 5~10월 밖 | 64 | 채점 안 함 |

- 2025·2026년 관측값도 기준일까지의 값이면 입력으로 쓸 수 있다(공지 721).

### 2.2 지표 정의

기호는 다음과 같다.

- $y_i$: 실측 세포수, $\hat y_i$: 예측 세포수(cells/mL, 0 이상)
- $l_i = \log_{10}(y_i + 1)$, $\hat l_i = \log_{10}(\hat y_i + 1)$
- $n$: 채점 조합 수(2026 평가는 124)

#### lRMSE [원문, 순위 반영]

$$\mathrm{lRMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(l_i - \hat l_i)^2}$$

- 로그 공간의 오차라서 몇 배 틀렸는지를 잰다.
- 0.3은 약 2배, 0.7은 약 5배, 1은 10배 오차에 해당한다.
- 제곱을 하므로 크게 빗나간 소수 조합에 민감하다.

#### lMAE [원문, 순위 반영]

$$\mathrm{lMAE} = \frac{1}{n}\sum_{i=1}^{n}\lvert l_i - \hat l_i \rvert$$

- 전형적인 조합의 배수 오차다. lRMSE보다 큰 오차 몇 건에 덜 흔들린다.

#### NSE [원문, 순위 반영]

Nash-Sutcliffe efficiency. 원 단위로 계산한다. $\bar y$는 채점 대상 실측의 평균이다.

$$\mathrm{NSE} = 1 - \frac{\sum_{i}(y_i - \hat y_i)^2}{\sum_{i}(y_i - \bar y)^2}$$

- 1이면 완벽하다. 0이면 관측 평균을 늘 예측하는 것과 같고, 음수면 그보다 못하다.
- 예측의 치우침과 진폭도 벌점이 된다.
- 원 단위 제곱이라 세포수가 큰 몇 건이 값을 거의 정한다. 2026 평가 구간에서는 원 단위 제곱오차의 81%가 3건(8월 강정·고령)에서 나왔다(`PROB_4602_유해남조류/posthoc_2026/README.md`).

#### R² [원문, 순위 반영]

원 단위 피어슨 상관계수의 제곱이다(공지 721). $m$은 예측의 평균이다.

$$r = \frac{\sum_{i}(y_i - \bar y)(\hat y_i - m)}{\sqrt{\sum_{i}(y_i - \bar y)^2}\sqrt{\sum_{i}(\hat y_i - m)^2}}$$

$$R^2 = \max(r, 0)^2$$

- 상관이 음수면 0으로 본다. 공지 721에 맞춰 정석 코드의 R²를 고친 기록이 있다(`PROB_4602_유해남조류/README_v5.md` 282행).
- **[결정]** 예측이 모두 같으면 상관이 정의되지 않으므로 0으로 둔다.
- 결정계수($1 - SSE/SST$)와 다르다. 예측을 모두 2배로 키워도 값이 그대로다. 크기와 치우침은 NSE가 잡는다.

#### 보조 F1 [원문, 순위 미반영]

실측과 예측 각각 10,000 cells/mL를 넘는지를 양성으로 보고 F1을 낸다.

$$\mathrm{F1} = \frac{2 TP}{2 TP + FP + FN}$$

- 기준 표기가 원문마다 다르다. 번들 README는 "초과", 웹 문제 설명은 "이상"이다.
  - 코드는 초과(>)를 쓴다.
  - 번들 2,754건 중 실측이 정확히 10,000인 조합은 없어 결과는 같다(2026-11-09 확인).
- 실측과 예측 모두 양성이 없으면 분모가 0이다. 코드는 이때 0을 돌려준다.
- 실측의 초과 비율이 높은 해에는 쉽게 높아진다. 2026 평가 구간은 57%가 초과라서 기준일 값 유지만으로도 0.84가 나온다. 순위에 넣지 않는 참고값으로만 본다.

#### 지표 요약

| 지표 | 계산 공간 | 좋은 방향 | 완벽한 값 | 주로 반응하는 것 |
|---|---|---|---:|---|
| lRMSE | log10 | 낮을수록 | 0 | 큰 배수 오차 |
| lMAE | log10 | 낮을수록 | 0 | 전형적인 배수 오차 |
| NSE | 원 단위 | 높을수록 | 1 | 고농도 몇 건의 절대 오차, 치우침 |
| R² | 원 단위 | 높을수록 | 1 | 고농도의 오르내림을 따라가는지 |
| F1 | 10,000 경계 | 높을수록 | 1 | 경계 초과 여부 |

### 2.3 대회 순위 산식 [원문, 공지 721]

1. 평가 124건을 지점 구분 없이 합쳐 lRMSE, lMAE, R², NSE를 계산한다.
2. 네 지표마다 팀 순위를 매긴다. lRMSE와 lMAE는 낮을수록, R²와 NSE는 높을수록 상위다.
3. 네 순위의 평균(가중치 동일)으로 최종 순위를 정한다.
4. 평균 순위가 같으면 lRMSE, NSE, lMAE, R² 순으로 가린다.
5. 목표 성능(R² 0.6, NSE 0.5 이상)과 보조 F1은 순위에 넣지 않는다.

벤치마크에는 다음과 같이 적용한다. **[결정]**

- 주 지표는 현행 flybench처럼 lRMSE로 둔다. 모델 간 차이와 구간은 lRMSE로 내고, 나머지 세 지표도 함께 적는다.
- 대회식 순위 평균은 비교 모델끼리 매긴 보조 요약으로만 쓴다. 순위는 차이의 크기를 버리므로 결론의 근거로 쓰지 않는다.
- 한 지표 안에서 값이 같을 때의 처리는 공지에 없다. 같은 값에는 같은 순위(최소 순위)를 준다.

### 2.4 벤치마크에서 계산할 것 [결정]

#### (가) 롤링 백테스트 2019~2025

현행 flybench의 분할이다.

- 평가 연도 Y는 기준일이 Y년 5~10월인 조합이다.
- 학습은 정답일이 (Y-1)년 1월 1일보다 앞선 조합, 검증은 (Y-1)년 5~10월 조합이다.

집계는 두 가지를 함께 낸다.

- **연평균**: 연도별로 지표를 계산해 평균한다. 현행 `report.py`와 ① 비교값이 이 방식이다.
- **합산**: 7개 연도의 시험 조합을 합쳐 한 번 계산한다. 대회와 같은 계산법이다.

합산 NSE·R²는 연평균보다 높게 나오기 쉽다. 연도마다 다른 수준을 맞히는 것도 점수가 되기 때문이다. ① CatBoost는 연평균 NSE 0.141, 합산 0.181이다.

#### (나) 2026 평가 124건

대회와 같은 조건이다.

- 학습: `split == "train"` 2,310건
- 조기 종료와 학습률 선택: `split == "valid"` 256건
- 시험: `split == "test"` 124건

현행 분할 규칙에 Y=2026을 넣으면 시험 124건은 같다. 하지만 학습은 2,305건이 된다(기준일 2024-12-30, 정답일 2025-01-06인 5건이 빠짐). 검증도 151건(2025년 5~10월만)이 된다. 대회 조건에 맞추려면 `split` 열을 그대로 쓴다.

① 비교값으로는 같은 분할로 학습한 CatBoost의 2026 예측이 필요하다. 현재 `bundle/algae.npz`의 `p_catboost`에는 2019~2025 백테스트 예측만 있다.

#### (다) 기준선

기준일 값 유지(예측 = 기준일 측정값, `ly_k0`)를 함께 적는다. 모델이 이것보다 나아야 의미가 있다.

#### 참고값 (2026-11-09 6절 코드로 계산)

| 모델 | 시험 구간 | 집계 | lRMSE | lMAE | NSE | R² | F1 |
|---|---|---|---:|---:|---:|---:|---:|
| ① CatBoost | 백테스트 2019~2025, 968건 | 연평균 | 0.7418 | 0.5475 | 0.1405 | 0.2431 | 0.5432 |
| ① CatBoost | 백테스트 2019~2025, 968건 | 합산 | 0.7407 | 0.5439 | 0.1814 | 0.2498 | 0.6458 |
| 기준일 값 유지 | 백테스트 2019~2025, 968건 | 연평균 | 0.8865 | 0.6066 | -0.3169 | 0.1881 | 0.5435 |
| 기준일 값 유지 | 백테스트 2019~2025, 968건 | 합산 | 0.8835 | 0.6003 | -0.0794 | 0.2241 | 0.6974 |
| 기준일 값 유지 | 2026 평가, 124건 | 합산 | 0.9022 | 0.6331 | -0.3023 | 0.1201 | 0.8414 |

기준일 값 유지 대비 ① CatBoost의 백테스트 합산 lRMSE 개선은 0.143이다. 14일 블록 부트스트랩 90% 구간은 [0.110, 0.172]다.

### 2.5 주의

- **신경망 출력 처리**: flybench 신경망은 log10 변화량을 학습한다.
  - 예측은 `ly_k0 + 출력`이다. 0보다 작으면 0으로 자른 뒤 지표를 계산한다(`AlgaeTask.to_pred`).
  - 지표 함수의 입력은 log10(세포수+1)이다.
- **과소 예측**: 로그 공간에서 학습한 모델을 원 단위로 되돌리면 평균이 낮게 나와 NSE가 낮아질 수 있다.
  - 정석 모델은 로그 공간 편향 보정(+0.05~+0.10)을 썼다.
  - 신경망에 보정을 넣을지는 모든 모델에 같은 규칙으로 정하고, 보정값은 검증 구간 잔차로만 정한다.
- **원 단위 지표의 민감도**: NSE와 R²는 상위 몇 건이 좌우한다. 모델 간 NSE·R² 차이를 말할 때는 원 단위 오차 상위 5건을 뺀 값도 함께 본다(`posthoc_2026`의 민감도 분석과 같은 방식).

## 3. 어선 (PROB_4601)

### 3.1 Test A: 조업형태 분류

#### 대회 규칙 [원문]

- 업종은 연안복합, 자망, 통발, 채낚기연승낚시 4종으로 고정이다(QnA 536).
- Test A 100척은 모두 학습에 없는 선박이다(문제 설명, QnA 709). 선박마다 조업형태 하나를 제출한다.
- 리더보드는 Test A의 micro-F1이다(QnA 758).

#### 정의

선박 $j$의 정답을 $c_j$, 예측을 $\hat c_j$, 선박 수를 $N$이라 하자. 업종 $k$마다 $TP_k$, $FP_k$, $FN_k$를 센다.

$$\mathrm{microF1} = \frac{2\sum_k TP_k}{2\sum_k TP_k + \sum_k FP_k + \sum_k FN_k} = \frac{1}{N}\sum_{j=1}^{N}\mathbf{1}[\hat c_j = c_j]$$

- 선박마다 정답과 예측이 하나씩이라, 오답 하나는 한 업종의 FP이면서 다른 업종의 FN이다.
- 그래서 FP 합과 FN 합이 모두 오답 수와 같고, micro-F1은 정확도와 같다.

대비되는 macro-F1은 다음과 같다.

$$\mathrm{macroF1} = \frac{1}{4}\sum_{k}\frac{2 TP_k}{2 TP_k + FP_k + FN_k}$$

- micro-F1은 선박이 많은 업종(연안복합)을 많이 맞히면 높아진다.
- macro-F1은 네 업종을 같은 무게로 봐서, 소수 업종(통발, 채낚기연승낚시)을 놓치면 크게 떨어진다.

#### 벤치마크에서 재는 방법 [결정]

1. **분할**: ①과 같은 선박 단위 5-fold를 쓴다. 시험 선박은 학습에 없는 선박이라 Test A 조건과 같다.
2. **선박 단위로 합치기**: flybench는 선박-일마다 4종 확률을 낸다. 시험 선박마다 그 선박의 선박-일 로그 확률을 평균해 가장 큰 업종을 그 선박의 예측으로 한다. ①을 포함한 모든 모델에 같은 규칙을 쓴다.
3. **주 지표**:
   - 선박 단위 정확도(= micro-F1)
   - 모의채점: Test A의 기록 수 분포로 가중한 선박 단위 정확도
4. **보조 지표**: 선박 단위 macro-F1, 업종별 F1, 선박-일 단위 macro-F1·정확도(현행 `report.py`)

`train.py`가 run마다 시험 예측(`*_pred.npz`의 `idx`, `pred`)을 저장하므로, 이미 끝난 run도 다시 학습하지 않고 선박 단위 지표를 계산할 수 있다.

#### 모의채점

Test A 선박은 기록이 매우 적다. 선박당 활동일 중앙값이 6.5일이고, 36%는 시간대 기록이 5건 이하다. 교차검증 선박은 이보다 기록이 많아서, 그대로 재면 실제보다 점수가 높게 나올 수 있다.

그래서 시험 선박을 "예측에 쓴 시간대 기록 수" 구간 $b$로 나눈다. 구간별 정확도 $A_b$를 Test A의 구간 비율 $w_b$로 가중 평균한다. $n_b$는 구간 $b$의 시험 선박 수이고, 합은 시험 선박이 있는 구간에 대해서만 한다. `fable/src/evalkit.py`의 `mock_score`와 같은 방식이다.

$$\mathrm{Mock} = \frac{\sum_b w_b A_b}{\sum_b w_b}$$

$$\mathrm{SE} = \frac{1}{\sum_b w_b}\sqrt{\sum_b w_b^2 \frac{A_b (1 - A_b)}{n_b}}$$

Test A 구간 비율은 2026-11-09에 계산했다. `AI+X/data/문제 데이터_수정_1103_v2`의 테스트셋 CSV에서 제출샘플 테스트A 시트 100척의 기록 수를 센 것이고, 정답은 쓰지 않았다.

| 시간대 기록 수 | 1 | 2 | 3~5 | 6~10 | 11~20 | 21~40 | 41~80 | 81~160 | 161~320 | 321~640 | 641 이상 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 선박 수 | 17 | 10 | 9 | 6 | 4 | 7 | 15 | 8 | 5 | 11 | 8 |

현행 어선 설정(`--max_days_test 20`)은 시험 선박당 20일만 남긴다. 그래서 641 이상 구간이 비고, 그 구간은 식에서 빠진 채 나머지 비율로 다시 정규화된다. 이 영향을 없애려면 시험 선박의 모든 선박-일에 대해 추론만 다시 돌리면 된다(재학습 불필요).

#### 참고값 (2026-11-09 6절 코드로 계산, ① CatBoost의 선박-일 예측을 선박 단위로 합침)

| 모델 | 시험 선박-일 | 선박 수 | 선박 단위 정확도 | 선박 단위 macro-F1 | 모의채점 ± SE |
|---|---|---:|---:|---:|---:|
| ① CatBoost | 선박당 최대 20일(현행) | 7,372 | 0.5921 | 0.5222 | 0.5812 ± 0.0103 |
| ① CatBoost | 모든 선박-일 | 7,372 | 0.5933 | 0.5265 | 0.5811 ± 0.0098 |
| 전부 연안복합 | 선박당 최대 20일(현행) | 7,372 | 0.4951 | 0.1656 | 0.5090 |
| 전부 연안복합 | 모든 선박-일 | 7,372 | 0.4951 | 0.1656 | 0.5254 |

- ① 선박 단위 업종별 F1(현행 표본): 연안복합 0.692, 자망 0.514, 통발 0.227, 채낚기연승낚시 0.657
- 현행 선박-일 단위 값: ① 정확도 0.5801, macro-F1 0.5146(`reports/vessel_days5_test20.md`)
- 대회에 올린 Test A 모델(v7 `c_hWdd_np`)의 모의채점은 0.5925였고, 설정을 바꿔도 0.60 안팎에서 움직이지 않았다(`fable/EXPERIMENTS_1106_night.md`).

### 3.2 Test B: 이상항적과 사고시각

#### 대회 규칙 [원문]

- 선박마다 사고시각 하나를 적는다. 사고가 없다고 보면 빈칸으로 둔다(QnA 709, 724, 754).
- 정량평가는 rfid_id와 사고시각만 쓴다. 시각1~3과 이상항적 점수는 정성평가 대상이다(QnA 736, 775).
- 6시간까지의 오차를 고려한 F1이다. 실제 사고시각에 가까울수록 점수가 높고, 6시간 넘게 차이 나면 0점이다(QnA 709, 758).
- 미사고 선박에 시각을 적으면 오탐이다(QnA 758).
- Test B에는 사고 선박과 미사고 선박이 섞여 있고, 그 비율은 공개되지 않았다.
- **미공개**: 오차에 따라 점수를 얼마나 깎는지(감점 함수)

#### 정의 [결정]

선박 $j$의 실제 사고시각을 $T_j$(미사고면 없음), 제출 시각을 $S_j$(빈칸이면 없음)라 하자.

- 둘 다 있으면 적중 점수는 $g_j = g(\lvert S_j - T_j \rvert)$이고, 아니면 0이다.
- $N_{pred}$는 시각을 적은 선박 수, $N_{true}$는 실제 사고 선박 수다.

$$\mathrm{F1_B} = \frac{2\sum_j g_j}{N_{pred} + N_{true}}$$

감점 함수는 두 가지로 모두 보고한다. $d$는 시간 단위 오차다.

$$g_{hard}(d) = \mathbf{1}[d \le 6]$$

$$g_{lin}(d) = \max(0, 1 - d/6)$$

- $g_{hard}$를 쓰면 보통의 F1이 된다. 정밀도는 적중 수를 $N_{pred}$로, 재현율은 적중 수를 $N_{true}$로 나눈 값이다.
- 공식 감점 함수는 6시간 안에서 1 이하이고 6시간 밖에서 0이므로, $g_{hard}$ 값은 공식 점수의 상한이다.
- $g_{lin}$은 "가까울수록 높다"를 가장 단순하게 옮긴 가정일 뿐이다. 하한은 아니다.

#### 우리 자료로 재는 방법 [결정]

**정답 (약한 정답)**: 학습 기간(2026년 1~6월) 사고현황 167건을 항적과 시공간으로 맞춘 결과를 쓴다(`PROB_4601_어선사고/outputs/accident_matches.csv`, `src/match_accidents.py`). 사고현황에 선박 ID가 없어 위치와 시각으로 맞춘 것이다.

- A등급 39건, B등급 34건, C등급 94건이다. C등급은 후보가 없거나 불확실해 평가에서 뺀다.
- 사고 선박은 A·B 등급으로 맞춘 선박 66척이다(선박당 첫 사고). A등급만으로도 따로 보고한다.
- 미사고 선박은 어느 등급으로도 사고와 맞춰지지 않은 선박 7,282척이다.

**보고 값**: Test B의 사고 비율을 모르므로, 비율에 기대지 않는 두 값과 비율을 가정한 기대 F1을 함께 낸다.

1. **사고 선박 판별 AUC**: 선박 점수(예: 시간대 이상도 상위 5개 평균)로 사고 선박과 미사고 선박을 가르는 ROC AUC
2. **시각 적중**: 사고 선박에서 고른 시각(예: 이상도가 가장 높은 시각)의 $g_{hard}$ 평균(= ±6시간 적중률)과 $g_{lin}$ 평균
3. **기대 F1**: 채움 기준 $t$(선박 점수가 $t$ 이상이면 시각을 적음)와 사고 비율 $\pi$에서 다음 값을 낸다.

$$E[\mathrm{F1_B}] \approx \frac{2 \pi p_t h_t}{\pi p_t + (1 - \pi) q_t + \pi}$$

- $p_t$: 사고 선박 중 채운 비율
- $q_t$: 미사고 선박 중 채운 비율
- $h_t$: 채운 사고 선박의 평균 적중 점수
- $\pi$ = 0.1, 0.3, 0.5로 보고한다. 모두 채우는 경우($p_t = q_t = 1$)는 $2 \pi h / (1 + \pi)$다.

채움 기준은 모든 모델에 같은 규칙으로 정한다. 정석 모델은 학습 미사고 선박 점수의 중앙값을 썼다(`src/testB_threshold.py`). 다만 그 코드는 $h_t$ 대신 사고 선박 전체의 적중률을 넣었다. 벤치마크에서는 채운 선박의 적중 점수를 쓴다.

**참고값**: 정석 모델(v7, A·B 등급 66척)은 선박 단위 AUC가 0.815이고, 최고 시각 ±6시간 적중이 0.091이다(`PROB_4601_어선사고/README.md` 35행).

**현재 범위**: flybench에는 과제 1만 있다. Test B 지표를 내려면 모델이 시간대별 이상도(또는 사고 확률)를 내야 한다.

### 3.3 종합점수

- **[원문]** 결과 제출 화면의 점수는 Test A·B를 합친 종합점수다(QnA 758). 산식은 공개되지 않았다.
- **[원문]** 하루 10회까지 제출할 수 있고, 최고 점수가 최종 평가에 반영된다(QnA 719).
- **[해석]** 제출 이력의 점수로 보면 (A + B) / 2로 보이지만 확인하지 못했다.
- **[결정]** 벤치마크에서는 A와 B를 따로 보고하고 종합점수는 내지 않는다. 꼭 한 숫자가 필요하면 (모의채점 + 기대 F1_B) / 2를 "추정 종합"으로 표기하고 가정한 $\pi$를 함께 적는다.

## 4. 현재 flybench 구현과 대회 정의의 차이

> 2026-11-16: Test B를 뺀 조치를 `comp_metrics.py`·`comp_report.py`로 반영했다. 2026 fold는 `tasks.AlgaeTask.split(2026)`이고, ①의 비교값은 대회에 낸 최종 모델(`refs.py`)이다. 기존 `report.py`(선박-일 macro-F1, 연평균)는 그대로 두었다. 어선 모의채점의 기록 수 구간은 선박의 전체 기록 수로 정했다. 같은 선박끼리 짝지어 비교하려면 모든 모델에 같은 가중이 걸려야 하기 때문이다.

| 항목 | 현재 flybench | 대회 정의 | 조치 |
|---|---|---|---|
| 녹조 R² | `tasks.algae_metrics`가 음의 상관도 그대로 제곱 | 상관이 음수면 0(공지 721) | 6절 `algae_metrics`처럼 양의 상관일 때만 제곱. 기존 run의 연도별 결과 819개 중 3개가 상관 0 이하라 R² 연평균이 조금 바뀜 |
| 녹조 집계 | 연도별 지표의 연평균 | 평가 124건 합산 | 합산 열을 추가하고 연평균과 함께 보고 |
| 녹조 2026 평가 | fold 2019~2025만 | 2026 124건 | `split` 열로 2026 fold 추가. ①의 2026 예측도 필요 |
| 어선 채점 단위 | 선박-일 단위 macro-F1(주), 정확도 | 선박 단위 micro-F1 | 저장된 `*_pred.npz`로 선박 단위 지표를 사후 계산 |
| 어선 시험 표본 | 시험 선박당 최대 20일 | 기록이 적은 신규 선박 100척 | 모의채점 가중을 적용하고, 필요하면 모든 선박-일로 추론 |
| 어선 Test B | 없음 | 시간 오차 F1 | 시간대별 이상도를 내는 과제 2 모델 필요 |

## 5. 보고 양식

**녹조** (모델 × 크기마다 한 줄, 시드 평균 ± 표준편차)

- 백테스트: lRMSE, lMAE, NSE, R², F1을 연평균과 합산 두 벌로
- 2026: 같은 다섯 지표(합산)
- 보조 요약: 비교 모델끼리의 대회식 순위 평균
- 이웃 모델 차이: lRMSE 차이와 부트스트랩 구간

**어선 Test A** (모델 × 크기마다 한 줄)

- 선박 단위 정확도(= micro-F1), 모의채점 ± SE, 선박 단위 macro-F1, 업종별 F1
- 선박-일 단위 macro-F1, 정확도
- 이웃 모델 차이: 선박 단위 정확도 차이와 선박 단위 부트스트랩 구간

**어선 Test B** (과제 2 모델이 있을 때)

- 선박 판별 AUC
- 시각 적중($g_{hard}$, $g_{lin}$)
- $\pi$ = 0.1, 0.3, 0.5의 기대 F1
- A등급만, A·B 등급 두 벌

## 6. 계산 코드

numpy와 pandas만 쓴다. 7절 검증에 쓴 코드와 같다.

```python
import numpy as np
import pandas as pd


# ---------- 유해남조류 ----------
def algae_metrics(y_log, p_log, thr=10_000):
    """y_log, p_log: log10(세포수+1). 대회 순위 지표 4개와 보조 F1."""
    y_log = np.asarray(y_log, float)
    p_log = np.asarray(p_log, float)
    t, p = 10 ** y_log - 1, 10 ** p_log - 1  # 원 단위(cells/mL)
    nse = 1 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2)
    r = np.corrcoef(t, p)[0, 1] if p.std() > 0 else 0.0
    r2 = r ** 2 if r > 0 else 0.0  # 음의 상관·상수 예측은 0
    pos_t, pos_p = t > thr, p > thr
    f1 = 2 * np.sum(pos_t & pos_p) / max(pos_t.sum() + pos_p.sum(), 1)
    return {"n": len(y_log),
            "lRMSE": float(np.sqrt(np.mean((y_log - p_log) ** 2))),
            "lMAE": float(np.mean(np.abs(y_log - p_log))),
            "NSE": float(nse), "R2": float(r2), "F1": float(f1)}


def algae_report(y_log, p_log, year):
    """합산(대회 방식)과 연평균(현행 flybench 방식)을 함께 낸다."""
    y_log, p_log, year = map(np.asarray, (y_log, p_log, year))
    pooled = algae_metrics(y_log, p_log)
    per_year = [algae_metrics(y_log[year == Y], p_log[year == Y]) for Y in np.unique(year)]
    yearly = {k: float(np.mean([m[k] for m in per_year])) for k in ("lRMSE", "lMAE", "NSE", "R2", "F1")}
    return pooled, yearly


def contest_rank(table):
    """table: 모델별 한 행, 열 lRMSE·lMAE·NSE·R2. 공지 721 방식의 순위 평균과 동률 처리."""
    r = pd.DataFrame({
        "lRMSE": table["lRMSE"].rank(method="min"),
        "lMAE": table["lMAE"].rank(method="min"),
        "NSE": table["NSE"].rank(ascending=False, method="min"),
        "R2": table["R2"].rank(ascending=False, method="min"),
    })
    out = table.assign(rank_mean=r.mean(axis=1))
    # 평균 순위 → lRMSE(낮은 순) → NSE(높은 순) → lMAE(낮은 순) → R²(높은 순)
    return out.sort_values(["rank_mean", "lRMSE", "NSE", "lMAE", "R2"],
                           ascending=[True, True, False, True, False])


def block_boot_diff(base_date, y_log, p_a, p_b, metric="lRMSE", block=14, n=5000, seed=0):
    """두 모델의 지표 차이(b − a)와 90% 구간. 같은 해 기준일 14일 블록 단위로 다시 뽑는다."""
    d = pd.to_datetime(pd.Series(base_date))
    key = (d.dt.year * 100 + d.dt.dayofyear // block).to_numpy()
    blocks = [np.flatnonzero(key == k) for k in np.unique(key)]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        diffs.append(algae_metrics(y_log[idx], p_b[idx])[metric] - algae_metrics(y_log[idx], p_a[idx])[metric])
    point = algae_metrics(y_log, p_b)[metric] - algae_metrics(y_log, p_a)[metric]
    return point, np.quantile(diffs, [0.05, 0.95])


# ---------- 어선 Test A ----------
def vessel_level(prob, vessel, eps=1e-9):
    """선박-일 확률 prob [N, 4]를 선박마다 로그 확률 평균으로 합친다. 반환: 선박 ID, 선박별 예측 업종."""
    ids, inv = np.unique(vessel, return_inverse=True)
    logp = np.zeros((len(ids), prob.shape[1]))
    np.add.at(logp, inv, np.log(prob + eps))  # 합의 argmax = 평균의 argmax
    return ids, logp.argmax(1)


def cls_metrics(y, pred, k=4):
    """선박 단위 정답 y, 예측 pred(0..k-1). micro-F1(= 정확도), macro-F1, 업종별 F1."""
    y, pred = np.asarray(y), np.asarray(pred)
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)  # 행 = 정답, 열 = 예측
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    f1_c = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    micro = 2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum())
    return {"n": len(y), "micro_f1": float(micro), "acc": float(np.mean(y == pred)),
            "macro_f1": float(f1_c.mean()), "f1_by_class": f1_c}


ROW_BINS = [0, 1, 2, 5, 10, 20, 40, 80, 160, 320, 640, 10 ** 9]  # (lo, hi] 시간대 기록 수 구간
TESTA_COUNTS = np.array([17, 10, 9, 6, 4, 7, 15, 8, 5, 11, 8])  # 테스트A 100척의 구간별 선박 수


def mock_score(correct, n_rec, counts=TESTA_COUNTS):
    """correct: 선박별 정답 여부, n_rec: 그 선박 예측에 쓴 시간대 기록 수."""
    correct, n_rec = np.asarray(correct, float), np.asarray(n_rec)
    w = counts / counts.sum()
    b = np.digitize(n_rec, ROW_BINS[1:], right=True)
    n_b = np.bincount(b, minlength=len(w))
    ok = n_b > 0
    acc_b = np.bincount(b, weights=correct, minlength=len(w))[ok] / n_b[ok]
    score = np.sum(w[ok] * acc_b) / w[ok].sum()
    se = np.sqrt(np.sum(w[ok] ** 2 * acc_b * (1 - acc_b) / n_b[ok])) / w[ok].sum()
    return float(score), float(se), int((~ok).sum())  # 마지막 값: 시험 선박이 없는 구간 수


# ---------- 어선 Test B ----------
def g_hard(d_hours, tol=6.0):
    return (np.asarray(d_hours) <= tol).astype(float)


def g_lin(d_hours, tol=6.0):
    return np.clip(1 - np.asarray(d_hours) / tol, 0, None)


def testb_f1(true_time, pred_time, g=g_hard):
    """선박별 실제 사고시각(없으면 NaT)과 제출 시각(빈칸이면 NaT)으로 시간 오차 F1."""
    T = pd.to_datetime(pd.Series(true_time)).reset_index(drop=True)
    S = pd.to_datetime(pd.Series(pred_time)).reset_index(drop=True)
    both = T.notna() & S.notna()
    d = (S[both] - T[both]).abs().dt.total_seconds().to_numpy() / 3600
    credit = g(d).sum()
    return float(2 * credit / max(T.notna().sum() + S.notna().sum(), 1))


def expected_f1_b(score_acc, credit_acc, score_norm, thr, pi):
    """score_acc·credit_acc: 사고 선박의 점수와 적중 점수(0~1), score_norm: 미사고 선박 점수.
    점수가 thr 이상인 선박만 시각을 적을 때, 사고 비율 pi에서의 기대 F1."""
    score_acc, credit_acc, score_norm = map(np.asarray, (score_acc, credit_acc, score_norm))
    fill = score_acc >= thr
    p, q = fill.mean(), (score_norm >= thr).mean()
    h = credit_acc[fill].mean() if fill.any() else 0.0
    return float(2 * pi * p * h / (pi * p + (1 - pi) * q + pi))
```

flybench 시험 예측에 쓰는 법은 다음과 같다. `idx`와 `pred`는 `report.py`의 `gather()`가 시드마다 돌려주는 값(모든 fold의 시험 행 번호와 예측)이다.

```python
import numpy as np
import pandas as pd
import tasks

# 녹조: pred는 log10(세포수+1) 예측
T = tasks.AlgaeTask()
pooled, yearly = algae_report(T.y[idx], pred, T.year[idx])

# 어선: pred는 선박-일별 4종 확률
V = tasks.VesselTask()
rec = np.bincount(V.rec_day, minlength=len(V.y))  # 선박-일마다 시간대 기록 수
ids, pv = vessel_level(pred, V.vessel[idx])
yv = pd.Series(V.y[idx]).groupby(V.vessel[idx]).first().reindex(ids).to_numpy()
nv = pd.Series(rec[idx]).groupby(V.vessel[idx]).sum().reindex(ids).to_numpy()
m = cls_metrics(yv, pv)                        # micro_f1, acc, macro_f1, f1_by_class
score, se, empty_bins = mock_score(pv == yv, nv)
```

## 7. 검증 기록 (2026-11-09)

6절 코드를 실제 데이터에 돌려 확인한 것이다.

- `algae_metrics`의 lRMSE, lMAE, NSE, F1은 무작위 입력 200세트에서 `tasks.algae_metrics`와 같다. R²만 음의 상관을 0으로 처리하는 점이 다르다.
- ① CatBoost 백테스트 연평균 다섯 지표가 `reports/algae_default.md` 값과 소수 넷째 자리까지 같다.
- 2026 기준일 값 유지의 다섯 지표가 `posthoc_2026/README.md` 값과 같다.
- ① CatBoost 선박-일 정확도 0.5801이 `reports/vessel_days5_test20.md`와 같다.
- 선박 단위 micro-F1과 정확도가 같은 값임을 확인했다.
- `testb_f1`, `expected_f1_b`는 손으로 계산한 작은 예제와 같은 값을 낸다.
- Test A 100척의 기록 수 분포(활동일 중앙값 6.5일, 5건 이하 36%)가 기존 기록과 같다.

## 8. 근거 문서

- 녹조 문제 설명: `competition/PROB_4602_유해남조류/docs/problem_description.md`(2026-10-15판)
- 녹조 번들 README(분할, 평가지표): `competition/PROB_4602_유해남조류/data/algae_contest_2026/README.md`
- 녹조 공지 721 반영 기록: `competition/PROB_4602_유해남조류/README.md` "공지 721로 확정된 규칙", `README_v5.md` 282행
- 녹조 정석 지표 코드: `competition/PROB_4602_유해남조류/src/common.py`의 `metrics`
- 어선 문제 설명: `competition/PROB_4601_어선사고/docs/problem_description.md`
- 어선 QnA 답변 요약: `competition/PROB_4601_어선사고/README.md` 16~17행, 53행
- 어선 모의채점: `fable/src/evalkit.py`
- 어선 Test B 채움 기준: `competition/PROB_4601_어선사고/src/testB_threshold.py`
