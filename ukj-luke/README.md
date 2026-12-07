# ukj-luke

AI+X 4조 DNSN 프로젝트 중 ukj-luke의 작업 폴더다.

## 폴더

| 폴더 | 내용 |
|---|---|
| [`fishing_testA/`](fishing_testA/) | 어선(PROB_4601) Test A 업종 분류 학습: 선박 특징 60개와 기준선 → 1차 보완(희소 증강·규제 선택) → 2차 보완(주변 선박 업종 비율). 코드, 결과 json·csv, 차트, 실행 로그 |
| [`team_log_review/`](team_log_review/) | 팀 학습로그(`학습로그_통합.md`)의 결과가 각각 어떤 학습인지 해석한 문서와 차트 11개 |

## 요약

| 항목 | 내용 |
|---|---|
| 학습 환경 | MacBook Apple M5(10코어), 메모리 24GB, macOS 26.4, **CPU만 사용** (scikit-learn HistGradientBoosting) |
| Python | 학습 3.14.6(pandas 3.0.2, scikit-learn 1.8.0), 특징 추출 3.9.6(pandas 2.3.3) |
| 데이터 | 대회 `문제 데이터_수정_1027`판, 학습 선박 7,372척. 원본·가공 데이터는 올리지 않음 |
| 결과 | 모의채점 0.541(기준선) → **0.591(F: 희소 증강 + 규제·반복 수 선택)**. 2차 보완(주변 업종 비율)은 F와 차이 없음 |
| 제출 | 제출 후보는 F. 아직 제출하지 않음 |

자세한 내용은 [`fishing_testA/README.md`](fishing_testA/README.md)에 있다.
