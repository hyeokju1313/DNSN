# 예측 점수 검산

`flybench-24h`에서 `python verify_scores.py --check-weights`를 실행한다. Python과 NumPy로 195개 예측의 SHA-256과 분할별 시험 행을 확인하고, 각 실행의 점수를 [당시 감사 결과](../runs/main/report/final_audit.json)와 대조한다. 다섯 모델의 집계 점수와 시드 표준편차, 남조류 농도 유지 기준선까지 [결과표](../runs/main/report/summary.csv)의 23개 행에 대응한다. `--check-weights`를 주면 함께 저장된 최적 체크포인트의 파일 해시도 검증한다. 신뢰구간은 [당시 계산한 쌍체 재표집 결과](../runs/main/report/paired_intervals.csv)에서 확인할 수 있다.

- `fishing.npz`의 배열 순서는 어선 399,025개 선박-일의 예측 행 인덱스와 같다. `group`은 같은 선박의 여러 날짜를 묶기 위해 부여한 익명 정수이고, `y`는 업종, `fold`는 시험 폴드, `n_rec`는 사용한 시간대 기록 수다. 선박 단위 점수는 날짜별 로그 확률을 선박별로 합쳐 계산한다.
- `algae.npz`는 백테스트 968건과 2026년 124건의 시험 행만 담는다. `idx`는 원래 행 인덱스, `fold_year`는 시험 연도, `y_log`와 `persistence`는 각각 정답과 기준일 관측치의 log10(세포수+1) 값이다.
- 각 실행의 `predictions.npz`는 원래 바이트를 그대로 보존했다. 2026년 실행의 동결 기록 1개와 지표 파일 15개에는 원래 PC의 절대경로가 있어 공유본에서 실험 루트 기준 경로로 바꿨다. `share_path_changes.json`은 해당 16개 파일의 원본·공유본 SHA-256을 기록한다. 당시 동결 검증에 쓰인 해시는 원본 파일에 대응한다.
