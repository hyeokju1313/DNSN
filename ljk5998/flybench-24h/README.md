# 24시간 예산 전뇌 벤치마크

기존 실험의 [결과 요약](RESULTS.html), [집계와 그래프](runs/main/report/index.html), [배선 교체 진단](diagnostics/fishing-wiring/findings.md)은 내려받아 바로 열 수 있다. 아래는 원자료를 가진 팀원이 같은 설정으로 별도 실행을 재현하기 위한 절차다. 모든 명령의 작업 디렉터리는 이 파일이 있는 `flybench-24h/`다.

## 실험 조건

| 항목 | 어선 조업형태 분류 | 유해남조류 7일 예측 |
|---|---|---|
| 분할 | 선박 단위 5-fold, 1027판으로 재구성 | 2019~2025 연도별 백테스트, 2026년 별도 평가 |
| 학습 | 분할마다 800척에서 하루씩 추출 | 연도·관측소 비율에 따라 최대 800건, 첫 분할 618건 |
| 검증·시험 | 검증은 선박당 하루, 시험은 7,372척의 399,025 선박-일 전체 | 검증·시험은 해당 분할 전체, 백테스트 968건, 2026년 124건 |

비선형 전뇌, 재배선 전뇌, 파라미터 수를 맞춘 GRU, 일반 GRU, CatBoost가 동일한 분할·표본을 사용한다. 신경망은 배치 1로 1,000회 업데이트하며 200회마다 검증한다. 모델 5개 × 시드 3개 × 분할 13개로 총 195개 조합이다. 어선 모의채점에는 1103 v2의 외부 가중치를 사용했다. 2026년 남조류 시험은 선행 프로젝트에서 노출된 적이 있어 탐색적 평가로 해석한다. [학습 설정](configs/main.json) · [지표 정의](METRICS_SOURCE.md)

## 입력 자료와 환경

- **어선**은 1027판의 라벨 있는 월별 V-Pass CSV 6개를 사용한다. 압축을 푼 자료의 원래 폴더 구조를 유지하고 아래에서 그 상위 경로를 지정한다. **남조류**는 `algae_measure.csv`, `asos_daily.csv`, `stations.csv`, `eval_pairs.csv`가 들어 있는 대회 폴더를 사용한다. 각 파일의 원본 SHA-256과 분할별 표본 해시는 [입력 검증표](configs/input_reference.json)에 있다.
- **전뇌**는 FlyWire FAFB v783 주석과 연결표를 사용한다. [FlyWire 입력 명세](configs/flywire_inputs.json)의 두 URL에서 파일을 받아 명세의 `name`과 같은 이름으로 한 폴더에 둔다. 그래프 준비 코드는 두 파일의 SHA-256을 검사하고 뉴런 139,255개, 방향 연결 15,091,983개의 그래프를 만든다. 팀원의 Janelia 수컷 CNS 번들은 이 구현과 그래프 형식·뉴런 집합이 다르다.
- 원 실행 환경은 Windows, Python 3.12.14, NVIDIA RTX 5060 Ti 8GB, PyTorch 2.9.1 + CUDA 12.8이다. 활성화한 가상환경에서 다음을 실행한다. 최종 보고서의 브라우저 검사는 Node.js와 Chromium을 사용한다.

```sh
python -m pip install -r requirements.txt
npm install --no-save --package-lock=false playwright@1.62.1
npx playwright install chromium
```

## 재현 순서

아래 세 원자료 경로를 각자 보유한 폴더로 바꿔 실행한다. 그래프와 학습용 입력은 `data/` 아래에 생성된다.

```sh
python prepare_graph.py --raw "path/to/flywire"
python prepare_fishing.py --raw "path/to/어선사고"
python prepare_algae.py --raw "path/to/algae_contest_2026"
python check_splits.py
```

`check_splits.py`는 기존 13개 분할과 전체·선정 표본의 ID, 순서, 개수를 비교한다. 학습과 배선 진단을 재현하는 명령은 다음과 같다.

```sh
python runner.py
python diagnose_fishing_wiring.py predictions
python diagnose_fishing_wiring.py probes
python diagnose_fishing_example.py
python report_fishing_wiring.py
```

학습·평가·보고서·최종 검증은 `runner.py`가 순서대로 수행한다. 결과는 `runs/reproduction/`에 생성되며 배선 진단은 그 아래 `diagnostics/fishing-wiring/`에 저장된다. Windows에서는 `./stop-main.ps1`로 체크포인트 저장을 요청하고 `python runner.py --resume`으로 재개할 수 있다. 최종 검증만 반복하려면 완성된 재현 실행에서 `python verify_results.py --run runs/reproduction --require-complete`을 실행한다.

공유본에서는 원자료 위치, 결과 경로, 브라우저 실행 경로를 이식했고 분할 검사는 원 실행의 표본 해시를 참조한다. 새 위치에서 재생성한 메타데이터에는 그 경로와 준비 시간이 들어가므로 원 실행의 파일 해시와 달라질 수 있다. `runs/main/`에는 원 실행에서 검증 손실로 선택한 체크포인트 195개(`best.pt` 또는 `best.cbm`)와 예측이 보관돼 있다. 학습 재개용 상태, 원자료 특징 텐서와 그래프 캐시는 새 실행 시 생성된다.
