# hyeokju1313

AI+X 4조 DNSN 프로젝트 중 hyeokju1313의 작업이다. 수컷 초파리 CNS 커넥톰(Janelia male CNS v1.0)으로 만든 모델을 같은 크기의 일반 신경망, 배선을 무작위로 다시 섞은 망, 대회에 낸 정석 모델과 비교한다.

결과 요약(팀 공유용): [`RESULTS.md`](RESULTS.md)

## 폴더

| 폴더 | 과제 | 상태 | 요약 |
|---|---|---|---|
| [`flybench/`](flybench/) | 대회 데이터 두 개(어선 조업형태 분류, 녹조 7일 예측)로 커넥톰 모델 벤치마크 | 본 실험 | 대회 제출 모델을 100%로 놓은 회수율에서 커넥톰은 같은 크기 GRU보다 낮거나 같았고, 차수 보존 재배선과 차이가 없었다. 요약 [`flybench/reports/comp_summary.md`](flybench/reports/comp_summary.md) |
| [`cmapss/`](cmapss/) | 항공엔진 잔여수명 예측(NASA C-MAPSS FD001) | v0 | 커넥톰 저장소 시험 RMSE 17.07로 무작위 망과 같았고, 배선 섞은 망(13.36)이 더 좋았다 |
| `flycns/` | 공통 라이브러리 | | 커넥톰 불러오기, 신경전달물질 부호, 입력 비율 정규화, 대조군(무작위·배선 섞기·가중치 섞기), 부위 절제, 부분 커넥톰 |
| `data/` | 공통 커넥톰 데이터 | | 올리지 않음. 받는 방법은 [`data/README.md`](data/README.md) |

학사규정 챗봇(옛 `regqa/`)은 2026-11-30 하지 않기로 해서 [`../trash/regqa/`](../trash/regqa/)로 옮겼다.

프로젝트 폴더마다 실행 방법(`README.md`)이 있다. cmapss는 기획서(`proposal.md`)와 결과 보고서(`REPORT.md`), flybench는 실험 계획(`PLAN_v2.md`), 지표 정의(`METRICS.md`), 보고서(`reports/`)가 있다.

## 환경

```
git clone https://github.com/hyeokju1313/DNSN.git
cd DNSN
python3 -m venv .venv
.venv/bin/pip install -r hyeokju1313/requirements.txt
```

- 가상환경은 레포 루트(`DNSN/.venv`)에 둔다.
  - cmapss: `hyeokju1313/`에서 `../.venv/bin/python cmapss/...`
  - flybench: `hyeokju1313/flybench/`에서 `../../.venv/bin/python ...`
- 스크립트가 스스로 `hyeokju1313/`를 import 경로에 넣으므로 `from flycns.connectome import build_matrix`로 커넥톰을 쓸 수 있다.
- 개발 기기: Apple M5 Pro, 메모리 24GB, Python 3.14.3.
  - 이 기기에서는 시스템 파이썬 패키지를 공유(`python3 -m venv --system-site-packages .venv`)하고, kiwipiepy와 matplotlib만 venv에 설치했다.
  - cmapss 저장소 계산은 CPU 12개 프로세스로, 역전파 학습은 Apple GPU(MPS)로 돌렸다.
  - flybench 본 실험은 Kaggle T4×2에서 docker 이미지를 고정해 돌렸다([`flybench/README.md`](flybench/README.md)).
- 데이터 준비:
  - 커넥톰: [`data/README.md`](data/README.md)
  - C-MAPSS: [`cmapss/data/README.md`](cmapss/data/README.md)
  - 대회 데이터: flybench 입력 묶음이 [`flybench/bundle/`](flybench/bundle/)에 있다. `vessel.npz`는 조각을 합쳐 쓴다([`flybench/bundle/README.md`](flybench/bundle/README.md)). 묶음을 원본에서 다시 만들거나 기준 예측(`refs.py`)을 다시 뽑으려면 레포 밖 대회 작업 폴더(`AI+X/competition/PROB_4601_어선사고`, `PROB_4602_유해남조류`)가 필요하다.

## 주의

- 로그를 grep으로 거를 때는 `grep --line-buffered`를 쓴다. 안 그러면 진행 줄이 끝날 때까지 로그에 안 보인다.
- 백그라운드 실험을 강제로 멈추면 저장소 작업자 프로세스가 부모 없이 남을 수 있다. `ps -o pid,ppid,command -ax | awk '$2==1 && /multiprocessing-fork/'`로 확인해 정리한다.
