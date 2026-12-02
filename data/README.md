# 대회 원본 데이터

4조 팀원이 같은 원본을 쓰도록 2026 KISTI DATA·AI 경진대회 두 문제의 배포 자료를 이곳에 둔다. 이 레포는 비공개다. 주최 측에서 교내 과제 제출 용도로 사용 허락을 받은 자료이므로 팀 밖으로 공유하지 않으며, 발표와 보고서에는 출처를 적는다.

| 폴더 | 문제 | 포함 파일 |
|---|---|---|
| `vessel/` | PROB_4601 어선 항적 | 2026년 1~6월 V-Pass 학습 항적 CSV 6개(풀면 5.5GB)와 어선 사고현황 xlsx 파일. 주최 측 zip(646MB)을 95MB 조각 7개로 나눠 올렸다. |
| `algae/` | PROB_4602 유해남조류 | 배포 번들의 `algae_contest_2026/` 파일 8개(9.6MB), 데이터 사전 `06_data_dictionary.xlsx`, 주최 측 수집 스크립트 `03_collect_dataset.py` |

녹조 자료는 그대로 쓰면 된다. 어선 자료는 아래 방법으로 압축을 한 번 풀어야 한다.

## 어선 자료 풀기

레포 루트에서 아래 명령을 실행한다. 표준 라이브러리만 사용하며 Python 3.9, 3.12, 3.15에서 동작을 확인했다.

```
python3 data/unpack.py
```

- 조각 파일을 합쳐 zip의 sha256을 검증한 뒤, `data/vessel/raw/`에 원래 폴더 구조대로 압축을 풀고 CSV 6개의 sha256을 확인한다. 압축을 다 풀면 합친 zip 파일은 삭제한다(남기려면 `--keep-zip`을 붙인다).
- 디스크 여유 공간이 6.2GB쯤 필요하다(풀린 파일 5.5GB, 합치는 동안 생기는 zip 0.65GB).
- 주최 측 zip은 파일 이름을 CP949로 저장했다. macOS `unzip` 같은 도구로 풀면 한글 파일 이름이 깨질 수 있어 이 스크립트로 푼다.
- `raw/` 폴더와 합친 zip 파일은 `.gitignore`에 들어 있어 커밋되지 않는다.

압축을 풀고 나면 폴더 구조는 다음과 같다.

```
data/vessel/raw/
├── 26년 1~6월 어선 사고현황(테스트 데이터).xlsx
└── vpass_26년(1월_6월) 데이터/vpass_1월_6월 데이터/
    ├── vpass_1월 데이터.csv
    ├── …
    └── vpass_6월 데이터.csv
```

## 사용 예

ljk5998의 `flybench-24h`는 `--raw` 옵션에 위 경로를 넘기면 된다. 어선 데이터는 경로에 `vpass_26`이 들어간 CSV를 찾는다.

```
cd ljk5998/flybench-24h
python prepare_fishing.py --raw ../../data/vessel/raw
python prepare_algae.py --raw ../../data/algae/algae_contest_2026
```

hyeokju1313의 `flybench`는 레포에 올라간 특징 묶음(`hyeokju1313/flybench/bundle/`)을 읽으므로 원본 압축을 풀지 않아도 실행된다.

## 판본과 확인값

- 어선 zip은 주최 측 0928 수정판이다. sha256은 `286c97e3714a4b954d02ebcea447b8a8b6f647ef1c23111acfb756a103c95a20`, md5는 `153e52f12a7cb34b7baba66828aa3b43`이다(10-21에 사이트에서 다시 내려받은 zip과 md5가 같다).
- 이후 공개된 10-27판, 11-03판, 11-03 v2판에서는 테스트셋과 제출 샘플만 추가되거나 바뀌었다. 학습 CSV 6개와 사고현황 xlsx는 바이트 단위로 같다(11-03 v2판과 sha256으로 대조).
- CSV 6개의 sha256은 `unpack.py`의 `CSV_SHA256`에 있고, ljk5998의 `configs/input_reference.json`에 적힌 값과 같다.
- 테스트셋(2025년 1~6월 항적 CSV 6개, 풀면 약 7.5GB)은 올리지 않았다. 대회 규정상 예측에만 쓸 수 있고 학습에는 쓸 수 없으며(QnA 754), 정답이 없어 벤치마크에도 쓰지 않는다.
- 녹조 `algae_contest_2026/`의 파일 8개는 배포 zip `02_dataset_bundle_algae2026.zip` 안의 파일과 바이트 단위로 같다. 따라서 zip은 빼고 풀린 파일만 올렸다.

## 출처

- 어선: 2026 KISTI DATA·AI 경진대회 PROB_4601 배포 자료(해양경찰청 V-Pass 항적, 어선 사고현황)
- 녹조: 같은 대회 PROB_4602 배포 번들. 원천 기관과 라이선스는 `algae/algae_contest_2026/README.md`의 "출처 및 라이선스" 항목에 있다(국립환경과학원 조류경보제, WAMIS 다목적댐 일자료, 한국수자원공사 다목적댐 운영 정보, 기상청 ASOS). 기상청 자료를 쓴 표나 그림에는 "출처: 기상청"과 가공 사실을 함께 적는다.
