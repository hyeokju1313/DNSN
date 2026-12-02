# DNSN

Drosophila Central Nervous System Network. 수컷 초파리 중추신경계 커넥톰(Janelia male CNS v1.0)으로 만든 모델을 다루는 AI+X(2026년 2학기) 4조 프로젝트 레포다. 팀원 4명이 같은 주제·같은 데이터로 각자 실험하고, 결과를 `final/`에 모은다.

## 폴더

| 폴더 | 내용 |
|---|---|
| [`data/`](data/) | 대회 원본 데이터(어선·녹조), 팀 공통 |
| [`hyeokju1313/`](hyeokju1313/) | hyeokju1313 작업 |
| [`oknos7f/`](oknos7f/) | oknos7f 작업 |
| [`ukj-luke/`](ukj-luke/) | ukj-luke 작업 |
| [`ljk5998/`](ljk5998/) | ljk5998 작업 |
| [`final/`](final/) | 최종발표 취합본 |
| [`trash/`](trash/) | 하지 않기로 한 작업 보관 |

## 데이터

- 이 레포는 비공개다. 대회 데이터(KISTI 경진대회 어선·녹조)는 주최 측에서 교내 과제 제출 용도로 사용 허락을 받아 함께 올린다. 팀 밖으로 공유하지 않는다.
- 대회 원본은 [`data/`](data/)에 있다. 어선 자료는 조각으로 올렸으니 레포 루트에서 `python3 data/unpack.py`를 한 번 실행해 푼다.
- GitHub은 100MB가 넘는 파일을 받지 않는다. 큰 파일은 `.gitignore`에 넣거나 조각으로 나눠 올리고, 받거나 합치는 방법을 그 폴더 README에 적는다.
- 가상환경 `.venv`는 레포 루트에 두고 올리지 않는다.
