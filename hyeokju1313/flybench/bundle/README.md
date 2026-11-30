# 입력 묶음

| 파일 | 내용 | 만드는 스크립트 |
|---|---|---|
| `vessel.npz` | 어선 과제 1: 선박-일 399,025개의 시간대 기록 특징, 정답, fold (366MB) | `../prepare_vessel.py` |
| `algae.npz` | 녹조: (지점, 기준일) 2,754개의 특징, 정답, 분할 | `../prepare_algae.py` |
| `circuits/k1500.npz`, `k10000.npz`, `full.npz` | 커넥톰 회로 3단계(부호 있는 연결, 입력 뉴런) | `../prepare_circuits.py` |

대회 데이터는 주최 측에서 교내 과제 제출 용도로 사용 허락을 받은 것이다. 이 레포(비공개) 밖으로 내보내지 않는다.

## vessel.npz 합치기

`vessel.npz`는 GitHub 파일 한도(100MB)를 넘어서 95MB 조각(`vessel.npz.part-aa` 등)으로 올렸다. 클론한 뒤 한 번 합친다.

```
cd hyeokju1313/flybench/bundle
cat vessel.npz.part-* > vessel.npz
shasum -a 256 vessel.npz   # 9d65fc74d1d4a12392e376a0d727f9f359484dd5fbcee35e992f59ece2addc38
```
