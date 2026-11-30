#!/bin/zsh
# 개선 실험 2·3 (오류 분석 1절 "덜 학습"을 겨냥). 어선 k1500, ② GRU·③ 커넥톰·④ 재배선에 같은 조건. Mac MPS.
#   앵커: 기존 Kaggle T4 run과 같은 설정(③ fold0 seed0 lr 1e-3)을 Mac에서 다시 돌려 플랫폼 차이를 잰다.
#   실험 2: 학습률 후보 상한을 넓힌다(3e-3 추가). 나머지 조건은 기존과 같다(최대 20 epoch, patience 3).
#           기존 run(1e-3·3e-4·1e-4)과 합쳐 네 후보 중 검증 손실로 고른다.
#   실험 3(학습 길이 60 epoch)은 오래 걸려(Mac 3~4시간) 2026-11-30에 보류했다. run_opt_exp3.sh로 따로 돌린다.
# 실행: ./run_opt_experiments.sh > logs/opt_experiments.log 2>&1
cd "$(dirname $0)"
PY=${PY:-../../.venv/bin/python}
COMMON=(--task vessel --sizes k1500 --folds all --seeds 0,1,2 --max_days 5 --max_days_test 20 --device auto)
echo "=== $(date '+%m-%d %H:%M:%S') 앵커"
$PY -u train.py --task vessel --model conn --sizes k1500 --folds 0 --seeds 0 --lrs 1e-3 --max_days 5 --max_days_test 20 --out results_anchor_mac
for m in gru_match conn rewire; do
  echo "=== $(date '+%m-%d %H:%M:%S') 실험 2 $m"
  $PY -u train.py --model $m $COMMON --lrs 3e-3 --out results_exp2_lr3e3
done
echo "=== $(date '+%m-%d %H:%M:%S') OPT DONE"
