#!/bin/zsh
# 개선 실험 3(보류, 2026-11-30): 학습 길이를 늘린다(최대 60 epoch, patience 10). 학습률 후보는 기존 세 개. 어선 k1500 ②③④, Mac MPS 3~4시간 예상.
# 실행: ./run_opt_exp3.sh > logs/opt_exp3.log 2>&1
cd "$(dirname $0)"
PY=${PY:-../../.venv/bin/python}
COMMON=(--task vessel --sizes k1500 --folds all --seeds 0,1,2 --max_days 5 --max_days_test 20 --device auto)
for m in gru_match conn rewire; do
  echo "=== $(date '+%m-%d %H:%M:%S') 실험 3 $m"
  $PY -u train.py --model $m $COMMON --lrs 1e-3,3e-4,1e-4 --max_epochs 60 --patience 10 --out results_exp3_ep60
done
echo "=== $(date '+%m-%d %H:%M:%S') EXP3 DONE"
