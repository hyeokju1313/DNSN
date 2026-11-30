#!/bin/zsh
# GPU 단계: 엔진 수명 M2(커넥톰, 무작위 망). 챗봇 Stage 2는 2026-11-30 챗봇을 접으면서 뺐다(trash/regqa)
cd "$(dirname $0)/.."
PY=${PY:-../.venv/bin/python}
for v in connectome random; do
  echo "=== $(date '+%H:%M:%S') M2 $v"
  $PY -u cmapss/m2_train.py --variant $v --stride 10 --epochs 8 --patience 3 2>&1 | grep --line-buffered -vE "Warning|sparse_coo_tensor|detach|gain.:"
done
echo "=== M2 DONE $(date '+%H:%M:%S')"
