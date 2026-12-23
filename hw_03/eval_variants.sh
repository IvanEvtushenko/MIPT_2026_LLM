#!/bin/bash
# Ответы вариантов на dev и точность каждого, по два процесса на GPU
PY=${PYTHON:-python}
mkdir -p runs
printf '%s\n' "$@" | xargs -P 2 -I{} sh -c "$PY predict.py --adapter adapters/{} --input data/dev.jsonl --output runs/dev_{}.jsonl --batch-size 8 > runs/eval_{}.log 2>&1"
for v in "$@"; do echo "== $v"; python3 score.py --pred runs/dev_$v.jsonl --ref data/dev.jsonl; done
