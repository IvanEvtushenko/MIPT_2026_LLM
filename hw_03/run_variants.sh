#!/bin/bash
# Варианты адаптера в равных условиях: одни и те же 1500 примеров train, одна эпоха, по одному на GPU
set -e
mkdir -p runs
PY=${PYTHON:-python}
$PY train.py --name r16_all --limit 1500
$PY train.py --name r8_all --rank 8 --limit 1500
$PY train.py --name r16_attention --targets attention --limit 1500
$PY train.py --name r16_qlora --method qlora --limit 1500
$PY train.py --name r16_no_aug --no-tool-share 0 --limit 1500
