#!/bin/bash
# Все прогоны отчёта по порядку. Пары для DPO должны быть уже собраны (collect_pairs.py)
set -e
mkdir -p runs
PY=${PYTHON:-python}
dev() { $PY predict.py --adapter "$1" --input data/dev.jsonl --output "runs/dev_$2.jsonl" | tail -n 1 | tee "runs/dev_$2.txt"; }
dev none base

# итоговые адаптеры
$PY train_dpo.py --name dpo && dev adapters/dpo dpo
$PY train_grpo.py --name grpo && dev adapters/grpo grpo

# DPO на коротких парах без повтора недописанных: обычный и с сильным SFT
$PY train_dpo.py --name dpo_short --unfinished-copies 0 --max-steps -1 && dev adapters/dpo_short dpo_short
$PY train_dpo.py --name dpo_sft2 --unfinished-copies 0 --max-steps -1 --sft-weight 2 --epochs 3 && dev adapters/dpo_sft2 dpo_sft2

# попытки поднять долю дописанных ответов: больший вес недописанных пар, только короткие решения
$PY train_dpo.py --name dpo_u4 --unfinished-copies 4 && dev adapters/dpo_u4 dpo_u4
$PY train_dpo.py --name dpo_c380 --max-chosen-chars 380 && dev adapters/dpo_c380 dpo_c380

# DPO на всех парах
$PY train_dpo.py --name dpo_all_pairs --pairs all --unfinished-copies 0 --max-steps -1 --epochs 1 && dev adapters/dpo_all_pairs dpo_all_pairs

# абляция: чистый DPO без SFT-слагаемого, β = 0.1 и 0.3
$PY train_dpo.py --name dpo_beta01 --beta 0.1 --sft-weight 0 --pairs all --unfinished-copies 0 --max-steps -1 --epochs 1 && dev adapters/dpo_beta01 dpo_beta01
$PY train_dpo.py --name dpo_beta03 --beta 0.3 --sft-weight 0 --pairs all --unfinished-copies 0 --max-steps -1 --epochs 1 && dev adapters/dpo_beta03 dpo_beta03

# GRPO с добавкой за формат 0.2 вместо 0.5
$PY train_grpo.py --name grpo_bonus02 --format-bonus 0.2 --plot "" && dev adapters/grpo_bonus02 grpo_bonus02

# GRPO без KL-штрафа и с постоянным шагом обучения
$PY train_grpo.py --name grpo_const --format-bonus 0.2 --beta 0 --schedule constant_with_warmup --plot "" && dev adapters/grpo_const grpo_const

# первые, неудачные прогоны: переобучение DPO и взлом награды за формат в GRPO
$PY train_dpo.py --name dpo_overfit --beta 0.1 --sft-weight 0 --pairs all --unfinished-copies 0 --max-steps -1 --lr 5e-5 --epochs 2 && dev adapters/dpo_overfit dpo_overfit
$PY train_grpo.py --name grpo_loose --format-bonus 0.2 --beta 0 --schedule constant_with_warmup --lr 1e-4 --accum 1 --format-reward loose --scale-rewards group --plot reward_curve_loose.png
dev adapters/grpo_loose grpo_loose

$PY make_experiments.py
$PY check_hacking.py
