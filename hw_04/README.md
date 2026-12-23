# ДЗ 4. DPO и GRPO на Qwen3.5-0.8B

- ФИО: Евтушенко И. А.
- Группа: Б05-320
- Адаптеры: [релиз hw04-adapters](https://github.com/IvanEvtushenko/MIPT_2026_LLM/releases/tag/hw04-adapters), файлы `hw04_dpo.zip` и `hw04_grpo.zip`

Сравнение методов, абляция и разбор ошибок в [report.md](report.md).

## Запуск

Python 3.12, GPU от 8 ГБ. В Colab `torch` уже стоит.

```bash
git clone https://github.com/IvanEvtushenko/MIPT_2026_LLM.git && cd MIPT_2026_LLM/hw_04
pip install -r requirements.txt
git clone --depth 1 -b mipt_26f https://github.com/Dustin-RS/LLM_MIPT.git /tmp/llm_mipt
cp -r /tmp/llm_mipt/homeworks/hw04_dpo_grpo/data .
```

### Ответы

```bash
mkdir -p adapters
for m in dpo grpo; do
  wget https://github.com/IvanEvtushenko/MIPT_2026_LLM/releases/download/hw04-adapters/hw04_$m.zip
  unzip hw04_$m.zip -d adapters/$m
  python predict.py --adapter adapters/$m --input data/test_inputs.jsonl --output test_answers_$m.jsonl
done
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
```

При первом запуске с Hugging Face скачиваются модель и ядра `fla`, ядра компилируются около двух минут.

### Обучение

```bash
python collect_pairs.py          # 500 задач по 4 решения базовой модели -> dpo_pairs.jsonl
python train_dpo.py --name dpo   # adapters/dpo
python train_grpo.py --name grpo # adapters/grpo и reward_curve.png
./run_all.sh                     # все прогоны отчёта, включая абляцию и неудачные
```

Метрика и сравнение с базовой моделью:

```bash
python predict.py --adapter adapters/grpo --input data/dev.jsonl --output runs/dev_grpo.jsonl
python score.py --pred runs/dev_grpo.jsonl --ref data/dev.jsonl --base runs/dev_base.jsonl
```

## Файлы

| Файл | Что внутри |
| --- | --- |
| `common.py` | промпт, выбор задач, загрузка модели, генерация |
| `collect_pairs.py` | решения базовой модели и пары «верное, неверное» |
| `train_dpo.py`, `train_grpo.py` | обучение через `DPOTrainer` и `GRPOTrainer` |
| `predict.py` | ответы модели в формате задания |
| `run_all.sh`, `make_experiments.py` | все прогоны отчёта и сборка `experiments.csv` |
| `check_hacking.py` | проверка на взлом награды |
| `score.py` | метрика из материалов курса, без изменений |
| `dpo_pairs.jsonl` | собранные пары |
| `reward_curve.png`, `reward_curve_loose.png` | награда по шагам: итоговый GRPO и прогон со взломом |
| `test_answers_*.jsonl` | ответы трёх моделей на тест |
