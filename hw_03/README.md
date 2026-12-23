# ДЗ 3. LoRA: Qwen3.5-0.8B вызывает инструменты

- ФИО: Евтушенко И. А.
- Группа: Б05-320
- Адаптер: [релиз hw03-adapter](https://github.com/IvanEvtushenko/MIPT_2026_LLM/releases/tag/hw03-adapter), файл `hw03_adapter.zip`

Эксперименты, выводы и разбор ошибок в [report.md](report.md).

## Запуск

Python 3.12, GPU от 8 ГБ. В Colab `torch` уже стоит.

```bash
git clone https://github.com/IvanEvtushenko/MIPT_2026_LLM.git && cd MIPT_2026_LLM/hw_03
pip install -r requirements.txt
```

Файлы данных курса (`train.jsonl`, `dev.jsonl`, `test_inputs.jsonl`) положить в `data/`:

```bash
git clone --depth 1 -b mipt_26f https://github.com/Dustin-RS/LLM_MIPT.git /tmp/llm_mipt
cp -r /tmp/llm_mipt/homeworks/hw03_lora_tools/data .
```

### Ответы

```bash
wget https://github.com/IvanEvtushenko/MIPT_2026_LLM/releases/download/hw03-adapter/hw03_adapter.zip
mkdir -p adapters && unzip hw03_adapter.zip -d adapters/final

python predict.py --adapter adapters/final --input data/test_inputs.jsonl --output test_answers.jsonl
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
```

При первом запуске с Hugging Face скачиваются модель и ядра `fla`, ядра компилируются около двух минут.

### Обучение

```bash
python train.py --name final   # итоговый адаптер, сохраняется в adapters/final
./run_variants.sh                             # пять вариантов для сравнения, по 1500 примеров
./eval_variants.sh r8_all r16_all r16_attention r16_qlora r16_no_aug
python make_experiments.py                    # собирает experiments.csv
```

Замеры базовой модели и метрика:

```bash
python predict.py --input data/dev.jsonl --output runs/dev_base.jsonl
python predict.py --input data/dev.jsonl --output runs/dev_base_3shot.jsonl --shots 3
python score.py --pred runs/dev_base.jsonl --ref data/dev.jsonl
```

## Файлы

| Файл | Что внутри |
| --- | --- |
| `common.py` | промпт, загрузка модели, жадная генерация, разбор ответа |
| `train.py` | обучение LoRA, QLoRA и DoRA, сборка примеров без инструмента |
| `predict.py` | ответы модели в формате задания |
| `run_variants.sh`, `eval_variants.sh`, `make_experiments.py` | сравнение вариантов |
| `score.py` | метрика из материалов курса, без изменений |
| `test_answers_base.jsonl`, `test_answers.jsonl` | ответы базовой модели и итогового адаптера |
