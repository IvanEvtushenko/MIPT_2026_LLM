"""Собирает experiments.csv из runs/*.json (обучение) и runs/dev_*.jsonl (ответы на dev)."""
import csv
import json
import os

from score import read_jsonl, score

REF = read_jsonl("data/dev.jsonl")[0]
ROWS = [("base_zero_shot", "dev_base"), ("base_3_shot", "dev_base_3shot")] + [
    (n, f"dev_{n}") for n in ("r8_all", "r16_all", "r16_attention", "r16_qlora", "r16_no_aug", "final_1ep", "final")]

with open("experiments.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["name", "trainable_params", "train_minutes", "peak_memory_gb", "dev_accuracy",
                "dev_name_accuracy", "dev_with_tool", "dev_no_tool", "train_examples", "steps"])
    for name, pred in ROWS:
        if not os.path.exists(f"runs/{pred}.jsonl"):
            continue
        r = score(read_jsonl(f"runs/{pred}.jsonl")[0], REF)
        info = json.load(open(f"runs/{name}.json")) if os.path.exists(f"runs/{name}.json") else {}
        w.writerow([name, info.get("trainable_params", 0), info.get("train_minutes", 0), info.get("peak_memory_gb", ""),
                    round(r["accuracy"], 4), round(r["name_accuracy"], 4), round(r["by_group"]["с инструментом"][0], 4),
                    round(r["by_group"]["без инструмента"][0], 4), info.get("examples", 0), info.get("steps", 0)])
print(open("experiments.csv").read())
