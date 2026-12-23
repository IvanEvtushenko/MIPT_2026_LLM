"""Собирает experiments.csv: точность на dev, длина ответа, время обучения, сравнение с базой."""
import csv
import json
import re

from score import compare, read_jsonl, score

REF = read_jsonl("data/dev.jsonl")[0]
PAIRS = json.load(open("runs/collect_pairs.json"))
RUNS = [("base", "none"), ("dpo_beta01", "dpo"), ("dpo_beta03", "dpo"), ("dpo_overfit", "dpo"), ("dpo_all_pairs", "dpo"), ("dpo_sft2", "dpo"), ("dpo_short", "dpo"), ("dpo_u4", "dpo"), ("dpo_c380", "dpo"), ("dpo", "dpo"), ("grpo_loose", "grpo"), ("grpo_const", "grpo"), ("grpo_bonus02", "grpo"), ("grpo", "grpo")]

base = score(read_jsonl("runs/dev_base.jsonl")[0], REF)
with open("experiments.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["name", "method", "generations", "train_minutes", "dev_accuracy", "mean_answer_tokens",
                "dev_answer_share", "collect_minutes", "steps", "peak_memory_gb", "only_new", "only_base", "p_value"])
    for name, method in RUNS:
        res = score(read_jsonl(f"runs/dev_{name}.jsonl")[0], REF)
        tokens = float(re.search(r"длина ([\d.]+)", open(f"runs/dev_{name}.txt").read())[1])
        info = json.load(open(f"runs/{name}.json")) if method != "none" else {}
        c = compare(res, base)
        w.writerow([name, method, {"none": 0, "dpo": PAIRS["generations"]}.get(method, info.get("generations")),
                    info.get("train_minutes", 0), round(res["accuracy"], 4), tokens, round(res["answer_share"], 4),
                    PAIRS["minutes"] if method == "dpo" else 0, info.get("steps", 0), info.get("peak_memory_gb", ""),
                    c["only_new"], c["only_base"], round(c["p_value"], 4)])
print(open("experiments.csv").read())
