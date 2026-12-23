"""Пары для DPO: базовая модель решает задачи train по k раз, ответы проверяются, верные ставятся против неверных."""
import argparse
import itertools
import json
import os
import random
import time

from transformers import set_seed

from common import build_prompt, dump_jsonl, generate, load_model, load_tokenizer, train_tasks
from score import is_correct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=500)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-pairs", type=int, default=3, help="не больше стольких пар с одной задачи")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--output", default="dpo_pairs.jsonl")
    args = ap.parse_args()
    set_seed(42)

    tok, tasks = load_tokenizer(), train_tasks(args.tasks)
    prompts = [build_prompt(tok, t["question"]) for t in tasks]
    start = time.time()
    texts = generate(load_model().eval(), tok, [p for p in prompts for _ in range(args.k)], args.batch_size, sample=True)
    minutes = (time.time() - start) / 60

    pairs, solved = [], []
    rng = random.Random(42)
    for i, (task, prompt) in enumerate(zip(tasks, prompts)):
        # одинаковые решения одной задачи считаем один раз
        group = list(dict.fromkeys(t for t, _ in texts[i * args.k:(i + 1) * args.k]))
        good = [t for t in group if is_correct(t, task["answer"])]
        bad = [t for t in group if not is_correct(t, task["answer"])]
        solved.append(sum(is_correct(t, task["answer"]) for t, _ in texts[i * args.k:(i + 1) * args.k]))
        combos = list(itertools.product(good, bad))
        for g, b in rng.sample(combos, min(args.max_pairs, len(combos))):
            pairs.append({"id": task["id"], "prompt": prompt, "chosen": g, "rejected": b})
    dump_jsonl(pairs, args.output)
    info = {"generations": len(texts), "minutes": round(minutes, 1), "pairs": len(pairs),
            "tasks_with_pairs": len({p["id"] for p in pairs}), "all_correct": solved.count(args.k),
            "all_wrong": solved.count(0), "sample_accuracy": round(sum(solved) / len(texts), 4)}
    os.makedirs("runs", exist_ok=True)
    with open("runs/collect_pairs.json", "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
