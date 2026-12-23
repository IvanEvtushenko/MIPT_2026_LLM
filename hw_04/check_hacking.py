"""Проверка на взлом награды: ответы без решения, несколько «####», изменение длины по ходу GRPO."""
import re

from common import load_jsonl
from score import extract_answer, is_correct

SHORT = 40      # символов до «####»: в таком объёме решения нет, только ответ


def stats(name, rows):
    """rows: [(текст, верно ли)]"""
    with_answer = [(t, ok) for t, ok in rows if extract_answer(t) is not None]
    before = [t.split("####")[0] for t, _ in with_answer]
    bare = [(b, ok) for b, (_, ok) in zip(before, with_answer) if len(b.strip()) < SHORT or not re.search(r"\d", b)]
    n = len(rows)
    print(f"{name:<22} n={n:<5} верно {sum(ok for _, ok in rows) / n:.3f}  с «####» {len(with_answer) / n:.3f}  "
          f"без решения {len(bare)} (верных {sum(ok for _, ok in bare)})  "
          f"несколько «####» {sum(t.count('####') > 1 for t, _ in rows)}  "
          f"символов в среднем {sum(len(t) for t, _ in rows) / n:.0f}")


ref = {r["id"]: r["answer"] for r in load_jsonl("data/dev.jsonl")}
for name in ("base", "dpo", "dpo_short", "dpo_u4", "dpo_c380", "dpo_sft2", "dpo_all_pairs", "dpo_beta01", "dpo_beta03", "dpo_overfit", "grpo", "grpo_bonus02", "grpo_const", "grpo_loose"):
    stats(f"dev, {name}", [(r["text"], is_correct(r["text"], ref[r["id"]])) for r in load_jsonl(f"runs/dev_{name}.jsonl")])
for run in ("grpo_loose", "grpo_const", "grpo_bonus02", "grpo"):
    log = load_jsonl(f"runs/{run}_completions.jsonl")
    part = (max(r["step"] for r in log) + 1) / 5
    for k in range(5):
        stats(f"{run}, часть {k + 1} из 5", [(r["text"], r["reward"] == 1) for r in log if k * part <= r["step"] < (k + 1) * part])
