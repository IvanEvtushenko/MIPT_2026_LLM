"""GRPO с проверяемой наградой: python train_grpo.py --name grpo --tasks 500 --num-generations 4"""
import argparse
import json
import os
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from common import MAX_NEW_TOKENS, TEMPERATURE, build_prompt, load_model, load_tokenizer, train_tasks
from score import extract_answer, is_correct


def correct_reward(completions, answer, **kwargs):
    """Награда из условия: 1, если число после «####» совпало с эталоном."""
    return [float(is_correct(c, a)) for c, a in zip(completions, answer)]


def loose_format(text):
    """Есть «####» и число в любом месте. Эту проверку модель взломала, см. отчёт."""
    return extract_answer(text) is not None


def strict_format(text):
    """«####» ровно одно, и строка «#### число» стоит в самом конце: решение дописано, мусора после ответа нет."""
    return text.count("####") == 1 and re.search(r"\n####\s*-?\$?\d[\d,]*(\.\d+)?\s*$", text) is not None


FORMATS = {"loose": (loose_format, "есть «####» и число"), "strict": (strict_format, "решение закончено строкой «#### число»")}


def plot(history, path, format_label, bonus, window=20):
    steps = [h["step"] for h in history if "rewards/correct_reward/mean" in h]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key, label, color, scale in [("rewards/correct_reward/mean", "верный ответ", "#2a78d6", 1),
                                     ("rewards/format_reward/mean", format_label, "#eb6834", 1 / bonus)]:
        y = [h[key] * scale for h in history if key in h]
        smooth = [sum(y[max(0, i - window + 1):i + 1]) / len(y[max(0, i - window + 1):i + 1]) for i in range(len(y))]
        ax.plot(steps, y, color=color, alpha=0.2, lw=0.8)
        ax.plot(steps, smooth, color=color, lw=2, label=label)
    ax.set(xlabel="шаг обучения", ylabel="доля решений на шаге", ylim=(0, 1.02), title=f"GRPO: награда по шагам обучения, жирная линия — среднее за {window} шагов")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="grpo")
    ap.add_argument("--tasks", type=int, default=500)
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--schedule", choices=["linear", "constant_with_warmup"], default="linear")
    ap.add_argument("--beta", type=float, default=0.05, help="вес KL-штрафа к базовой модели")
    ap.add_argument("--accum", type=int, default=2, help="пачек по 8 решений на один шаг оптимизатора")
    ap.add_argument("--format-reward", choices=list(FORMATS), default="strict")
    ap.add_argument("--format-bonus", type=float, default=0.5)
    ap.add_argument("--scale-rewards", choices=["group", "none"], default="none", help="нормировка награды на std группы")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--plot", default="reward_curve.png")
    args = ap.parse_args()

    tok = load_tokenizer()
    data = Dataset.from_list([{"prompt": build_prompt(tok, t["question"]), "answer": t["answer"], "id": t["id"]}
                              for t in train_tasks(args.tasks)])
    os.makedirs("runs", exist_ok=True)
    log = open(f"runs/{args.name}_completions.jsonl", "w", encoding="utf-8")

    def logged_correct(completions, answer, id, trainer_state, **kwargs):
        rewards = correct_reward(completions, answer)
        for c, i, r in zip(completions, id, rewards):
            log.write(json.dumps({"step": trainer_state.global_step, "id": i, "reward": r, "text": c}, ensure_ascii=False) + "\n")
        log.flush()
        return rewards
    logged_correct.__name__ = "correct_reward"
    check_format, format_label = FORMATS[args.format_reward]

    def format_reward(completions, **kwargs):
        """Добавка за формат, верный ответ стоит дороже."""
        return [args.format_bonus * check_format(c) for c in completions]

    trainer = GRPOTrainer(
        model=load_model(), processing_class=tok, train_dataset=data, reward_funcs=[logged_correct, format_reward],
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM"),
        args=GRPOConfig(
            output_dir=f"runs/{args.name}", learning_rate=args.lr, num_train_epochs=1, max_steps=args.max_steps,
            per_device_train_batch_size=8, gradient_accumulation_steps=args.accum,
            scale_rewards=args.scale_rewards, num_generations=args.num_generations, max_completion_length=MAX_NEW_TOKENS,
            temperature=TEMPERATURE, beta=args.beta, lr_scheduler_type=args.schedule, warmup_steps=10, max_grad_norm=0.5,
            fp16=True, bf16=False, logging_steps=1, save_strategy="steps", save_steps=25, save_only_model=True, report_to="none", seed=42))
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    minutes = (time.time() - start) / 60
    trainer.save_model(f"adapters/{args.name}")
    log.close()
    history = trainer.state.log_history
    with open(f"runs/{args.name}_completions.jsonl", encoding="utf-8") as f:
        generations = sum(1 for _ in f)
    info = {"name": args.name, "generations": generations, "steps": trainer.state.global_step,
            "train_minutes": round(minutes, 1), "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "args": vars(args), "log": history}
    with open(f"runs/{args.name}.json", "w") as f:
        json.dump(info, f, indent=1)
    if args.plot:
        plot(history, args.plot, format_label, args.format_bonus)
    print({k: v for k, v in info.items() if k != "log"})


if __name__ == "__main__":
    main()
