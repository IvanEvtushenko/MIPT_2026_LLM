"""DPO на собранных парах: python train_dpo.py --name dpo"""
import argparse
import json
import os
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

from common import load_jsonl, load_model, load_tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="dpo")
    ap.add_argument("--beta", type=float, default=0.3)
    ap.add_argument("--sft-weight", type=float, default=1.0, help="вес SFT-лосса на верном решении, 0 — чистый DPO")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--pairs", choices=["short", "all"], default="short",
                    help="short — только пары, где верное решение не длиннее неверного")
    ap.add_argument("--unfinished-copies", type=int, default=2,
                    help="сколько раз добавить пары, где неверное решение не дошло до «####»")
    ap.add_argument("--max-chosen-chars", type=int, default=0,
                    help="отбросить пары, где верное решение длиннее, 0 — без отбора")
    ap.add_argument("--max-steps", type=int, default=214)
    args = ap.parse_args()

    pairs = [{k: p[k] for k in ("prompt", "chosen", "rejected")} for p in load_jsonl("dpo_pairs.jsonl")]
    if args.pairs == "short":
        pairs = [p for p in pairs if len(p["chosen"]) <= len(p["rejected"])]
    if args.max_chosen_chars:
        pairs = [p for p in pairs if len(p["chosen"]) <= args.max_chosen_chars]
    pairs += [p for p in pairs if "####" not in p["rejected"]] * args.unfinished_copies
    pairs = Dataset.from_list(pairs)
    trainer = DPOTrainer(
        model=load_model(), processing_class=load_tokenizer(), train_dataset=pairs,
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM"),
        args=DPOConfig(
            output_dir=f"runs/{args.name}", beta=args.beta,
            loss_type=["sigmoid", "sft"] if args.sft_weight else ["sigmoid"],
            loss_weights=[1.0, args.sft_weight] if args.sft_weight else [1.0], learning_rate=args.lr, num_train_epochs=args.epochs,
            max_steps=args.max_steps, per_device_train_batch_size=4, lr_scheduler_type="cosine", warmup_steps=10,
            max_length=1024, fp16=True, bf16=False, logging_steps=5, save_strategy="no", report_to="none", seed=42))
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    trainer.save_model(f"adapters/{args.name}")
    info = {"name": args.name, "pairs": len(pairs), "steps": trainer.state.global_step,
            "train_minutes": round((time.time() - start) / 60, 1),
            "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "args": vars(args), "log": trainer.state.log_history}
    os.makedirs("runs", exist_ok=True)
    with open(f"runs/{args.name}.json", "w") as f:
        json.dump(info, f, indent=1)
    print({k: v for k, v in info.items() if k != "log"})


if __name__ == "__main__":
    main()
