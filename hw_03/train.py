"""Обучение адаптера LoRA / QLoRA / DoRA на train.jsonl.

Итоговый адаптер: python train.py --name final
Сравнение вариантов: python train.py --name r8_all --rank 8 --limit 1500
"""
import argparse
import json
import os
import random
import time

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig, DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

from common import build_prompt, load_jsonl, load_model, load_tokenizer, target_text

# В 18 слоях из 24 стоит Gated DeltaNet, в 6 обычное внимание: у них разные имена матриц
ATTENTION = ["in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]


def add_no_tool(rows, share, seed):
    """Добавляет примеры без нужного инструмента, чтобы их доля в обучении стала share.

    Из копии примера убираются все инструменты эталона, ответ становится пустым списком.
    Если список опустел, берём 1-4 чужих инструмента из других примеров train.
    """
    rng = random.Random(seed)
    extra = []
    for r in rng.sample(rows, round(len(rows) * share / (1 - share))):
        gold = {a["name"] for a in r["answers"]}
        tools = [t for t in r["tools"] if t["name"] not in gold]
        for _ in range(0 if tools else rng.randint(1, 4)):
            t = rng.choice(rng.choice(rows)["tools"])
            if t["name"] not in gold | {x["name"] for x in tools}:
                tools.append(t)
        extra.append({"id": r["id"] + "_no_tool", "query": r["query"], "tools": tools, "answers": []})
    return rows + extra


def encode(tok, row, max_len):
    """Лосс считается только по ответу, токены промпта закрыты меткой -100."""
    p = tok(build_prompt(tok, row), add_special_tokens=False)["input_ids"]
    a = tok(target_text(row) + tok.eos_token, add_special_tokens=False)["input_ids"]
    if len(p) + len(a) > max_len:
        return None
    return {"input_ids": p + a, "attention_mask": [1] * len(p + a), "labels": [-100] * len(p) + a}


class AnswerTrainer(Trainer):
    """Логиты считаются только на токенах ответа: словарь 248 тыс. токенов, на весь промпт уходили бы гигабайты."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"][:, 1:]
        keep = labels != -100
        base = model.get_base_model()
        with torch.autocast("cuda", dtype=torch.float16):
            hidden = base.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                use_cache=False).last_hidden_state
            logits = base.lm_head(hidden[:, :-1][keep])
        loss = torch.nn.functional.cross_entropy(logits.float(), labels[keep], reduction="sum")
        return loss / (keep.sum() if num_items_in_batch is None else num_items_in_batch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=0, help="по умолчанию 2 * rank")
    ap.add_argument("--targets", choices=["all", "attention"], default="all")
    ap.add_argument("--method", choices=["lora", "qlora", "dora"], default="lora")
    ap.add_argument("--limit", type=int, default=0, help="сколько примеров train взять, 0 — все")
    ap.add_argument("--no-tool-share", type=float, default=0.2)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1, help="шагов накопления градиента")
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)

    tok = load_tokenizer()
    rows = load_jsonl("data/train.jsonl")
    random.Random(args.seed).shuffle(rows)
    if args.limit:
        rows = rows[:args.limit]
    rows = add_no_tool(rows, args.no_tool_share, args.seed)
    data = [e for e in (encode(tok, r, args.max_len) for r in rows) if e]
    print(f"примеров {len(data)}, отброшено длинных {len(rows) - len(data)}")

    if args.method == "qlora":
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.float16)
        model = prepare_model_for_kbit_training(load_model(quantization_config=quant), use_gradient_checkpointing=True)
    else:
        model = load_model()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.alpha or 2 * args.rank, lora_dropout=0.05, use_dora=args.method == "dora",
        target_modules=ATTENTION + (MLP if args.targets == "all" else []), task_type="CAUSAL_LM"))
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    out = f"adapters/{args.name}"
    trainer = AnswerTrainer(
        model=model, train_dataset=data,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
        args=TrainingArguments(
            output_dir=f"runs/{args.name}", per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.accum,
            num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr,
            lr_scheduler_type="cosine", warmup_steps=20, weight_decay=0.0, max_grad_norm=1.0,
            fp16=True, bf16=False, gradient_checkpointing=True, train_sampling_strategy="group_by_length",
            logging_steps=10, save_strategy="no", report_to="none", seed=args.seed))
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    result = trainer.train()
    info = {"name": args.name, "trainable_params": params, "train_minutes": round((time.time() - start) / 60, 1),
            "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "examples": len(data),
            "steps": result.global_step, "train_loss": round(result.training_loss, 4), "args": vars(args)}
    model.save_pretrained(out)
    os.makedirs("runs", exist_ok=True)
    with open(f"runs/{args.name}.json", "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
