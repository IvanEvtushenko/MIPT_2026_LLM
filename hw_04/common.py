"""Общее для всех шагов: данные, промпт, загрузка модели, генерация."""
import json
import os
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.8          # одна и та же для сбора пар DPO и для генераций в GRPO
PROMPT = ('Solve the problem step by step. Keep the solution short. '
          'Finish with the line "#### <number>".\n\n{question}')


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dump_jsonl(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def train_tasks(n, seed=42):
    """Одни и те же n задач train для DPO и GRPO."""
    return random.Random(seed).sample(load_jsonl("data/train.jsonl"), n)


def build_prompt(tok, question):
    return tok.apply_chat_template([{"role": "user", "content": PROMPT.format(question=question)}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


def load_tokenizer():
    return AutoTokenizer.from_pretrained(BASE_MODEL, revision=REVISION)


def load_model():
    return AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=REVISION, dtype=torch.float32, device_map={"": 0})


@torch.inference_mode()
def generate(model, tok, prompts, batch_size, sample=False):
    """Возвращает [(текст, число токенов)]. Жадно или сэмплированием с TEMPERATURE."""
    tok.padding_side = "left"
    mode = dict(do_sample=True, temperature=TEMPERATURE, top_p=1.0, top_k=0) if sample else \
        dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    for k in range(0, len(order), batch_size):
        idx = order[k:k + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, **mode, max_new_tokens=MAX_NEW_TOKENS, eos_token_id=tok.eos_token_id,
                             pad_token_id=tok.pad_token_id)[:, enc["input_ids"].shape[1]:]
        lengths = (gen != tok.pad_token_id).sum(1).tolist()
        for i, text, n in zip(idx, tok.batch_decode(gen, skip_special_tokens=True), lengths):
            out[i] = (text, n)
        print(f"{min(k + batch_size, len(order))}/{len(order)}", flush=True)
    return out
