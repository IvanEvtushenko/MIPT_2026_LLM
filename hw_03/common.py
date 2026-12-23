"""Общее для обучения и ответов: данные, промпт, загрузка модели, генерация, разбор ответа."""
import json
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"

SYSTEM = (
    "You are a function calling assistant. You get a list of available tools and a user request. "
    "Reply with a JSON list of the calls that fulfil the request and nothing else:\n"
    '[{"name": "tool_name", "arguments": {"param": "value"}}]\n'
    "Use only the listed tools and follow the parameter types. "
    "One request may need several calls. If none of the tools fits the request, reply with []."
)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dump_jsonl(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def user_text(row):
    return "Tools:\n" + json.dumps(row["tools"], ensure_ascii=False) + "\n\nRequest: " + row["query"]


def target_text(row):
    return json.dumps(row["answers"], ensure_ascii=False)


def build_prompt(tok, row, shots=()):
    """Промпт строкой; shots добавляются как предыдущие реплики диалога."""
    messages = [{"role": "system", "content": SYSTEM}]
    for s in shots:
        messages += [{"role": "user", "content": user_text(s)},
                     {"role": "assistant", "content": target_text(s)}]
    messages.append({"role": "user", "content": user_text(row)})
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def load_tokenizer():
    return AutoTokenizer.from_pretrained(BASE_MODEL, revision=REVISION)


def load_model(dtype=torch.float32, **kwargs):
    return AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=REVISION, dtype=dtype,
                                                device_map={"": 0}, **kwargs)


def parse_calls(text):
    """Ответ модели -> список вызовов или None, если JSON не разобрался."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    starts = [i for i in (text.find("["), text.find("{")) if i >= 0]
    if not starts:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[min(starts):])
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict):
        obj = [obj]
    calls = []
    for c in obj:
        if not isinstance(c, dict) or not isinstance(c.get("name"), str):
            return None
        args = c.get("arguments", {})
        if not isinstance(args, dict):
            return None
        calls.append({"name": c["name"], "arguments": args})
    return calls


@torch.inference_mode()
def generate(model, tok, prompts, batch_size=16, max_new_tokens=512):
    """Жадная генерация. Промпты отсортированы по длине, чтобы в пачке было меньше паддинга."""
    tok.padding_side = "left"
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    for k in range(0, len(order), batch_size):
        idx = order[k:k + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, do_sample=False, temperature=None, top_p=None, top_k=None,
                             max_new_tokens=max_new_tokens, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        for i, t in zip(idx, tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            out[i] = t
        print(f"{min(k + batch_size, len(order))}/{len(order)}", flush=True)
    return out
