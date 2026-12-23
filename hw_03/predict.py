"""Ответы модели на файл с запросами.

python predict.py --adapter <путь, id на Hub или none> --input data/test_inputs.jsonl --output test_answers.jsonl
"""
import argparse
import time

import torch

from common import build_prompt, dump_jsonl, generate, load_jsonl, load_model, load_tokenizer, parse_calls


def pick_shots(path, n):
    """Первые n коротких примеров train с разным числом вызовов: 1, 2, 3."""
    rows = sorted(load_jsonl(path)[:200], key=lambda r: len(str(r["tools"])))
    return [next(r for r in rows if len(r["answers"]) == k and len(r["tools"]) > 1) for k in range(1, n + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="none", help="путь или id адаптера, none — базовая модель")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    ap.add_argument("--shots", type=int, default=0, help="число примеров в промпте (только для замера базовой модели)")
    ap.add_argument("--train", default="data/train.jsonl", help="откуда брать примеры для --shots")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    tok = load_tokenizer()
    model = load_model(getattr(torch, args.dtype))
    if args.adapter != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    rows = load_jsonl(args.input)
    if args.limit:
        rows = rows[:args.limit]
    shots = pick_shots(args.train, args.shots) if args.shots else ()
    start = time.time()
    texts = generate(model, tok, [build_prompt(tok, r, shots) for r in rows], args.batch_size)
    dump_jsonl([{"id": r["id"], "calls": parse_calls(t)} for r, t in zip(rows, texts)], args.output)
    print(f"{len(rows)} ответов за {(time.time() - start) / 60:.1f} мин, "
          f"пик памяти {torch.cuda.max_memory_allocated() / 2**30:.1f} ГБ")


if __name__ == "__main__":
    main()
