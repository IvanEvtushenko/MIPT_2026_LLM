"""Ответы модели на задачи, жадная генерация.

python predict.py --adapter <путь, id на Hub или none> --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
"""
import argparse
import time

import torch

from common import build_prompt, dump_jsonl, generate, load_jsonl, load_model, load_tokenizer
from score import extract_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="none", help="путь или id адаптера, none — базовая модель")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    tok, model = load_tokenizer(), load_model()
    if args.adapter != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    rows = load_jsonl(args.input)
    rows = rows[:args.limit] if args.limit else rows
    start = time.time()
    answers = generate(model, tok, [build_prompt(tok, r["question"]) for r in rows], args.batch_size)
    dump_jsonl([{"id": r["id"], "text": t, "answer": extract_answer(t)} for r, (t, _) in zip(rows, answers)], args.output)
    print(f"{len(rows)} ответов за {(time.time() - start) / 60:.1f} мин, средняя длина "
          f"{sum(n for _, n in answers) / len(answers):.1f} токенов, пик памяти "
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} ГБ")


if __name__ == "__main__":
    main()
