"""Experiment 3: zero-shot emotion classification with a small open LLM.

No training: the model is prompted with the label set and asked to pick one.
Runs locally, no API key needed.

    python -m src.llm_zero_shot --dataset dailydialog --n 1000
    python -m src.llm_zero_shot --dataset dailydialog --n 1000 --context-turns 2
"""
from __future__ import annotations

import argparse

import torch
from transformers import pipeline

from .data import load
from .labels import LABEL2ID, LABELS
from .metrics import evaluate

PROMPT = """Classify the emotion expressed by the speaker in the target utterance.
Answer with exactly one word from this list: {labels}.
{context}Target utterance: "{text}"
Emotion:"""


def parse(answer: str) -> int:
    answer = answer.strip().lower()
    for label in LABELS:
        if answer.startswith(label):
            return LABEL2ID[label]
    for label in LABELS:  # fall back to the first label mentioned anywhere
        if label in answer:
            return LABEL2ID[label]
    return LABEL2ID["neutral"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["goemotions", "dailydialog"], default="dailydialog")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n", type=int, default=1000, help="Stratified sample size from the test set")
    ap.add_argument("--context-turns", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ctx = args.context_turns if args.dataset == "dailydialog" else 0
    test = load(args.dataset, "test", ctx)
    if args.n and len(test) > args.n:
        frac = args.n / len(test)
        test = test.groupby("label", group_keys=False).apply(
            lambda g: g.sample(max(1, round(len(g) * frac)), random_state=args.seed))

    gen = pipeline("text-generation", model=args.model,
                   device_map="auto", torch_dtype=torch.bfloat16 if torch.cuda.is_available() else None)
    preds = []
    for _, row in test.iterrows():
        context = f"Previous turns: {row['context']}\n" if ctx and row.get("context") else ""
        msg = [{"role": "user", "content": PROMPT.format(
            labels=", ".join(LABELS), context=context, text=row["text"])}]
        out = gen(msg, max_new_tokens=5, do_sample=False)[0]["generated_text"][-1]["content"]
        preds.append(parse(out))

    run = f"zeroshot_{args.model.split('/')[-1]}_test-{args.dataset}" + (f"_ctx{ctx}" if ctx else "")
    evaluate(test["label_id"].values, preds, run,
             extra={"model": args.model, "train": "none (zero-shot)", "test": args.dataset,
                    "context_turns": ctx, "n_sampled": len(test), "seed": args.seed})


if __name__ == "__main__":
    main()
