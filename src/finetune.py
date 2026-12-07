"""Experiment 2: fine-tune a small transformer (default: DistilRoBERTa).

    # Reddit comments -> test on both datasets
    python -m src.finetune --train goemotions
    # Conversations, utterance only
    python -m src.finetune --train dailydialog
    # Conversations with the previous 2 turns as context
    python -m src.finetune --train dailydialog --context-turns 2

Runs on a laptop CPU in a few hours with --max-train 8000, or ~20 min on a
free Colab/Kaggle GPU with the full data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments,
                          set_seed)

from .data import load
from .labels import ID2LABEL, LABEL2ID, LABELS
from .metrics import evaluate


def to_hf(df, tokenizer, max_len: int) -> Dataset:
    has_ctx = "context" in df and df["context"].str.len().gt(0).any()

    def tok(batch):
        if has_ctx:
            # Context as the first segment, target utterance as the second.
            # longest_first trims whichever segment is longer, so very long
            # utterances or contexts never cause a truncation error.
            return tokenizer(batch["context"], batch["text"], truncation="longest_first",
                             max_length=max_len)
        return tokenizer(batch["text"], truncation=True, max_length=max_len)

    cols = ["text", "label_id"] + (["context"] if has_ctx else [])
    ds = Dataset.from_pandas(df[cols].rename(columns={"label_id": "labels"}), preserve_index=False)
    return ds.map(tok, batched=True, remove_columns=[c for c in cols if c != "label_id"])


def class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels, minlength=len(LABELS)).astype(float)
    w = counts.sum() / (len(LABELS) * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float)


class WeightedTrainer(Trainer):
    """Cross-entropy with class weights, because both datasets are imbalanced."""

    def __init__(self, *a, weights: torch.Tensor | None = None, **kw):
        super().__init__(*a, **kw)
        self.weights = weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        w = self.weights.to(outputs.logits.device) if self.weights is not None else None
        loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=w)
        return (loss, outputs) if return_outputs else loss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", choices=["goemotions", "dailydialog"], default="goemotions")
    ap.add_argument("--model", default="distilroberta-base")
    ap.add_argument("--context-turns", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--max-train", type=int, default=None, help="Subsample training data (for CPU runs)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)

    ctx = args.context_turns if args.train == "dailydialog" else 0
    run = f"{args.model.split('/')[-1]}_train-{args.train}" + (f"_ctx{ctx}" if ctx else "")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)

    train_df = load(args.train, "train", ctx)
    if args.max_train and len(train_df) > args.max_train:
        train_df = train_df.sample(args.max_train, random_state=args.seed)
    dev_df = load(args.train, "validation", ctx)

    out_dir = Path("models") / run
    # 10% linear warm-up, as a step count (works on transformers v4 and v5;
    # v5 removed the warmup_ratio argument).
    steps_per_epoch = -(-len(train_df) // args.batch_size)
    warmup_steps = int(0.1 * steps_per_epoch * args.epochs)
    trainer = WeightedTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out_dir),
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=64,
            warmup_steps=warmup_steps,
            weight_decay=0.01,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            save_total_limit=1,
            seed=args.seed,
            report_to="none",
            fp16=torch.cuda.is_available(),
        ),
        train_dataset=to_hf(train_df, tokenizer, args.max_len),
        eval_dataset=to_hf(dev_df, tokenizer, args.max_len),
        data_collator=DataCollatorWithPadding(tokenizer),
        weights=class_weights(train_df["label_id"].values),
    )
    trainer.train()
    trainer.save_model(str(out_dir / "best"))
    tokenizer.save_pretrained(str(out_dir / "best"))

    for test_name in ["goemotions", "dailydialog"]:
        # Context only exists for DailyDialog, and only if the model was trained with it.
        test_df = load(test_name, "test", ctx if test_name == "dailydialog" else 0)
        preds = trainer.predict(to_hf(test_df, tokenizer, args.max_len))
        y_pred = preds.predictions.argmax(-1)
        evaluate(test_df["label_id"].values, y_pred, f"{run}_test-{test_name}",
                 extra={"model": args.model, "train": args.train, "test": test_name,
                        "context_turns": ctx, "epochs": args.epochs, "lr": args.lr,
                        "seed": args.seed, "max_train": args.max_train})


if __name__ == "__main__":
    main()
