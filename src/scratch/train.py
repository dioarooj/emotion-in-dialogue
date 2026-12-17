"""Train the from-scratch models and evaluate in-domain and cross-domain.

    python -m src.scratch.train --model bilstm --train dailydialog --seeds 0 1 2
    python -m src.scratch.train --model hier --train dailydialog --context-turns 2

Every run trains on the training split, picks the epoch with the best
validation macro-F1, and reports test results. With several seeds, the
per-seed results and their mean and standard deviation are written to
results/scratch/<run>.json; the confusion matrix of the first seed goes to
results/figures/ like the other experiments.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from ..data import load
from ..labels import LABELS
from ..metrics import evaluate
from .models import MODELS
from .vocab import Vocab

OUT = Path("results/scratch")
MAX_LEN = 50


def make_inputs(df, vocab: Vocab, model: str, turns: int) -> torch.Tensor:
    if model != "hier":
        return vocab.batch(df["text"].tolist(), MAX_LEN)
    rows = []
    ctxs = df["context"].tolist() if "context" in df else [""] * len(df)
    for ctx, text in zip(ctxs, df["text"].tolist()):
        prev = [c for c in ctx.split(" </s> ") if c] if ctx else []
        seq = [""] * (turns - 1 - len(prev)) + prev[-(turns - 1):] + [text] if turns > 1 else [text]
        rows.append([vocab.encode(t, MAX_LEN) for t in seq])
    return torch.tensor(rows, dtype=torch.long)


def predict(model, x, batch=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(model(x[i:i + batch]).argmax(-1))
    return torch.cat(out).numpy()


def train_one(args, seed, data):
    torch.manual_seed(seed)
    np.random.seed(seed)
    (xtr, ytr), (xdv, ydv), vocab_size = data["train"], data["dev"], data["vocab_size"]
    kw = {"max_len": MAX_LEN} if args.model == "transformer" else {}
    model = MODELS[args.model](vocab_size, len(LABELS), **kw)
    counts = np.bincount(ytr.numpy(), minlength=len(LABELS))
    # square-root inverse frequency: helps rare emotions without drowning neutral
    weights = torch.tensor((counts.sum() / np.maximum(counts, 1)) ** 0.5, dtype=torch.float)
    weights = weights / weights.mean()
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(xtr) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    best, best_state, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr))
        t0, total = time.time(), 0.0
        for i in range(0, len(xtr), args.batch):
            idx = perm[i:i + args.batch]
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        dev_f1 = f1_score(ydv.numpy(), predict(model, xdv), average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": round(total / len(xtr), 4),
                        "dev_macro_f1": round(float(dev_f1), 4), "seconds": round(time.time() - t0, 1)})
        print(f"  seed {seed} epoch {epoch}: loss {total / len(xtr):.4f}  dev macro-F1 {dev_f1:.4f}", flush=True)
        if dev_f1 > best:
            best, best_state = dev_f1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--train", choices=["goemotions", "dailydialog"], default="dailydialog")
    ap.add_argument("--context-turns", type=int, default=0, help="previous turns (hier model only)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.model == "hier" and args.context_turns < 1:
        ap.error("--model hier needs --context-turns >= 1")
    turns = args.context_turns + 1

    ctx = args.context_turns if args.model == "hier" else 0
    tr = load(args.train, "train", ctx) if args.train == "dailydialog" else load(args.train, "train")
    dv = load(args.train, "validation", ctx) if args.train == "dailydialog" else load(args.train, "validation")
    vocab = Vocab(tr["text"].tolist())
    data = {"vocab_size": len(vocab),
            "train": (make_inputs(tr, vocab, args.model, turns), torch.tensor(tr["label_id"].values)),
            "dev": (make_inputs(dv, vocab, args.model, turns), torch.tensor(dv["label_id"].values))}
    tests = {"dailydialog": load("dailydialog", "test", ctx), "goemotions": load("goemotions", "test")}

    run = f"scratch-{args.model}_train-{args.train}" + (f"_ctx{args.context_turns}" if ctx else "")
    print(f"{run}: vocab {len(vocab)}, {len(tr)} train examples", flush=True)
    per_seed = []
    for n, seed in enumerate(args.seeds):
        model, history = train_one(args, seed, data)
        n_params = sum(p.numel() for p in model.parameters())
        record = {"seed": seed, "history": history, "parameters": n_params}
        for name, df in tests.items():
            y = df["label_id"].values
            p = predict(model, make_inputs(df, vocab, args.model, turns))
            ids = list(range(len(LABELS)))
            record[name] = {
                "accuracy": float((p == y).mean()),
                "macro_f1": float(f1_score(y, p, labels=ids, average="macro", zero_division=0)),
                "macro_f1_emotions": float(f1_score(y, p, labels=ids[1:], average="macro", zero_division=0)),
            }
            if n == 0:  # full record + confusion matrix for the first seed, like the other runs
                evaluate(y, p, f"{run}_test-{name}",
                         extra={"model": f"scratch-{args.model}", "train": args.train, "test": name,
                                "context_turns": ctx, "seed": seed, "parameters": n_params})
        per_seed.append(record)

    summary = {"run": run, "model": args.model, "train": args.train, "context_turns": ctx,
               "seeds": args.seeds, "epochs": args.epochs, "vocab_size": len(vocab),
               "parameters": per_seed[0]["parameters"], "per_seed": per_seed, "mean": {}, "std": {}}
    for name in tests:
        for metric in ("accuracy", "macro_f1", "macro_f1_emotions"):
            vals = [r[name][metric] for r in per_seed]
            summary["mean"].setdefault(name, {})[metric] = round(float(np.mean(vals)), 4)
            summary["std"].setdefault(name, {})[metric] = round(float(np.std(vals)), 4)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{run}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"run": run, "mean": summary["mean"], "std": summary["std"]}, indent=1))


if __name__ == "__main__":
    main()
