"""LoRA, written from scratch: adapt an emotion model pretrained on Reddit comments
to conversation with a few hundred to a few thousand labelled turns.

LoRA (Hu et al., 2021) freezes a pretrained weight W and learns a low-rank
update, so a layer computes  W x + (alpha / r) * B A x  with A (r x in) and
B (out x r). B starts at zero, so training starts exactly from the pretrained
model, and only r * (in + out) numbers per layer are trained and stored. After
training, B A can be added into W ("merged"), so inference costs nothing extra.

Experiment (CPU):
  1. Pretrain the 2-layer Transformer from src/scratch on GoEmotions (Reddit),
     with a vocabulary fixed at pretraining time, as with a released model.
  2. Adapt it to DailyDialog with 250, 1,000 or 4,000 labelled turns, sampled
     by conversation, comparing
       zero-shot   the pretrained model as it is
       scratch     the same architecture trained only on the small set
       head        only the classifier trained
       lora        rank-8 LoRA on every linear layer of the Transformer + classifier
       full        every weight trained
  3. Test on the full DailyDialog test set (7,740 turns), and on GoEmotions to
     see how much each method forgets of what it was pretrained on.

    python -m src.scratch.lora
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from ..data import load
from ..labels import LABELS
from .models import SmallTransformer
from .vocab import Vocab

OUT = Path("results/scratch")
FIG = Path("results/figures/lora.png")
MAX_LEN = 40
IDS = list(range(len(LABELS)))


# ------------------------------------------------------------------ LoRA

class LoRALinear(nn.Module):
    """A frozen nn.Linear plus a trainable low-rank update."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)
        self.merged = False
        self.enabled = True

    def delta(self) -> torch.Tensor:
        return self.scale * self.B @ self.A

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.enabled and not self.merged:
            y = y + self.scale * (self.drop(x) @ self.A.T @ self.B.T)
        return y

    @torch.no_grad()
    def merge(self) -> None:
        if not self.merged:
            self.base.weight += self.delta()
            self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if self.merged:
            self.base.weight -= self.delta()
            self.merged = False


def apply_lora(model: nn.Module, r: int = 8, alpha: float = 16.0, dropout: float = 0.0,
               where: str = "blocks") -> list[LoRALinear]:
    """Freeze the model and replace every nn.Linear under ``model.<where>`` with LoRA."""
    for p in model.parameters():
        p.requires_grad_(False)
    added = []
    root = getattr(model, where)
    for name, module in list(root.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                lora = LoRALinear(child, r, alpha, dropout)
                setattr(module, child_name, lora)
                added.append(lora)
    return added


def set_lora(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.enabled = enabled


def merge_lora(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.merge()


def trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def adapter_state(model: nn.Module) -> dict:
    """Only what LoRA training changed: the A/B matrices and the classifier."""
    return {k: v for k, v in model.state_dict().items() if k.endswith((".A", ".B")) or k.startswith("fc.")}


# ------------------------------------------------------------------ training

def predict(model, x, batch=1024):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + batch]).argmax(-1) for i in range(0, len(x), batch)]).numpy()


def scores(model, x, y) -> dict:
    p = predict(model, x)
    return {"accuracy": round(float((p == y).mean()), 4),
            "macro_f1_emotions": round(float(f1_score(y, p, labels=IDS[1:], average="macro", zero_division=0)), 4)}


def class_weights(y: torch.Tensor) -> torch.Tensor:
    c = np.bincount(y.numpy(), minlength=len(LABELS))
    w = torch.tensor((c.sum() / np.maximum(c, 1)) ** 0.5, dtype=torch.float)
    return w / w.mean()


def fit(model, train, dev, lr, epochs, batch=64, seed=0) -> tuple[nn.Module, list]:
    torch.manual_seed(seed)
    (x, y), (xd, yd) = train, dev
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps = epochs * ((len(x) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y))
    best, state, hist = -1.0, None, []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(x))
        for i in range(0, len(x), batch):
            idx = perm[i:i + batch]
            loss = loss_fn(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        f = f1_score(yd, predict(model, xd), labels=IDS[1:], average="macro", zero_division=0)
        hist.append(round(float(f), 4))
        if f > best:
            best, state = f, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model, hist


def sample_by_conversation(df, n_turns: int, seed: int):
    """Whole conversations, in random order, until n_turns turns are collected."""
    rng = np.random.default_rng(seed)
    ids = df.dialog_id.unique()
    rng.shuffle(ids)
    counts = df.groupby("dialog_id").size()
    keep, total = [], 0
    for d in ids:
        keep.append(d)
        total += counts[d]
        if total >= n_turns:
            break
    return df[df.dialog_id.isin(keep)]


METHODS = {
    # name: (start from pretrained, how to set it up, learning rate)
    "scratch": (False, "all", 2e-3),
    "head": (True, "head", 2e-3),
    "lora": (True, "lora", 2e-3),
    "full": (True, "all", 5e-4),
}


def setup(base: nn.Module, vocab_size: int, method: str, r: int = 8) -> nn.Module:
    pretrained, mode, _ = METHODS[method]
    model = copy.deepcopy(base) if pretrained else SmallTransformer(vocab_size, len(LABELS), max_len=MAX_LEN)
    if mode == "head":
        for p in model.parameters():
            p.requires_grad_(False)
    elif mode == "lora":
        apply_lora(model, r=r)
    for p in model.fc.parameters():
        p.requires_grad_(True)
    return model


def main(sizes=(250, 1000, 4000), seeds=(0, 1, 2)) -> dict:
    torch.set_num_threads(max(1, torch.get_num_threads()))
    go_tr, go_dv, go_te = (load("goemotions", s) for s in ("train", "validation", "test"))
    dd_tr, dd_dv, dd_te = (load("dailydialog", s) for s in ("train", "validation", "test"))
    vocab = Vocab(go_tr.text.tolist())  # fixed at pretraining, as for a released model
    enc = lambda df: vocab.batch(df.text.tolist(), MAX_LEN)
    lab = lambda df: torch.tensor(df.label_id.values)
    x_go_te, y_go_te = enc(go_te), go_te.label_id.values
    x_dd_te, y_dd_te = enc(dd_te), dd_te.label_id.values
    dd_dev = sample_by_conversation(dd_dv, 2000, seed=123)
    dev = (enc(dd_dev), dd_dev.label_id.values)
    unk = float((enc(dd_te) == 1).sum() / (enc(dd_te) > 0).sum())

    t0 = time.time()
    base = SmallTransformer(len(vocab), len(LABELS), max_len=MAX_LEN)
    base, pre_hist = fit(base, (enc(go_tr), lab(go_tr)), (enc(go_dv), go_dv.label_id.values),
                         lr=2e-3, epochs=5, seed=0)
    pretrain_s = time.time() - t0
    result = {"vocab_size": len(vocab), "dailydialog_test_unknown_token_share": round(unk, 4),
              "pretrain": {"epochs": 5, "seconds_cpu": round(pretrain_s, 1), "dev_f1_by_epoch": pre_hist,
                           "goemotions_test": scores(base, x_go_te, y_go_te),
                           "dailydialog_test_zero_shot": scores(base, x_dd_te, y_dd_te)},
              "total_parameters": sum(p.numel() for p in base.parameters()), "runs": []}
    print(json.dumps(result, indent=2), flush=True)

    for n in sizes:
        epochs = int(min(40, max(8, 60000 // n)))
        for seed in seeds:
            sub = sample_by_conversation(dd_tr, n, seed)
            train = (enc(sub), lab(sub))
            for method, (_, _, lr) in METHODS.items():
                model = setup(base, len(vocab), method)
                k = trainable(model)
                t1 = time.time()
                model, hist = fit(model, train, dev, lr=lr, epochs=epochs, seed=seed)
                row = {"turns": int(len(sub)), "target": n, "seed": seed, "method": method,
                       "trainable_parameters": k, "epochs": epochs, "seconds_cpu": round(time.time() - t1, 1),
                       "dailydialog_test": scores(model, x_dd_te, y_dd_te),
                       "goemotions_test": scores(model, x_go_te, y_go_te)}
                if method == "lora":
                    set_lora(model, False)
                    row["goemotions_test_adapter_off"] = scores(model, x_go_te, y_go_te)
                    set_lora(model, True)
                    before = model(x_dd_te[:256]).detach()
                    merge_lora(model)
                    row["merge_max_abs_diff"] = float((model(x_dd_te[:256]).detach() - before).abs().max())
                    row["adapter_numbers"] = int(sum(v.numel() for v in adapter_state(model).values()))
                result["runs"].append(row)
                print(n, seed, method, k, row["dailydialog_test"], row["goemotions_test"], flush=True)

    summary = {}
    for n in sizes:
        for method in ["zero-shot", *METHODS]:
            if method == "zero-shot":
                summary[f"{n}/zero-shot"] = {"dd_f1_mean": result["pretrain"]["dailydialog_test_zero_shot"]["macro_f1_emotions"],
                                             "dd_f1_std": 0.0, "go_f1_mean": result["pretrain"]["goemotions_test"]["macro_f1_emotions"],
                                             "trainable": 0}
                continue
            rs = [r for r in result["runs"] if r["target"] == n and r["method"] == method]
            dd = [r["dailydialog_test"]["macro_f1_emotions"] for r in rs]
            go = [r["goemotions_test"]["macro_f1_emotions"] for r in rs]
            summary[f"{n}/{method}"] = {"dd_f1_mean": round(float(np.mean(dd)), 4), "dd_f1_std": round(float(np.std(dd)), 4),
                                        "go_f1_mean": round(float(np.mean(go)), 4), "trainable": rs[0]["trainable_parameters"],
                                        "seconds_cpu_mean": round(float(np.mean([r["seconds_cpu"] for r in rs])), 1)}
    result["summary"] = summary
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lora.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(result, sizes)
    return result


def plot(result, sizes) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"scratch": "#8c959f", "head": "#d1662b", "lora": "#2a6fdb", "full": "#1a7f37"}
    names = {"scratch": "from scratch", "head": "classifier only", "lora": "LoRA (rank 8)", "full": "full fine-tuning"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    s = result["summary"]
    for m in colors:
        mean = [s[f"{n}/{m}"]["dd_f1_mean"] for n in sizes]
        std = [s[f"{n}/{m}"]["dd_f1_std"] for n in sizes]
        axes[0].errorbar(sizes, mean, yerr=std, color=colors[m], lw=2, marker="o", ms=6, capsize=3, label=names[m])
        axes[1].plot(sizes, [s[f"{n}/{m}"]["go_f1_mean"] for n in sizes], color=colors[m], lw=2, marker="o", ms=6)
    zs = result["pretrain"]["dailydialog_test_zero_shot"]["macro_f1_emotions"]
    axes[0].axhline(zs, color="#1f2328", lw=1, ls="--")
    axes[0].text(sizes[0], zs + 0.005, "pretrained, no adaptation", fontsize=8, color="#1f2328")
    axes[1].axhline(result["pretrain"]["goemotions_test"]["macro_f1_emotions"], color="#1f2328", lw=1, ls="--")
    axes[1].text(sizes[0], result["pretrain"]["goemotions_test"]["macro_f1_emotions"] + 0.005, "before adaptation", fontsize=8)
    axes[0].set_title("DailyDialog test (target)", loc="left", fontsize=10)
    axes[1].set_title("GoEmotions test (what was pretrained)", loc="left", fontsize=10)
    for a in axes:
        a.set_xscale("log")
        a.set_xticks(sizes, [f"{n:,}" for n in sizes])
        a.minorticks_off()
        a.set_xlabel("labelled DailyDialog turns used for adaptation")
        a.set_ylabel("macro-F1, emotions only")
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#eaeef2", lw=0.8)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150)


if __name__ == "__main__":
    main()
