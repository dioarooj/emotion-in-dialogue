"""Shared evaluation: macro-F1, per-class report, confusion matrix, JSON log."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from .labels import LABELS

RESULTS_DIR = Path("results")


def evaluate(y_true, y_pred, run_name: str, extra: dict | None = None) -> dict:
    """Compute metrics, save a confusion matrix plot and a JSON record."""
    ids = list(range(len(LABELS)))
    res = {
        "run": run_name,
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=ids, average="macro", zero_division=0)),
        # Macro-F1 over the six emotions only. DailyDialog is ~83% neutral, so
        # this is the number that shows whether the model finds emotions at all.
        "macro_f1_emotions": float(f1_score(y_true, y_pred, labels=ids[1:], average="macro", zero_division=0)),
        "per_class": classification_report(
            y_true, y_pred, labels=ids, target_names=LABELS,
            output_dict=True, zero_division=0),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **(extra or {}),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{run_name}.json").write_text(json.dumps(res, indent=2))
    plot_confusion(y_true, y_pred, run_name)
    print(f"[{run_name}] n={res['n']}  acc={res['accuracy']:.3f}  "
          f"macro-F1={res['macro_f1']:.3f}  macro-F1 (emotions only)={res['macro_f1_emotions']:.3f}")
    return res


def plot_confusion(y_true, y_pred, run_name: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))), normalize="true")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=45, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title(run_name)
    fig.tight_layout()
    out = RESULTS_DIR / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"cm_{run_name}.png", dpi=150)
    plt.close(fig)
