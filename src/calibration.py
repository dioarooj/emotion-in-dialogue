"""Is the model's confidence trustworthy?

Reads the browser model's predictions (made by web/scripts/predict-dailydialog.mjs)
and checks calibration: when the model says it is 80% sure, is it right about
80% of the time? Saves a reliability diagram and a JSON summary.

Usage: python -m src.calibration [predictions.csv]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from .labels import LABELS

DEFAULT = Path("results/predictions/onnx-q8_ctx2_test-dailydialog.csv")
N_BINS = 10


def load(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(path, keep_default_na=False)
    probs = df[[f"p_{l}" for l in LABELS]].to_numpy()
    return df, probs


def calibration_bins(conf: np.ndarray, correct: np.ndarray, n_bins: int = N_BINS) -> list[dict]:
    edges = np.linspace(0, 1, n_bins + 1)
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        bins.append({"lo": float(lo), "hi": float(hi), "n": int(mask.sum()),
                     "confidence": float(conf[mask].mean()), "accuracy": float(correct[mask].mean())})
    return bins


def ece(bins: list[dict], n: int) -> float:
    """Expected calibration error: the average gap between confidence and accuracy."""
    return float(sum(b["n"] / n * abs(b["accuracy"] - b["confidence"]) for b in bins))


def main(path: Path = DEFAULT) -> dict:
    df, probs = load(path)
    gold = df["gold"].map(LABELS.index).to_numpy()
    pred = probs.argmax(1)
    conf = probs.max(1)
    correct = (pred == gold).astype(float)

    all_bins = calibration_bins(conf, correct)
    # Same check restricted to turns where the model predicts an emotion,
    # since those are the bars that stand out in the timeline app.
    emo = pred != 0
    emo_bins = calibration_bins(conf[emo], correct[emo])

    ids = list(range(len(LABELS)))
    summary = {
        "predictions": str(path),
        "n": int(len(df)),
        "accuracy": float(accuracy_score(gold, pred)),
        "macro_f1": float(f1_score(gold, pred, labels=ids, average="macro", zero_division=0)),
        "macro_f1_emotions": float(f1_score(gold, pred, labels=ids[1:], average="macro", zero_division=0)),
        "ece": ece(all_bins, len(df)),
        "ece_emotion_predictions": ece(emo_bins, int(emo.sum())),
        "mean_confidence": float(conf.mean()),
        "mean_confidence_emotion_predictions": float(conf[emo].mean()),
        "accuracy_emotion_predictions": float(correct[emo].mean()),
        "n_emotion_predictions": int(emo.sum()),
        "bins": all_bins,
        "bins_emotion_predictions": emo_bins,
    }
    out = Path("results/calibration.json")
    out.write_text(json.dumps(summary, indent=2))
    plot(all_bins, emo_bins, summary)
    print(f"n={summary['n']} acc={summary['accuracy']:.3f} macro-F1={summary['macro_f1']:.3f} "
          f"ECE={summary['ece']:.3f} ECE (emotion predictions)={summary['ece_emotion_predictions']:.3f}")
    return summary


def plot(all_bins: list[dict], emo_bins: list[dict], s: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, bins, title, e in [
        (axes[0], all_bins, f"All predictions (n={s['n']})", s["ece"]),
        (axes[1], emo_bins, f"Emotion predictions only (n={s['n_emotion_predictions']})", s["ece_emotion_predictions"]),
    ]:
        ax.plot([0, 1], [0, 1], ls="--", color="#999", lw=1, label="Perfectly calibrated")
        x = [b["confidence"] for b in bins]
        y = [b["accuracy"] for b in bins]
        total = sum(b["n"] for b in bins)
        sizes = [max(20, 600 * b["n"] / total) for b in bins]
        ax.plot(x, y, color="#4f46e5", lw=2)
        ax.scatter(x, y, s=sizes, color="#4f46e5", zorder=3, edgecolor="white", linewidth=1.5,
                   label="Model (dot size = number of turns)")
        ax.set_title(f"{title}\nECE = {e:.3f}", fontsize=11)
        ax.set_xlabel("Model confidence (top label)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Actual accuracy")
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.suptitle("Calibration of the browser model (ONNX q8) on DailyDialog test, 2 turns of context", fontsize=11)
    fig.tight_layout()
    out = Path("results/figures/calibration_onnx-q8_ctx2_test-dailydialog.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT)
